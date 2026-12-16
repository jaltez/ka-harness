//! Minimal MCP (Model Context Protocol) client: newline-delimited
//! JSON-RPC 2.0 over a spawned process (stdio), or streamable HTTP with
//! legacy-SSE fallback for HTTP endpoints. Hand-rolled on purpose —
//! the footprint budget has no room for rmcp, and ka only needs
//! initialize / tools-list / tools-call (plus resources and prompts).
//!
//! Lifecycle: [`McpClient::spawn_connect`] connects, handshakes, and
//! lists tools. Failures are per-server and non-fatal: the engine notes
//! them and carries on with the built-in hands.
//!
//! EXT-03: HTTP servers gain auth — a `headers_helper` command, a
//! `bearer_token_env` bearer, or the OAuth 2.0 flow
//! ([`crate::mcp_oauth`]: metadata discovery, DCR/CIMD, PKCE code
//! exchange, cached refresh). A 401 carrying `WWW-Authenticate`
//! triggers the flow once per connect; an expired token refreshes once
//! per request before the request fails.
//!
//! A stdio server is third-party code: it runs on the core environment
//! plus its own configured `env` — never on ka's — in its own process
//! group, and, when the launch context ([`SpawnContext`]) carries the
//! session's `fs` sandbox policy, inside that sandbox.
//!
//! EXT-05: server-initiated traffic is no longer dropped. Requests
//! (`roots/list`, `elicitation/create`, `sampling/createMessage`) and
//! notifications (`notifications/tools/list_changed`,
//! `notifications/resources/updated`) route through
//! [`McpShared`]'s inbox: `pump_inbound` answers `roots/list`
//! directly (cwd) and forwards everything else to the engine via
//! [`Maintenance`]. They are handled between turns — a server that
//! elicits mid-`tools/call` waits for the turn to settle (the engine
//! loop owns asks; see [`crate::engine`]).

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};
use tokio::io::{AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, mpsc, oneshot};

/// A server-initiated JSON-RPC message (EXT-05). Requests carry the
/// raw id (string or number — echoed verbatim in the response);
/// notifications carry none.
#[derive(Debug, Clone)]
pub enum ServerMessage {
    /// A request the server expects answered (`roots/list`,
    /// `elicitation/create`, `sampling/createMessage`, …).
    Request {
        /// The verbatim JSON-RPC id to echo in the response.
        id: Value,
        /// The method name.
        method: String,
        /// The request params.
        params: Value,
    },
    /// A server-initiated notification (`notifications/*`).
    Notification {
        /// The method name.
        method: String,
        /// The notification params.
        params: Value,
    },
}

/// Auth context for an HTTP transport (EXT-03): the resolved bearer
/// plus what a 401 needs to refresh once before failing.
#[derive(Debug, Clone)]
struct HttpAuth {
    bearer: String,
    refresh: Option<String>,
    token_endpoint: String,
    /// The configured server's loopback allowance
    /// ([`crate::mcp_oauth::base_allows_loopback`]): a refresh may only
    /// reach a loopback token endpoint for a loopback-configured
    /// server.
    allow_loopback: bool,
    client_id: String,
    scopes: Vec<String>,
    /// Token-cache key (`mcp_oauth::server_key`); `None` = never
    /// persist refreshed tokens (bearer_token_env path).
    cache_key: Option<String>,
    /// One silent refresh per transport lifetime guard: a fresh
    /// transport retries once, a poisoned token fails loud instead of
    /// looping.
    refreshed_401: bool,
}

/// A configured MCP server (one `[[mcp]]` table in ka.toml).
#[derive(
    Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// Tool-name prefix (`<name>.<tool>`).
    pub name: String,
    /// Executable to run (stdio transport). Mutually exclusive with
    /// [`McpServerConfig::url`].
    #[serde(default)]
    pub command: Option<String>,
    /// Arguments for the executable (stdio transport).
    #[serde(default)]
    pub args: Vec<String>,
    /// Extra environment for the process (stdio transport).
    #[serde(default)]
    pub env: HashMap<String, String>,
    /// HTTP(S) endpoint (streamable-HTTP transport, with legacy-SSE
    /// fallback). Mutually exclusive with `command`.
    #[serde(default)]
    pub url: Option<String>,
    /// Extra HTTP headers (url transports, e.g. auth).
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    /// EXT-04 allowlist of tool names (raw or wire names, matched
    /// against both). Empty = every tool is offered. `disabled_tools`
    /// wins on a name present in both.
    #[serde(default)]
    pub enabled_tools: Vec<String>,
    /// EXT-04 denylist of tool names (raw or wire names). A disabled
    /// tool is filtered from eager registration, lazy listings, and
    /// rejected at call time.
    #[serde(default)]
    pub disabled_tools: Vec<String>,
    /// EXT-04 ask policy for this server's tools. Default
    /// [`McpApproval::Ask`].
    #[serde(default)]
    pub approval: Option<McpApproval>,
    /// EXT-04 per-call timeout in seconds for `tools/call` requests
    /// against this server. Unset keeps the protocol default
    /// ([`REQUEST_TIMEOUT`], 30 s).
    #[serde(default)]
    pub tool_timeout_secs: Option<u64>,
    /// EXT-04 result cap in characters. A longer result is cut on the
    /// cap with a truncation note.
    #[serde(default)]
    pub output_limit: Option<usize>,
    /// EXT-03: engage the OAuth 2.0 flow for this HTTP server (401 +
    /// `WWW-Authenticate` also triggers it when unset). With
    /// `bearer_token_env` set, OAuth never runs.
    #[serde(default)]
    pub oauth: Option<bool>,
    /// EXT-03: a pre-registered (CIMD) OAuth client id. Its presence
    /// implies `oauth = true` and skips dynamic client registration.
    #[serde(default)]
    pub oauth_client_id: Option<String>,
    /// EXT-03: scopes to request during authorization.
    #[serde(default)]
    pub oauth_scopes: Vec<String>,
    /// EXT-03: bearer-token override — the access token is read from
    /// this environment variable and NO OAuth flow runs.
    #[serde(default)]
    pub bearer_token_env: Option<String>,
    /// EXT-03b: a shell command whose stdout is a JSON object of extra
    /// HTTP headers, executed before each HTTP connection (output
    /// capped at 8 KiB; failures surface as the connect error).
    #[serde(default)]
    pub headers_helper: Option<String>,
    /// MCP transport negotiation mode (`auto` [default] | `stateless` |
    /// `legacy`). `stateless` uses MCP `2026-07-28` stateless Streamable
    /// HTTP (`server/discover` + per-request `_meta`, no `Mcp-Session-Id`).
    #[serde(default)]
    pub protocol_mode: Option<McpProtocolMode>,
}

/// MCP transport protocol negotiation mode (`protocol_mode` in `[[mcp]]`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum McpProtocolMode {
    /// Automatic negotiation (default): probes stateless `2026-07-28`
    /// `server/discover` on HTTP servers when advertised, falling back
    /// cleanly to stateful `initialize` + `Mcp-Session-Id` (and legacy SSE
    /// on 404/405).
    #[default]
    Auto,
    /// Force MCP `2026-07-28` stateless Streamable HTTP (`server/discover` and
    /// `_meta` version/capabilities per request, without `Mcp-Session-Id`).
    /// Applies to `url` servers only.
    Stateless,
    /// Force legacy stateful `initialize` + `Mcp-Session-Id` (or stdio)
    /// without probing `server/discover`.
    Legacy,
}

impl McpServerConfig {
    /// Exactly one transport must be configured.
    pub fn validate(&self) -> Result<(), String> {
        match (self.command.is_some(), self.url.is_some()) {
            (true, false) | (false, true) => {}
            (true, true) => {
                return Err(format!(
                    "mcp {}: set either command or url, not both",
                    self.name
                ));
            }
            (false, false) => {
                return Err(format!(
                    "mcp {}: one of command or url is required",
                    self.name
                ));
            }
        }
        // EXT-03: the HTTP-auth knobs are meaningless (and silently
        // dead) on a stdio server — reject them instead.
        if self.command.is_some() {
            for (key, set) in [
                ("oauth", self.oauth.is_some()),
                ("oauth_client_id", self.oauth_client_id.is_some()),
                ("oauth_scopes", !self.oauth_scopes.is_empty()),
                ("bearer_token_env", self.bearer_token_env.is_some()),
                ("headers_helper", self.headers_helper.is_some()),
                (
                    "protocol_mode = \"stateless\"",
                    self.protocol_mode == Some(McpProtocolMode::Stateless),
                ),
            ] {
                if set {
                    return Err(format!(
                        "mcp {}: {key} applies to url servers only",
                        self.name
                    ));
                }
            }
        }
        if let Some(id) = &self.oauth_client_id {
            if id.trim().is_empty() {
                return Err(format!(
                    "mcp {}: oauth_client_id must not be empty",
                    self.name
                ));
            }
        }
        if let Some(helper) = &self.headers_helper {
            if helper.trim().is_empty() {
                return Err(format!(
                    "mcp {}: headers_helper must not be empty",
                    self.name
                ));
            }
        }
        Ok(())
    }

    /// EXT-03: whether OAuth should engage for this server (config
    /// opt-in, a CIMD client id, or any configured scope).
    pub fn oauth_enabled(&self) -> bool {
        self.bearer_token_env.is_none()
            && (self.oauth == Some(true)
                || self.oauth_client_id.is_some()
                || !self.oauth_scopes.is_empty())
    }

    /// EXT-04 tool filter: `disabled_tools` wins over `enabled_tools`;
    /// an empty allowlist admits everything else. Entries match a
    /// tool's raw name or its wire name.
    pub fn tool_enabled(&self, raw_name: &str, wire_name: &str) -> bool {
        if self
            .disabled_tools
            .iter()
            .any(|t| t == raw_name || t == wire_name)
        {
            return false;
        }
        self.enabled_tools.is_empty()
            || self
                .enabled_tools
                .iter()
                .any(|t| t == raw_name || t == wire_name)
    }

    /// The effective ask policy (default ask).
    pub fn effective_approval(&self) -> McpApproval {
        self.approval.unwrap_or_default()
    }

    /// The effective per-call timeout.
    pub fn effective_tool_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(self.tool_timeout_secs.unwrap_or(30).max(1))
    }

    /// The effective result cap in characters, if set (0 is treated as
    /// unset).
    pub fn effective_output_limit(&self) -> Option<usize> {
        self.output_limit.filter(|l| *l > 0)
    }

    /// The effective protocol negotiation mode (default [`McpProtocolMode::Auto`]).
    pub fn effective_protocol_mode(&self) -> McpProtocolMode {
        self.protocol_mode.unwrap_or_default()
    }
}

/// EXT-04 ask policy for one server's tools (`approval` in `[[mcp]]`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum McpApproval {
    /// Normal permission gate (the default).
    #[default]
    Ask,
    /// This server's tools skip the permission ask entirely (deny-class
    /// verdicts and hardstops still apply).
    Auto,
    /// Only tools advertised with `readOnlyHint = false` ask;
    /// read-only tools run without the ask.
    Writes,
}

/// One tool advertised by a server.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct McpTool {
    /// Wire-facing tool name (`server__tool`, `[a-zA-Z0-9_-]` only).
    pub name: String,
    /// Raw tool name on the server.
    pub raw_name: String,
    /// Human/model-facing description.
    pub description: String,
    /// JSON schema for the arguments object.
    pub schema: Value,
    /// The tool's `annotations.readOnlyHint` (EXT-04). Unadvertised =
    /// false: under the `writes` approval policy only explicitly
    /// read-only tools skip the ask.
    #[serde(default)]
    pub read_only_hint: bool,
}

/// One resource advertised by a server.
#[derive(Debug, Clone, PartialEq)]
pub struct McpResource {
    /// Resource URI.
    pub uri: String,
    /// Display name.
    pub name: String,
    /// Human/model-facing description.
    pub description: String,
    /// MIME type (best known).
    pub mime_type: String,
}

/// One prompt advertised by a server.
#[derive(Debug, Clone, PartialEq)]
pub struct McpPrompt {
    /// Owning server name.
    pub server: String,
    /// Raw prompt name.
    pub name: String,
    /// Human/model-facing description.
    pub description: String,
    /// Argument names the prompt takes.
    pub arguments: Vec<String>,
}

/// Baseline stateful protocol version ka speaks (negotiation tolerates others).
const PROTOCOL_VERSION: &str = "2025-06-18";

/// MCP `2026-07-28` stateless Streamable HTTP protocol version.
pub const PROTOCOL_VERSION_STATELESS: &str = "2026-07-28";

/// `_meta` key carrying the protocol version on stateless HTTP requests.
pub const META_PROTOCOL_VERSION: &str = "io.modelcontextprotocol/protocolVersion";

/// `_meta` key carrying client capabilities on stateless HTTP requests.
pub const META_CLIENT_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";

/// Maximum multi-round-trip (MRTR) elicitation loops per single tool call.
pub const MAX_MRTR_ROUNDS: usize = 5;

/// Result of an MCP `2026-07-28` `server/discover` RPC.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ServerDiscovery {
    /// Protocol versions advertised by the server.
    pub protocol_versions: Vec<String>,
    /// Server capabilities object returned by `server/discover`.
    pub capabilities: Value,
    /// Server identity object (`serverInfo`), if provided.
    pub server_info: Value,
}

impl ServerDiscovery {
    /// Parse a JSON-RPC `server/discover` result object.
    fn from_value(value: &Value) -> Self {
        let mut protocol_versions: Vec<String> = value
            .get("protocolVersions")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        if protocol_versions.is_empty() {
            if let Some(single) = value.get("protocolVersion").and_then(Value::as_str) {
                protocol_versions.push(single.to_string());
            }
        }
        Self {
            protocol_versions,
            capabilities: value
                .get("capabilities")
                .cloned()
                .unwrap_or_else(|| json!({})),
            server_info: value
                .get("serverInfo")
                .cloned()
                .unwrap_or_else(|| json!({})),
        }
    }

    /// Pick the highest advertised stateless-capable version (`>= 2026-07-28`),
    /// preferring [`PROTOCOL_VERSION_STATELESS`] when explicitly advertised.
    pub fn negotiated_stateless_version(&self) -> Option<String> {
        if self
            .protocol_versions
            .iter()
            .any(|v| v == PROTOCOL_VERSION_STATELESS)
        {
            return Some(PROTOCOL_VERSION_STATELESS.to_string());
        }
        self.protocol_versions
            .iter()
            .filter(|v| is_stateless_version(v))
            .max()
            .cloned()
    }

    /// Whether the server advertised a stateless-capable protocol version.
    pub fn supports_stateless(&self) -> bool {
        self.negotiated_stateless_version().is_some()
    }
}

/// True when `version` is an ISO `YYYY-MM-DD` MCP version `>= 2026-07-28`.
fn is_stateless_version(version: &str) -> bool {
    let b = version.as_bytes();
    b.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
        && version >= PROTOCOL_VERSION_STATELESS
}

/// Client capabilities advertised in stateless `_meta`.
fn stateless_client_capabilities() -> Value {
    json!({
        "roots": {},
        "elicitation": {},
    })
}

/// Attach MCP `2026-07-28` stateless `_meta` version & capabilities onto a
/// JSON-RPC `params` object, preserving any caller-supplied `_meta` entries.
fn attach_stateless_meta(params: Value, version: &str) -> Value {
    let mut obj = match params {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    let mut meta = match obj.remove("_meta") {
        Some(Value::Object(map)) => map,
        _ => serde_json::Map::new(),
    };
    meta.insert(
        META_PROTOCOL_VERSION.to_string(),
        Value::String(version.to_string()),
    );
    meta.insert(
        META_CLIENT_CAPABILITIES.to_string(),
        stateless_client_capabilities(),
    );
    obj.insert("_meta".to_string(), Value::Object(meta));
    Value::Object(obj)
}

/// Per-request response timeout.
const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Launch context for a stdio server process: the session's sandbox
/// policy and cwd. Carried on the shared handle so every reconnect
/// launches the server the same way.
#[derive(Debug, Clone, Default)]
pub struct SpawnContext {
    /// Working directory the server starts in (`None` = ka's own).
    pub cwd: Option<std::path::PathBuf>,
    /// The session's sandbox policy. `Policy::Fs` wraps the server
    /// through `ka_sandbox::wrap_command` — fail-closed: a policy this
    /// host cannot enforce refuses the launch, and so does a policy
    /// whose backend would strip a configured `[[mcp]] env` entry
    /// before the server runs. `None` and `Policy::Off` launch it
    /// directly.
    pub sandbox: Option<ka_sandbox::Policy>,
}

/// The environment a config-named child process — a stdio MCP server,
/// a `headers_helper` — runs with. ka's own environment is NOT
/// inherited: the core shell vars ([`crate::config::CORE_ENV_VARS`])
/// come from it, then `extra` (the server's configured `env`) on top.
/// API keys, tokens and `KA_*` session vars in ka's environment are
/// deliberately kept out — third-party code sees exactly what the user
/// configured for it.
pub(crate) fn core_child_env(
    extra: impl IntoIterator<Item = (String, String)>,
) -> std::collections::BTreeMap<String, std::ffi::OsString> {
    let mut env: std::collections::BTreeMap<String, std::ffi::OsString> =
        crate::config::CORE_ENV_VARS
            .iter()
            .filter_map(|name| std::env::var_os(name).map(|value| ((*name).to_string(), value)))
            .collect();
    env.extend(extra.into_iter().map(|(k, v)| (k, v.into())));
    env
}

/// `[[mcp]] env` names the active sandbox backend takes away from the
/// server before it starts: an env-clearing backend (bwrap
/// `--clearenv`, the landlock trampoline) drops the whole environment;
/// an env-inheriting one (firejail, seatbelt) `env -u`s every
/// credential-bearing name — and, while git internals are protected,
/// every git override — that also exists in ka's own environment. Such
/// entries refuse the launch: a server started without a variable its
/// config promised is a silent misconfiguration.
fn env_dropped_by_sandbox(
    env: &HashMap<String, String>,
    protect_git_internals: bool,
) -> Vec<String> {
    let mut dropped: Vec<String> = env
        .keys()
        .filter(|name| {
            ka_sandbox::caps().env_cleared
                || (std::env::var_os(name).is_some()
                    && (ka_sandbox::is_secret_env_name(name)
                        || (protect_git_internals && ka_sandbox::is_git_override_env(name))))
        })
        .cloned()
        .collect();
    dropped.sort();
    dropped
}

/// The script a sandboxed server launches through: `exec` of the
/// configured command, every word single-quoted — the server replaces
/// the shell and owns its stdio and signals directly.
fn exec_script(command: &str, args: &[String]) -> String {
    let mut script = String::from("exec ");
    script.push_str(&shell_quote(command));
    for arg in args {
        script.push(' ');
        script.push_str(&shell_quote(arg));
    }
    script
}

/// The child command a stdio server boots from: the configured program
/// directly, or — under an `fs` policy — the launcher
/// `ka_sandbox::wrap_command` builds around [`exec_script`], started in
/// `ctx.cwd` (ka's cwd when unset). Either way the process gets the
/// core environment plus its configured `env` ([`core_child_env`]) and
/// nothing else of ka's, and runs in its own process group. The sandbox
/// re-adds the core vars itself (they ride its env pass-through —
/// names and paths, never secrets), so they reach the server on an
/// env-clearing backend too.
fn stdio_command(
    cfg: &McpServerConfig,
    command: &str,
    ctx: &SpawnContext,
) -> Result<Command, String> {
    let mut cmd = match ctx.sandbox.as_ref() {
        Some(ka_sandbox::Policy::Fs {
            allow_write,
            allow_net,
            net,
            protect_git_internals,
            ..
        }) => {
            let policy = ka_sandbox::Policy::Fs {
                allow_write: allow_write.clone(),
                allow_net: *allow_net,
                pass_env: crate::config::CORE_ENV_VARS
                    .iter()
                    .map(|name| (*name).to_string())
                    .collect(),
                net: net.clone(),
                protect_git_internals: *protect_git_internals,
            };
            let cwd = match &ctx.cwd {
                Some(cwd) => cwd.clone(),
                None => std::env::current_dir()
                    .map_err(|e| format!("mcp {}: cwd unavailable: {e}", cfg.name))?,
            };
            let argv = ka_sandbox::wrap_command(&policy, &exec_script(command, &cfg.args), &cwd)
                .map_err(|e| format!("mcp {}: sandbox: {e}", cfg.name))?;
            let dropped = env_dropped_by_sandbox(&cfg.env, *protect_git_internals);
            if !dropped.is_empty() {
                return Err(format!(
                    "mcp {}: the sandbox on this host strips [[mcp]] env ({}) before the \
                     server starts — remove the entries or launch the server outside the \
                     sandbox",
                    cfg.name,
                    dropped.join(", ")
                ));
            }
            let mut cmd = Command::new(&argv[0]);
            cmd.args(&argv[1..]).current_dir(cwd);
            cmd
        }
        _ => {
            let mut cmd = Command::new(command);
            cmd.args(&cfg.args);
            if let Some(cwd) = &ctx.cwd {
                cmd.current_dir(cwd);
            }
            cmd
        }
    };
    cmd.env_clear();
    cmd.envs(core_child_env(cfg.env.clone()));
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    Ok(cmd)
}

/// Connection to one MCP server over stdio or HTTP.
#[derive(Debug)]
pub struct McpClient {
    server_name: String,
    transport: Transport,
    /// Responses routed by id (shared with the stdio/SSE reader tasks).
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    next_id: AtomicU64,
    /// Server-initiated requests/notifications (EXT-05), moved into
    /// [`McpShared`]'s inbox when the client is installed.
    noise_rx: Option<mpsc::Receiver<ServerMessage>>,
    /// The most recent HTTP transport error (status +
    /// `WWW-Authenticate`), kept so the connect path can decide on an
    /// OAuth retry (EXT-03). Cleared on every request.
    last_http: Option<HttpError>,
    /// Populated when connected via MCP `2026-07-28` `server/discover`.
    discovery: Option<ServerDiscovery>,
}

/// How one client talks to its server.
#[derive(Debug)]
enum Transport {
    /// Newline-delimited JSON-RPC over a spawned process. `pgid` is the
    /// server's own process group: dropping a transport whose server
    /// still runs sweeps the group, so the server's descendants die
    /// with it.
    Stdio {
        child: Child,
        stdin: ChildStdin,
        pgid: Option<u32>,
    },
    /// Streamable HTTP: each request POSTs and the response comes back
    /// on the POST (JSON body or an SSE stream).
    StreamableHttp(HttpRpc),
    /// Legacy SSE: requests POST to the messages endpoint, responses
    /// arrive on the long-lived GET stream (routed by reader task).
    LegacySse(HttpRpc),
}

impl Drop for Transport {
    fn drop(&mut self) {
        // Only a server that still runs is swept by its group id: once
        // the leader is gone its pid may be reused, and a kill by stale
        // id could hit an unrelated process.
        if let Transport::Stdio {
            child,
            pgid: Some(pgid),
            ..
        } = self
        {
            if matches!(child.try_wait(), Ok(None)) {
                crate::hands::bash::kill_tree(*pgid);
            }
        }
    }
}

/// POST side of the HTTP transports: target URL, static headers, and
/// the `Mcp-Session-Id` the server assigned (streamable HTTP).
#[derive(Debug)]
struct HttpRpc {
    url: String,
    headers: Vec<(String, String)>,
    session_id: Option<String>,
    client: reqwest::Client,
    /// EXT-03 auth: bearer + refresh material, `None` for anonymous.
    auth: Option<HttpAuth>,
    /// Server-initiated frames routed off the POST responses (EXT-05).
    noise: Option<mpsc::Sender<ServerMessage>>,
    /// Active `MCP-Protocol-Version` header value.
    protocol_version: String,
    /// True once stateless `2026-07-28` mode is active (attaches `_meta`
    /// and never sends or requires `Mcp-Session-Id`).
    stateless: bool,
}

/// Transport-level failure. The message carries the HTTP status when
/// one was received (a 404/405 on a streamable POST hints at a
/// legacy-SSE-only server — see [`McpClient::legacy_fallback_possible`]);
/// `www_authenticate` carries the 401 challenge header verbatim (the
/// OAuth trigger, EXT-03).
#[derive(Debug, Clone)]
struct HttpError {
    message: String,
    www_authenticate: Option<String>,
    status: Option<u16>,
}

impl HttpError {
    fn plain(message: String) -> Self {
        Self {
            message,
            www_authenticate: None,
            status: None,
        }
    }
}

/// Classify one decoded JSON-RPC frame into its server-initiated
/// [`ServerMessage`]; `None` = a response frame (routed by id, not
/// method) or junk.
fn classify_frame(frame: Value) -> Option<ServerMessage> {
    let method = frame.get("method")?.as_str()?.to_string();
    let params = frame.get("params").cloned().unwrap_or(Value::Null);
    match frame.get("id").filter(|v| !v.is_null()) {
        Some(id) => Some(ServerMessage::Request {
            id: id.clone(),
            method,
            params,
        }),
        None => Some(ServerMessage::Notification { method, params }),
    }
}

/// Maximum size for one MCP HTTP response body, stdio JSON-RPC line,
/// or SSE frame buffer (16 MiB).
const MCP_BODY_CAP: usize = 16 * 1024 * 1024;

/// Whether two http(s) URLs share the same origin (scheme, lowercased
/// host, and effective port).
fn same_origin(a: &str, b: &str) -> bool {
    let (Ok(ua), Ok(ub)) = (reqwest::Url::parse(a), reqwest::Url::parse(b)) else {
        return false;
    };
    ua.scheme() == ub.scheme()
        && ua.host_str().map(str::to_ascii_lowercase) == ub.host_str().map(str::to_ascii_lowercase)
        && ua.port_or_known_default() == ub.port_or_known_default()
}

impl HttpRpc {
    fn new(url: String, headers: Vec<(String, String)>) -> Self {
        Self {
            url,
            headers,
            session_id: None,
            client: reqwest::Client::new(),
            auth: None,
            noise: None,
            protocol_version: PROTOCOL_VERSION.to_string(),
            stateless: false,
        }
    }

    fn with_noise(mut self, noise: mpsc::Sender<ServerMessage>) -> Self {
        self.noise = Some(noise);
        self
    }

    fn with_auth(mut self, auth: HttpAuth) -> Self {
        self.auth = Some(auth);
        self
    }

    fn set_protocol_version(&mut self, version: &str) {
        self.protocol_version = version.to_string();
    }

    fn enable_stateless(&mut self, version: String) {
        self.stateless = true;
        self.protocol_version = version;
        self.session_id = None;
    }

    fn apply_common(&self, req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut req = req
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", self.protocol_version.as_str());
        for (k, v) in &self.headers {
            if self.auth.is_some() && k.eq_ignore_ascii_case("authorization") {
                continue;
            }
            req = req.header(k.as_str(), v.as_str());
        }
        if let Some(auth) = &self.auth {
            req = req.header("Authorization", format!("Bearer {}", auth.bearer));
        }
        if !self.stateless {
            if let Some(sid) = &self.session_id {
                req = req.header("Mcp-Session-Id", sid);
            }
        }
        req
    }

    /// EXT-03: refresh the access token once (401 guard). Updates the
    /// transport's bearer, re-caches, and reports whether the caller
    /// should retry the request.
    async fn refresh_on_401(&mut self) -> Result<bool, String> {
        let Some(auth) = self.auth.as_mut() else {
            return Ok(false);
        };
        if auth.refreshed_401 {
            return Ok(false);
        }
        let Some(refresh) = auth.refresh.clone() else {
            return Ok(false);
        };
        auth.refreshed_401 = true;
        let mut fresh = crate::mcp_oauth::refresh_tokens(
            &auth.token_endpoint,
            auth.allow_loopback,
            &auth.client_id,
            &refresh,
            &auth.scopes,
        )
        .await?;
        // RFC 6749 §6: preserve the prior refresh_token if the server
        // did not rotate it, and keep client_id so future refreshes
        // continue to work across reconnects.
        if fresh.refresh_token.is_none() {
            fresh.refresh_token = Some(refresh);
        }
        if fresh.client_id.is_none() && !auth.client_id.is_empty() {
            fresh.client_id = Some(auth.client_id.clone());
        }
        auth.bearer = fresh.access_token.clone();
        auth.refresh = fresh.refresh_token.clone();
        if let Some(key) = &auth.cache_key {
            crate::mcp_oauth::store_tokens(key, &fresh);
        }
        Ok(true)
    }

    /// POST one JSON-RPC message. `Ok(None)` = accepted with no body
    /// (notifications / 202). A 401 with refreshable auth retries once
    /// after a refresh grant.
    async fn post(&mut self, msg: &Value) -> Result<Option<Value>, HttpError> {
        match self.post_once(msg).await {
            Err(e) if e.status == Some(401) => match self.refresh_on_401().await {
                Ok(true) => self.post_once(msg).await,
                Ok(false) => Err(e),
                Err(refresh_err) => Err(HttpError {
                    message: format!("{} (token refresh failed: {refresh_err})", e.message),
                    www_authenticate: e.www_authenticate,
                    status: e.status,
                }),
            },
            other => other,
        }
    }

    /// [`Self::post`] without the 401 refresh dance.
    async fn post_once(&mut self, msg: &Value) -> Result<Option<Value>, HttpError> {
        // keep a verbatim copy for id matching when the server streams
        // extra frames (server-initiated requests) beside the response
        let own_id = msg.get("id").cloned();
        let mut resp = self
            .apply_common(self.client.post(&self.url))
            .json(msg)
            .send()
            .await
            .map_err(|e| HttpError::plain(format!("mcp http: {e}")))?;
        if !self.stateless {
            if let Some(sid) = resp
                .headers()
                .get("mcp-session-id")
                .and_then(|v| v.to_str().ok())
            {
                self.session_id = Some(sid.to_string());
            }
        }
        let status = resp.status();
        let www_authenticate = resp
            .headers()
            .get("www-authenticate")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        if !status.is_success() {
            return Err(HttpError {
                message: format!("mcp http: status {status}"),
                www_authenticate,
                status: Some(status.as_u16()),
            });
        }
        if status.as_u16() == 202 {
            return Ok(None);
        }
        let ct = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| HttpError::plain(format!("mcp http: {e}")))?
        {
            if buf.len().saturating_add(chunk.len()) > MCP_BODY_CAP {
                return Err(HttpError::plain(
                    "mcp http: response exceeded 16 MiB limit".to_string(),
                ));
            }
            buf.extend_from_slice(&chunk);
        }
        let body = String::from_utf8_lossy(&buf).into_owned();
        if ct.contains("event-stream") {
            return Ok(self.consume_sse(&body, own_id));
        }
        let parsed: Value = serde_json::from_str(&body)
            .map_err(|e| HttpError::plain(format!("mcp http: non-JSON body: {e}")))?;
        Ok(self.consume_frame(parsed, own_id))
    }

    /// Route every JSON-RPC frame in an SSE body: our response is
    /// returned (after the WHOLE body is scanned — servers may append
    /// server-initiated requests/notifications behind it), everything
    /// else flows to the inbox.
    fn consume_sse(&mut self, body: &str, own_id: Option<Value>) -> Option<Value> {
        let mut own: Option<Value> = None;
        for frame in body.split("\n\n") {
            for line in frame.lines() {
                if let Some(data) = line.strip_prefix("data:") {
                    if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                        if own.is_none() {
                            own = self.consume_frame(v, own_id.clone());
                        } else if let (Some(tx), Some(msg)) =
                            (self.noise.clone(), classify_frame(v))
                        {
                            tx.try_send(msg).ok();
                        }
                    }
                }
            }
        }
        own
    }

    /// Classify one decoded frame: our response (id match + result or
    /// error) is returned; other frames route to the inbox.
    fn consume_frame(&mut self, frame: Value, own_id: Option<Value>) -> Option<Value> {
        if let Some(id) = &own_id {
            if frame.get("id") == Some(id)
                && (frame.get("result").is_some() || frame.get("error").is_some())
            {
                return Some(frame);
            }
        }
        if let (Some(tx), Some(msg)) = (self.noise.clone(), classify_frame(frame)) {
            tx.try_send(msg).ok();
        }
        None
    }
}

impl McpClient {
    /// Connect to the server (spawn or HTTP), run the initialize
    /// handshake, and list tools. One call so callers get a
    /// fully-usable client or an error string.
    pub async fn spawn_connect(cfg: &McpServerConfig) -> Result<(Self, Vec<McpTool>), String> {
        Self::spawn_connect_with(cfg, &crate::mcp_oauth::FlowHooks::default()).await
    }

    /// [`Self::spawn_connect`] with OAuth flow hooks (EXT-03): the
    /// Note sink the authorize URL lands in and the headless/test
    /// allowance. Watchdogs thread the shared handle's hooks through
    /// so reconnects surface the same UX.
    pub async fn spawn_connect_with(
        cfg: &McpServerConfig,
        ux: &crate::mcp_oauth::FlowHooks,
    ) -> Result<(Self, Vec<McpTool>), String> {
        Self::spawn_connect_ctx(cfg, ux, &SpawnContext::default()).await
    }

    /// [`Self::spawn_connect_with`] plus the launch context of a stdio
    /// server ([`SpawnContext`]): its cwd and the session's sandbox
    /// policy. HTTP servers ignore it.
    pub async fn spawn_connect_ctx(
        cfg: &McpServerConfig,
        ux: &crate::mcp_oauth::FlowHooks,
        ctx: &SpawnContext,
    ) -> Result<(Self, Vec<McpTool>), String> {
        cfg.validate()?;
        match (&cfg.command, &cfg.url) {
            (Some(command), _) => Self::spawn_stdio(cfg, command, ctx).await,
            (None, Some(url)) => Self::connect_http(cfg, url, ux).await,
            (None, None) => Err("mcp: unreachable: unvalidated config".to_string()),
        }
    }

    /// Stdio transport: boot the server process.
    async fn spawn_stdio(
        cfg: &McpServerConfig,
        command: &str,
        ctx: &SpawnContext,
    ) -> Result<(Self, Vec<McpTool>), String> {
        let mut child = stdio_command(cfg, command, ctx)?
            .spawn()
            .map_err(|e| format!("spawn {command} failed: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "server stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "server stdout unavailable".to_string())?;
        let pgid = child.id();
        let (noise_tx, noise_rx) = mpsc::channel(64);
        let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        tokio::spawn(read_loop(stdout, pending.clone(), noise_tx));
        let mut client = Self {
            server_name: cfg.name.clone(),
            transport: Transport::Stdio { child, stdin, pgid },
            pending,
            next_id: AtomicU64::new(1),
            noise_rx: Some(noise_rx),
            last_http: None,
            discovery: None,
        };
        client.initialize().await?;
        let tools = client.list_tools().await?;
        Ok((client, tools))
    }

    /// HTTP transport: negotiates MCP `2026-07-28` stateless Streamable HTTP
    /// (`server/discover` + `_meta`, no `Mcp-Session-Id`) or stateful
    /// Streamable HTTP (`initialize` + `Mcp-Session-Id`), falling back on
    /// 404/405 to legacy SSE (GET endpoint event gives the messages URL).
    ///
    /// EXT-03 auth order: `headers_helper` headers first, then the
    /// `bearer_token_env` bearer (which disables OAuth entirely), then
    /// OAuth — config opt-in up front, or once on a 401 that carries a
    /// `WWW-Authenticate` challenge. An OAuth connect retries the
    /// handshake with the fresh bearer.
    async fn connect_http(
        cfg: &McpServerConfig,
        url: &str,
        ux: &crate::mcp_oauth::FlowHooks,
    ) -> Result<(Self, Vec<McpTool>), String> {
        let mode = cfg.effective_protocol_mode();
        let (noise_tx, noise_rx) = mpsc::channel(64);
        let rpc =
            HttpRpc::new(url.to_string(), Self::http_headers(cfg).await?).with_noise(noise_tx);
        let mut client = Self {
            server_name: cfg.name.clone(),
            transport: Transport::StreamableHttp(rpc),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            noise_rx: Some(noise_rx),
            last_http: None,
            discovery: None,
        };
        match client.handshake_http(mode).await {
            Ok(()) => {}
            Err(_) if Self::oauth_due(cfg, &client.last_http) => {
                // authorize (or refresh from cache), then rebuild the
                // transport with the fresh bearer and retry once
                let (tokens, meta) = crate::mcp_oauth::ensure_tokens(cfg, ux).await?;
                let (noise_tx, noise_rx) = mpsc::channel(64);
                let rpc = HttpRpc::new(url.to_string(), Self::http_headers(cfg).await?)
                    .with_noise(noise_tx)
                    .with_auth(HttpAuth {
                        bearer: tokens.access_token,
                        refresh: tokens.refresh_token,
                        token_endpoint: meta.token_endpoint,
                        allow_loopback: crate::mcp_oauth::base_allows_loopback(url),
                        client_id: tokens.client_id.unwrap_or_default(),
                        scopes: cfg.oauth_scopes.clone(),
                        cache_key: Some(crate::mcp_oauth::server_key(cfg)),
                        refreshed_401: false,
                    });
                client.transport = Transport::StreamableHttp(rpc);
                client.noise_rx = Some(noise_rx);
                client.last_http = None;
                client.discovery = None;
                client.handshake_http(mode).await?;
            }
            Err(e) => return Err(e),
        }
        let tools = client.list_tools().await?;
        Ok((client, tools))
    }

    /// Run the configured HTTP handshake (`Stateless`, `Auto`, or `Legacy`).
    async fn handshake_http(&mut self, mode: McpProtocolMode) -> Result<(), String> {
        match mode {
            McpProtocolMode::Stateless => {
                if let Transport::StreamableHttp(rpc) = &mut self.transport {
                    rpc.set_protocol_version(PROTOCOL_VERSION_STATELESS);
                }
                let discovery = self.discover().await?;
                let version = if let Some(v) = discovery.negotiated_stateless_version() {
                    v
                } else if discovery.protocol_versions.is_empty() {
                    PROTOCOL_VERSION_STATELESS.to_string()
                } else {
                    return Err(format!(
                        "mcp {}: server/discover did not advertise stateless protocol \
                         {PROTOCOL_VERSION_STATELESS} (got {:?})",
                        self.server_name, discovery.protocol_versions
                    ));
                };
                if let Transport::StreamableHttp(rpc) = &mut self.transport {
                    rpc.enable_stateless(version);
                }
                self.discovery = Some(discovery);
                Ok(())
            }
            McpProtocolMode::Auto => {
                if let Transport::StreamableHttp(rpc) = &mut self.transport {
                    rpc.set_protocol_version(PROTOCOL_VERSION_STATELESS);
                }
                match self.discover().await {
                    Ok(discovery) if discovery.supports_stateless() => {
                        let version = discovery
                            .negotiated_stateless_version()
                            .unwrap_or_else(|| PROTOCOL_VERSION_STATELESS.to_string());
                        if let Transport::StreamableHttp(rpc) = &mut self.transport {
                            rpc.enable_stateless(version);
                        }
                        self.discovery = Some(discovery);
                        return Ok(());
                    }
                    Err(e)
                        if self
                            .last_http
                            .as_ref()
                            .is_some_and(|h| h.status == Some(401)) =>
                    {
                        if let Transport::StreamableHttp(rpc) = &mut self.transport {
                            rpc.set_protocol_version(PROTOCOL_VERSION);
                        }
                        return Err(e);
                    }
                    _ => {
                        if let Transport::StreamableHttp(rpc) = &mut self.transport {
                            // A stateful server may echo an Mcp-Session-Id
                            // header on the failed `server/discover`
                            // response; the legacy initialize below must
                            // establish its own session, not adopt it
                            // (Streamable HTTP initialization semantics).
                            rpc.session_id = None;
                            rpc.set_protocol_version(PROTOCOL_VERSION);
                        }
                    }
                }
                self.handshake_legacy_http().await
            }
            McpProtocolMode::Legacy => self.handshake_legacy_http().await,
        }
    }

    /// Stateful Streamable HTTP `initialize` with legacy-SSE fallback on 404/405.
    async fn handshake_legacy_http(&mut self) -> Result<(), String> {
        match self.initialize().await {
            Ok(()) => Ok(()),
            Err(e) if self.legacy_fallback_possible(&e) => {
                let rpc = self.legacy_endpoint_rpc().await?;
                self.transport = Transport::LegacySse(rpc);
                self.initialize().await
            }
            Err(e) => Err(e),
        }
    }

    /// EXT-03b + EXT-03: the static headers for an HTTP connect —
    /// configured `headers`, then `headers_helper` output (8 KiB cap,
    /// failures inline), then the `bearer_token_env` bearer. Helper
    /// output carrying an `authorization` entry is dropped when ka
    /// adds its own bearer, so a transport never ships two.
    async fn http_headers(cfg: &McpServerConfig) -> Result<Vec<(String, String)>, String> {
        let mut headers = cfg.headers.clone();
        if let Some(helper) = &cfg.headers_helper {
            let extra = tokio::task::spawn_blocking({
                let helper = helper.clone();
                move || crate::mcp_oauth::run_headers_helper(&helper)
            })
            .await
            .map_err(|e| format!("mcp {}: headers_helper join failed: {e}", cfg.name))?
            .map_err(|e| format!("mcp {}: {e}", cfg.name))?;
            headers.extend(extra);
        }
        let mut bearer = None;
        if let Some(env_name) = &cfg.bearer_token_env {
            let token = std::env::var(env_name).map_err(|_| {
                format!(
                    "mcp {}: bearer_token_env {env_name:?} is not set in the environment",
                    cfg.name
                )
            })?;
            if token.trim().is_empty() {
                return Err(format!(
                    "mcp {}: bearer_token_env {env_name:?} is empty",
                    cfg.name
                ));
            }
            bearer = Some(token);
        }
        if bearer.is_some() {
            headers.retain(|(k, _)| !k.eq_ignore_ascii_case("authorization"));
        }
        if let Some(token) = bearer {
            headers.push(("Authorization".into(), format!("Bearer {token}")));
        }
        Ok(headers)
    }

    /// Whether the OAuth flow should run for this connect: config
    /// opt-in always; a 401 whose `WWW-Authenticate` names OAuth also
    /// triggers it (never under `bearer_token_env` — that override
    /// wins and OAuth stays off).
    fn oauth_due(cfg: &McpServerConfig, last_http: &Option<HttpError>) -> bool {
        if !cfg.oauth_enabled() {
            return false;
        }
        if cfg.oauth == Some(true) || cfg.oauth_client_id.is_some() {
            return true;
        }
        // scopes-only configs still wait for the server to ask
        last_http.as_ref().is_some_and(|e| {
            e.status == Some(401)
                && e.www_authenticate
                    .as_deref()
                    .is_some_and(|w| w.to_ascii_lowercase().contains("oauth"))
        })
    }

    /// Whether an initialize failure should trigger a legacy-SSE retry.
    fn legacy_fallback_possible(&self, err: &str) -> bool {
        matches!(self.transport, Transport::StreamableHttp(_))
            && (err.contains("status 404") || err.contains("status 405"))
    }

    /// Open the legacy-SSE GET stream and learn the messages endpoint.
    async fn legacy_endpoint_rpc(&mut self) -> Result<HttpRpc, String> {
        let Transport::StreamableHttp(old) = &self.transport else {
            return Err("legacy fallback: not an HTTP transport".to_string());
        };
        let base = old.url.clone();
        let headers = old.headers.clone();
        let auth = old.auth.clone();
        let client = old.client.clone();
        let resp = client
            .get(&base)
            .header("Accept", "text/event-stream")
            .send()
            .await
            .map_err(|e| format!("mcp sse: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("mcp sse: status {}", resp.status()));
        }
        let (ep_tx, ep_rx) = oneshot::channel::<String>();
        let pending = self.pending.clone();
        let (noise_tx, noise_rx) = mpsc::channel(64);
        let post_noise = noise_tx.clone();
        self.noise_rx = Some(noise_rx);
        tokio::spawn(sse_read_loop(resp, pending, noise_tx, Some(ep_tx)));
        let endpoint = tokio::time::timeout(REQUEST_TIMEOUT, ep_rx)
            .await
            .map_err(|_| "mcp sse: endpoint event timed out".to_string())?
            .map_err(|_| "mcp sse: reader dropped".to_string())?;
        let post_url = if endpoint.starts_with("http://") || endpoint.starts_with("https://") {
            endpoint
        } else {
            let (scheme, rest) = base.split_once("://").unwrap_or(("http", &base));
            let host = rest.split('/').next().unwrap_or(rest);
            format!("{scheme}://{host}{endpoint}")
        };
        if !same_origin(&base, &post_url) {
            return Err(format!(
                "mcp sse: refusing cross-origin endpoint {post_url:?} (expected origin of {base:?})"
            ));
        }
        Ok(HttpRpc {
            url: post_url,
            headers,
            session_id: None,
            client,
            auth,
            noise: Some(post_noise),
            protocol_version: PROTOCOL_VERSION.to_string(),
            stateless: false,
        })
    }

    /// The configured server name.
    pub fn name(&self) -> &str {
        &self.server_name
    }

    /// Whether this client is speaking MCP `2026-07-28` stateless Streamable HTTP.
    pub fn is_stateless(&self) -> bool {
        matches!(&self.transport, Transport::StreamableHttp(rpc) if rpc.stateless)
    }

    /// The active MCP protocol version negotiated on this transport.
    pub fn protocol_version(&self) -> &str {
        match &self.transport {
            Transport::StreamableHttp(rpc) | Transport::LegacySse(rpc) => {
                rpc.protocol_version.as_str()
            }
            Transport::Stdio { .. } => PROTOCOL_VERSION,
        }
    }

    /// Discovery payload returned by `server/discover`, when connected statelessly.
    pub fn server_discovery(&self) -> Option<&ServerDiscovery> {
        self.discovery.as_ref()
    }

    async fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: std::time::Duration,
    ) -> Result<Value, String> {
        let params = match &self.transport {
            Transport::StreamableHttp(rpc) if rpc.stateless => {
                attach_stateless_meta(params, &rpc.protocol_version)
            }
            _ => params,
        };
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.last_http = None;
        match &mut self.transport {
            // streamable HTTP: the response rides the POST itself
            Transport::StreamableHttp(rpc) => {
                let resp = tokio::time::timeout(timeout, rpc.post(&msg))
                    .await
                    .map_err(|_| format!("{method}: request timed out"))?
                    .map_err(|e| {
                        self.last_http = Some(e.clone());
                        e.message
                    })?
                    .ok_or_else(|| format!("{method}: no response body"))?;
                if let Some(err) = resp.get("error") {
                    return Err(format!("{method}: {err}"));
                }
                Ok(resp["result"].clone())
            }
            // stdio and legacy SSE: the write only submits the request;
            // responses arrive via the reader task, routed by id
            _ => {
                let (tx, rx) = oneshot::channel();
                self.pending.lock().await.insert(id, tx);
                self.send_msg(&msg).await?;
                let resp = tokio::time::timeout(timeout, rx)
                    .await
                    .map_err(|_| format!("{method}: server timed out"))?
                    .map_err(|_| format!("{method}: reader dropped the reply"))?;
                if let Some(err) = resp.get("error") {
                    return Err(format!("{method}: {err}"));
                }
                Ok(resp["result"].clone())
            }
        }
    }

    /// Submit a message on the write side (stdin line or HTTP POST).
    async fn send_msg(&mut self, msg: &Value) -> Result<(), String> {
        match &mut self.transport {
            Transport::Stdio { stdin, .. } => {
                let line = serde_json::to_string(msg).map_err(|e| format!("serialize: {e}"))?;
                stdin
                    .write_all(line.as_bytes())
                    .await
                    .map_err(|e| format!("write to server: {e}"))?;
                stdin
                    .write_all(b"\n")
                    .await
                    .map_err(|e| format!("write to server: {e}"))?;
                stdin
                    .flush()
                    .await
                    .map_err(|e| format!("write to server: {e}"))
            }
            Transport::StreamableHttp(rpc) | Transport::LegacySse(rpc) => {
                rpc.post(msg).await.map(|_| ()).map_err(|e| e.message)?;
                Ok(())
            }
        }
    }

    /// Answer a server-initiated request (EXT-05): the result half of
    /// a JSON-RPC response, id echoed verbatim.
    async fn respond(&mut self, id: &Value, result: Value) -> Result<(), String> {
        self.send_msg(&json!({"jsonrpc": "2.0", "id": id, "result": result}))
            .await
    }

    /// Answer a server-initiated request with a JSON-RPC error object
    /// (unsupported method, refused elicitation, sampling rejection).
    async fn respond_error(&mut self, id: &Value, code: i64, message: &str) -> Result<(), String> {
        self.send_msg(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {"code": code, "message": message},
        }))
        .await
    }

    /// The transport's live bearer token (oauth tests poison it to
    /// exercise the 401 → refresh → retry path).
    #[cfg(test)]
    pub fn test_bearer_mut(&mut self) -> Option<&mut String> {
        match &mut self.transport {
            Transport::StreamableHttp(rpc) | Transport::LegacySse(rpc) => {
                rpc.auth.as_mut().map(|a| &mut a.bearer)
            }
            Transport::Stdio { .. } => None,
        }
    }

    /// MCP `2026-07-28` stateless discovery RPC (`server/discover`).
    pub async fn discover(&mut self) -> Result<ServerDiscovery, String> {
        let result = self
            .request("server/discover", json!({}), REQUEST_TIMEOUT)
            .await?;
        Ok(ServerDiscovery::from_value(&result))
    }

    async fn initialize(&mut self) -> Result<(), String> {
        self.request(
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "ka", "version": env!("CARGO_PKG_VERSION")},
            }),
            REQUEST_TIMEOUT,
        )
        .await?;
        self.notify("notifications/initialized", json!({})).await?;
        Ok(())
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({"jsonrpc": "2.0", "method": method, "params": params});
        self.send_msg(&msg).await
    }

    async fn list_tools(&mut self) -> Result<Vec<McpTool>, String> {
        let result = self
            .request("tools/list", json!({}), REQUEST_TIMEOUT)
            .await?;
        parse_tools(&result, &self.server_name)
    }

    /// Invoke a tool; returns the concatenated text content (or a structured
    /// prompt description if the server returned MRTR `input_required` and no
    /// interactive ask loop is attached).
    pub async fn call_tool(&mut self, tool: &str, args: Value) -> Result<String, String> {
        self.call_tool_timeout(tool, args, REQUEST_TIMEOUT).await
    }

    /// [`Self::call_tool`] with an explicit per-call timeout (EXT-04
    /// `[[mcp]] tool_timeout_secs`).
    pub async fn call_tool_timeout(
        &mut self,
        tool: &str,
        args: Value,
        timeout: std::time::Duration,
    ) -> Result<String, String> {
        match self.call_tool_outcome(tool, args, timeout).await? {
            ToolCallOutcome::Completed(text) => Ok(text),
            // An unanswered elicitation is an aborted call, not a
            // success: surface the structured message as an error so
            // callers do not count it as a completed tool result.
            ToolCallOutcome::InputRequired(mrtr) => {
                Err(format_mrtr_unanswered(&self.server_name, tool, &mrtr))
            }
        }
    }

    /// Invoke a tool and preserve SEP-2322 MRTR `input_required` outcomes
    /// so callers wired to an interactive ask surface can elicit answers and
    /// retry via [`Self::call_tool_with_input_responses`].
    pub async fn call_tool_outcome(
        &mut self,
        tool: &str,
        args: Value,
        timeout: std::time::Duration,
    ) -> Result<ToolCallOutcome, String> {
        let result = self
            .request(
                "tools/call",
                json!({"name": tool, "arguments": args.as_object().cloned().unwrap_or_default()}),
                timeout,
            )
            .await?;
        classify_tool_call_result(&result)
    }

    /// Retry a `tools/call` after collecting SEP-2322 MRTR `inputResponses`.
    pub async fn call_tool_with_input_responses(
        &mut self,
        tool: &str,
        args: Value,
        responses: &[Value],
        continuation_token: Option<&Value>,
        timeout: std::time::Duration,
    ) -> Result<ToolCallOutcome, String> {
        let params = build_mrtr_retry_params(tool, &args, responses, continuation_token);
        let result = self.request("tools/call", params, timeout).await?;
        classify_tool_call_result(&result)
    }

    /// List resources advertised by the server.
    pub async fn list_resources(&mut self) -> Result<Vec<McpResource>, String> {
        let result = self
            .request("resources/list", json!({}), REQUEST_TIMEOUT)
            .await?;
        let items = result["resources"].as_array().ok_or_else(|| {
            "resources/list: no resources array (server may lack resources support)".to_string()
        })?;
        Ok(items
            .iter()
            .filter_map(|r| {
                Some(McpResource {
                    uri: r["uri"].as_str()?.to_string(),
                    name: r["name"].as_str().unwrap_or("").to_string(),
                    description: r["description"].as_str().unwrap_or("").to_string(),
                    mime_type: r["mimeType"].as_str().unwrap_or("text/plain").to_string(),
                })
            })
            .collect())
    }

    /// Read one resource; returns the concatenated text contents.
    pub async fn read_resource(&mut self, uri: &str) -> Result<String, String> {
        let result = self
            .request("resources/read", json!({"uri": uri}), REQUEST_TIMEOUT)
            .await?;
        let parts = result["contents"]
            .as_array()
            .ok_or_else(|| "resources/read: no contents array".to_string())?;
        let text: Vec<&str> = parts.iter().filter_map(|p| p["text"].as_str()).collect();
        if text.is_empty() {
            return Err(format!("resources/read {uri}: no text content"));
        }
        Ok(text.join("\n"))
    }

    /// List prompts advertised by the server with their argument names.
    pub async fn list_prompts(&mut self) -> Result<Vec<McpPrompt>, String> {
        let result = self
            .request("prompts/list", json!({}), REQUEST_TIMEOUT)
            .await?;
        let items = result["prompts"].as_array().ok_or_else(|| {
            "prompts/list: no prompts array (server may lack prompts support)".to_string()
        })?;
        Ok(items
            .iter()
            .filter_map(|p| {
                Some(McpPrompt {
                    server: self.server_name.clone(),
                    name: p["name"].as_str()?.to_string(),
                    description: p["description"].as_str().unwrap_or("").to_string(),
                    arguments: p["arguments"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|arg| arg["name"].as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default(),
                })
            })
            .collect())
    }

    /// Fetch a prompt; returns its messages as `role: text` lines.
    pub async fn get_prompt(
        &mut self,
        name: &str,
        args: &HashMap<String, String>,
    ) -> Result<String, String> {
        let result = self
            .request(
                "prompts/get",
                json!({
                    "name": name,
                    "arguments": args,
                }),
                REQUEST_TIMEOUT,
            )
            .await?;
        let messages = result["messages"]
            .as_array()
            .ok_or_else(|| "prompts/get: no messages array".to_string())?;
        let rendered: Vec<String> = messages
            .iter()
            .map(|m| {
                let role = m["role"].as_str().unwrap_or("user");
                let text = m
                    .pointer("/content/text")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                format!("{role}: {text}")
            })
            .collect();
        if rendered.is_empty() {
            return Err(format!("prompts/get {name}: empty"));
        }
        Ok(rendered.join("\n\n"))
    }

    /// Whether the server is still reachable: process liveness on
    /// stdio, an MCP `ping` round-trip on HTTP transports.
    pub async fn alive(&mut self) -> bool {
        match &mut self.transport {
            Transport::Stdio { child, .. } => matches!(child.try_wait(), Ok(None)),
            _ => self
                .request("ping", json!({}), REQUEST_TIMEOUT)
                .await
                .is_ok(),
        }
    }

    /// Reconnect after a transport death: rebuild the same transport
    /// from the config and re-handshake. Returns the fresh tools list
    /// so callers can diff against the old one.
    pub async fn reconnect(cfg: &McpServerConfig) -> Result<(Self, Vec<McpTool>), String> {
        Self::spawn_connect(cfg).await
    }
}

/// Long-running MCP bookkeeping messages the engine consumes to keep
/// its hand registry in step with reconnected/refreshed servers.
#[derive(Debug)]
pub enum Maintenance {
    /// A watchdog reconnected the server; the hand set is replaced.
    McpReconnected {
        server: String,
        tools: Vec<McpTool>,
        gained: i64,
    },
    /// A reconnect attempt chain failed; hands stay erroring.
    McpGaveUp { server: String },
    /// An explicit refresh observed a tool-set change.
    McpRefreshed {
        server: String,
        tools: Vec<McpTool>,
        delta: i64,
    },
    /// The background verification of a cache-started server finished:
    /// `changed` says whether the live list differs from the cached
    /// one the hands were registered from. The engine swaps hands only
    /// on change and refreshes the cache either way.
    McpVerified {
        server: String,
        tools: Vec<McpTool>,
        changed: bool,
    },
    /// EXT-05: a server-initiated JSON-RPC request reached the inbox
    /// (`elicitation/create`, `sampling/createMessage`, anything
    /// unknown). `roots/list` never leaves mcp — the pump answers it.
    McpServerRequest {
        server: String,
        id: Value,
        method: String,
        params: Value,
    },
    /// EXT-05: a server-initiated notification reached the inbox
    /// (`notifications/tools/list_changed`,
    /// `notifications/resources/updated`, anything unknown).
    McpServerNotification {
        server: String,
        method: String,
        params: Value,
    },
}

/// Watchdog timing (tests shrink everything).
#[derive(Debug, Clone)]
pub struct WatchdogTiming {
    /// Liveness poll interval.
    pub poll: std::time::Duration,
    /// Reconnect backoff steps before giving up.
    pub backoffs: [std::time::Duration; 3],
}

impl Default for WatchdogTiming {
    fn default() -> Self {
        Self {
            poll: std::time::Duration::from_secs(30),
            backoffs: [
                std::time::Duration::from_secs(2),
                std::time::Duration::from_secs(8),
                std::time::Duration::from_secs(32),
            ],
        }
    }
}

/// Shared, reconnectable handle to one MCP server: hands call through
/// it and the watchdog swaps the client after a successful reconnect.
#[derive(Clone)]
pub struct McpShared {
    cfg: McpServerConfig,
    cell: Arc<Mutex<Option<McpClient>>>,
    tools: Arc<parking_lot::Mutex<Vec<McpTool>>>,
    /// Server-initiated traffic (EXT-05): each installed client
    /// contributes its reader; [`pump_inbound`] takes and drains it.
    inbox: Arc<Mutex<Option<mpsc::Receiver<ServerMessage>>>>,
    /// OAuth flow hooks (EXT-03) threaded to every (re)connect.
    auth_hooks: crate::mcp_oauth::FlowHooks,
    /// Launch context (cwd + sandbox policy) every stdio (re)connect
    /// runs under.
    spawn_ctx: SpawnContext,
    /// Optional interactive ask bridge for SEP-2322 MRTR mid-call elicitation.
    elicit_bridge: Option<MrtrAskBridge>,
}

impl McpShared {
    /// Wrap a freshly connected client and its tool list. The client's
    /// server-initiated traffic moves into the inbox for the pump.
    pub fn new(cfg: McpServerConfig, mut client: McpClient, tools: Vec<McpTool>) -> Self {
        let inbox = client.noise_rx.take();
        Self {
            cfg,
            cell: Arc::new(Mutex::new(Some(client))),
            tools: Arc::new(parking_lot::Mutex::new(tools)),
            inbox: Arc::new(Mutex::new(inbox)),
            auth_hooks: crate::mcp_oauth::FlowHooks::default(),
            spawn_ctx: SpawnContext::default(),
            elicit_bridge: None,
        }
    }

    /// Builder: thread OAuth flow hooks (the engine's Note sink) into
    /// every subsequent connect, including watchdog reconnects.
    pub fn with_auth_hooks(mut self, hooks: crate::mcp_oauth::FlowHooks) -> Self {
        self.auth_hooks = hooks;
        self
    }

    /// Builder: the launch context every stdio (re)connect runs under —
    /// the session's cwd and sandbox policy — so a watchdog reconnect
    /// never drops the sandbox or the environment policy.
    pub fn with_spawn_context(mut self, ctx: SpawnContext) -> Self {
        self.spawn_ctx = ctx;
        self
    }

    /// The launch context every stdio (re)connect for this server uses.
    pub fn spawn_context(&self) -> &SpawnContext {
        &self.spawn_ctx
    }

    /// Builder: wire an interactive ask bridge for SEP-2322 MRTR
    /// `resultType: "input_required"` tool responses.
    pub fn with_elicit_bridge(mut self, bridge: MrtrAskBridge) -> Self {
        self.elicit_bridge = Some(bridge);
        self
    }

    /// The OAuth hooks every connect for this server carries.
    pub fn auth_hooks(&self) -> &crate::mcp_oauth::FlowHooks {
        &self.auth_hooks
    }

    /// The configured server name.
    pub fn name(&self) -> &str {
        &self.cfg.name
    }

    /// The server's configured policy ([`McpServerConfig`]).
    pub fn cfg(&self) -> &McpServerConfig {
        &self.cfg
    }

    /// The tools the model may see: the live tool list with the EXT-04
    /// `enabled_tools`/`disabled_tools` filters applied (`disabled`
    /// wins). Empty while disconnected.
    pub fn model_tools(&self) -> Vec<McpTool> {
        self.tools
            .lock()
            .clone()
            .into_iter()
            .filter(|t| self.cfg.tool_enabled(&t.raw_name, &t.name))
            .collect()
    }

    /// Find a policy-visible tool by raw or wire name (EXT-04: a
    /// filtered-out tool resolves to `None`).
    pub fn find_model_tool(&self, name: &str) -> Option<McpTool> {
        self.model_tools()
            .into_iter()
            .find(|t| t.raw_name == name || t.name == name)
    }

    /// The current tool list (empty while disconnected).
    pub fn tools(&self) -> Vec<McpTool> {
        self.tools.lock().clone()
    }

    /// A not-yet-connected shell over a CACHED tool list: hands can be
    /// registered against it immediately (startup never blocks on the
    /// handshake), calls answer "disconnected" until a client lands in
    /// the cell, and [`verify_initial`] fills it.
    pub fn placeholder(cfg: McpServerConfig, tools: Vec<McpTool>) -> Self {
        Self {
            cfg,
            cell: Arc::new(Mutex::new(None)),
            tools: Arc::new(parking_lot::Mutex::new(tools)),
            inbox: Arc::new(Mutex::new(None)),
            auth_hooks: crate::mcp_oauth::FlowHooks::default(),
            spawn_ctx: SpawnContext::default(),
            elicit_bridge: None,
        }
    }

    /// Whether the current client answers a liveness probe.
    pub async fn alive(&self) -> bool {
        let mut guard = self.cell.lock().await;
        match guard.as_mut() {
            Some(c) => c.alive().await,
            None => false,
        }
    }

    /// Invoke a tool through the current client.
    pub async fn call_tool(&self, tool: &str, args: Value) -> Result<String, String> {
        let mut guard = self.cell.lock().await;
        match guard.as_mut() {
            Some(c) => c.call_tool(tool, args).await,
            None => Err(format!("mcp {}: disconnected", self.cfg.name)),
        }
    }

    /// [`Self::call_tool`] through the EXT-04 policy: the configured
    /// `tool_timeout_secs` bounds the call and `output_limit` caps the
    /// result (truncation note appended). One entry point for both the
    /// eager per-tool hands and the lazy `mcp_call` path.
    ///
    /// Also drives SEP-2322 MRTR elicitation when the server answers
    /// `resultType: "input_required"`: surfaces prompts through the wired
    /// [`MrtrAskBridge`] (releasing the client lock while waiting for user
    /// input) and retries `tools/call` with `inputResponses`, or errors with
    /// a clear structured message when running headless / unanswered (an
    /// aborted elicitation is not a success).
    pub async fn call_model_tool(&self, tool: &str, args: Value) -> Result<String, String> {
        let timeout = self.cfg.effective_tool_timeout();
        let mut outcome = {
            let mut guard = self.cell.lock().await;
            match guard.as_mut() {
                Some(c) => {
                    match tokio::time::timeout(
                        timeout,
                        c.call_tool_outcome(tool, args.clone(), timeout),
                    )
                    .await
                    {
                        Ok(r) => r?,
                        Err(_) => {
                            return Err(format!(
                                "mcp {}: tool call timed out after {}s",
                                self.cfg.name,
                                timeout.as_secs()
                            ));
                        }
                    }
                }
                None => return Err(format!("mcp {}: disconnected", self.cfg.name)),
            }
        };

        let text = {
            let mut rounds = 0usize;
            loop {
                match outcome {
                    ToolCallOutcome::Completed(text) => break text,
                    ToolCallOutcome::InputRequired(mrtr) => {
                        let Some(bridge) = &self.elicit_bridge else {
                            return Err(format_mrtr_unanswered(&self.cfg.name, tool, &mrtr));
                        };
                        if mrtr.requests.is_empty() {
                            return Err(format_mrtr_unanswered(&self.cfg.name, tool, &mrtr));
                        }
                        if rounds >= MAX_MRTR_ROUNDS {
                            return Err(format!(
                                "mcp {}: tool {tool:?} exceeded {MAX_MRTR_ROUNDS} MRTR elicitation rounds",
                                self.cfg.name
                            ));
                        }
                        rounds += 1;
                        let mut responses = Vec::with_capacity(mrtr.requests.len());
                        let mut unavailable = false;
                        for req in &mrtr.requests {
                            let (tx, rx) = oneshot::channel();
                            if bridge
                                .send(MrtrAskRequest {
                                    server: self.cfg.name.clone(),
                                    ask: req.ask.clone(),
                                    reply: tx,
                                })
                                .await
                                .is_err()
                            {
                                unavailable = true;
                                break;
                            }
                            match rx.await {
                                Ok(MrtrAskReply::Choice(choice)) => {
                                    responses.push(build_mrtr_input_response(req, Some(choice)));
                                }
                                Ok(MrtrAskReply::Cancel) => {
                                    responses.push(build_mrtr_input_response(req, None));
                                }
                                Ok(MrtrAskReply::Unavailable) | Err(_) => {
                                    unavailable = true;
                                    break;
                                }
                            }
                        }
                        if unavailable {
                            return Err(format_mrtr_unanswered(&self.cfg.name, tool, &mrtr));
                        }
                        let mut guard = self.cell.lock().await;
                        outcome = match guard.as_mut() {
                            Some(c) => {
                                match tokio::time::timeout(
                                    timeout,
                                    c.call_tool_with_input_responses(
                                        tool,
                                        args.clone(),
                                        &responses,
                                        mrtr.continuation_token.as_ref(),
                                        timeout,
                                    ),
                                )
                                .await
                                {
                                    Ok(r) => r?,
                                    Err(_) => {
                                        return Err(format!(
                                            "mcp {}: tool call timed out after {}s",
                                            self.cfg.name,
                                            timeout.as_secs()
                                        ));
                                    }
                                }
                            }
                            None => return Err(format!("mcp {}: disconnected", self.cfg.name)),
                        };
                    }
                }
            }
        };

        Ok(match self.cfg.effective_output_limit() {
            Some(limit) if text.chars().count() > limit => {
                let cut: String = text.chars().take(limit).collect();
                format!("{cut}\n[mcp output truncated at {limit} chars]")
            }
            _ => text,
        })
    }

    /// List resources through the current client.
    pub async fn list_resources(&self) -> Result<Vec<McpResource>, String> {
        let mut guard = self.cell.lock().await;
        let Some(c) = guard.as_mut() else {
            return Err(format!("mcp {}: disconnected", self.cfg.name));
        };
        c.list_resources().await
    }

    /// Read one resource through the current client.
    pub async fn read_resource(&self, uri: &str) -> Result<String, String> {
        let mut guard = self.cell.lock().await;
        let Some(c) = guard.as_mut() else {
            return Err(format!("mcp {}: disconnected", self.cfg.name));
        };
        c.read_resource(uri).await
    }

    /// List prompts across this server.
    pub async fn list_prompts(&self) -> Result<Vec<McpPrompt>, String> {
        let mut guard = self.cell.lock().await;
        let Some(c) = guard.as_mut() else {
            return Err(format!("mcp {}: disconnected", self.cfg.name));
        };
        c.list_prompts().await
    }

    /// Fetch and render one prompt.
    pub async fn get_prompt(
        &self,
        name: &str,
        args: &HashMap<String, String>,
    ) -> Result<String, String> {
        let mut guard = self.cell.lock().await;
        let Some(c) = guard.as_mut() else {
            return Err(format!("mcp {}: disconnected", self.cfg.name));
        };
        c.get_prompt(name, args).await
    }

    /// Explicit tool refresh: re-list, install, and report the delta.
    pub async fn refresh_and_install(&self) -> Result<(Vec<McpTool>, i64), String> {
        let tools = self.refresh_tools().await?;
        let delta = tools.len() as i64 - self.tool_count() as i64;
        *self.tools.lock() = tools.clone();
        Ok((tools, delta))
    }

    /// List tools through the current client (explicit refresh).
    pub async fn refresh_tools(&self) -> Result<Vec<McpTool>, String> {
        let mut guard = self.cell.lock().await;
        let Some(c) = guard.as_mut() else {
            return Err(format!("mcp {}: disconnected", self.cfg.name));
        };
        let result = c.request("tools/list", json!({}), REQUEST_TIMEOUT).await?;
        parse_tools(&result, &self.cfg.name)
    }

    async fn install(&self, mut client: McpClient, tools: Vec<McpTool>) {
        // hand the fresh client's server-initiated traffic to the pump:
        // a previous receiver simply closes when its client drops
        let inbox = client.noise_rx.take();
        *self.cell.lock().await = Some(client);
        *self.tools.lock() = tools;
        *self.inbox.lock().await = inbox;
    }

    async fn mark_down(&self) {
        self.cell.lock().await.take();
    }

    fn tool_count(&self) -> usize {
        self.tools.lock().len()
    }

    /// Take the current inbox reader, if one is installed. The pump
    /// holds it until the client is swapped (the old receiver closes),
    /// then calls again for the new one.
    pub async fn take_inbox(&self) -> Option<mpsc::Receiver<ServerMessage>> {
        self.inbox.lock().await.take()
    }

    /// Answer a server-initiated request through the current client
    /// (EXT-05 elicitation/sampling/roots). Fails when disconnected —
    /// the request is moot then anyway.
    pub async fn respond(&self, id: &Value, result: Value) -> Result<(), String> {
        let mut guard = self.cell.lock().await;
        match guard.as_mut() {
            Some(c) => c.respond(id, result).await,
            None => Err(format!("mcp {}: disconnected", self.cfg.name)),
        }
    }

    /// [`Self::respond`] with a JSON-RPC error object.
    pub async fn respond_error(&self, id: &Value, code: i64, message: &str) -> Result<(), String> {
        let mut guard = self.cell.lock().await;
        match guard.as_mut() {
            Some(c) => c.respond_error(id, code, message).await,
            None => Err(format!("mcp {}: disconnected", self.cfg.name)),
        }
    }

    /// Kill the current stdio server process (watchdog tests).
    #[cfg(test)]
    pub async fn test_kill(&self) {
        if let Some(c) = self.cell.lock().await.as_mut() {
            if let Transport::Stdio { child, .. } = &mut c.transport {
                let _ = child.start_kill();
            }
        }
    }
}

/// Watch one server: poll liveness on [`WatchdogTiming::poll`]; on
/// death retry `spawn_connect` through the backoff steps, swapping the
/// shared client on success and reporting the tool diff. After the
/// last backoff fails the watchdog gives up (hands stay erroring).
pub async fn supervise(
    shared: McpShared,
    maintenance: mpsc::Sender<Maintenance>,
    timing: WatchdogTiming,
) {
    loop {
        tokio::time::sleep(timing.poll).await;
        if shared.alive().await {
            continue;
        }
        shared.mark_down().await;
        let mut restored = None;
        for delay in timing.backoffs {
            tokio::time::sleep(delay).await;
            if let Ok((client, tools)) = McpClient::spawn_connect_ctx(
                &shared.cfg,
                shared.auth_hooks(),
                shared.spawn_context(),
            )
            .await
            {
                restored = Some((client, tools));
                break;
            }
        }
        match restored {
            Some((client, tools)) => {
                let gained = tools.len() as i64 - shared.tool_count() as i64;
                shared.install(client, tools.clone()).await;
                maintenance
                    .send(Maintenance::McpReconnected {
                        server: shared.name().to_string(),
                        tools,
                        gained,
                    })
                    .await
                    .ok();
            }
            None => {
                maintenance
                    .send(Maintenance::McpGaveUp {
                        server: shared.name().to_string(),
                    })
                    .await
                    .ok();
                return;
            }
        }
    }
}

/// Immediate background handshake for a cache-started server, then —
/// success or failure — the watchdog takes over: chaining (rather
/// than spawning both) serializes the initial connect against
/// supervise's reconnects, so exactly one spawn_connect is ever in
/// flight and a slow-but-healthy server can't race a second process
/// or a bogus give-up.
pub async fn verify_initial(
    shared: McpShared,
    maintenance: mpsc::Sender<Maintenance>,
    timing: WatchdogTiming,
) {
    let cached = shared.tools();
    let cfg = shared.cfg.clone();
    if let Ok((client, tools)) =
        McpClient::spawn_connect_ctx(&cfg, shared.auth_hooks(), shared.spawn_context()).await
    {
        let changed = tools != cached;
        shared.install(client, tools.clone()).await;
        maintenance
            .send(Maintenance::McpVerified {
                server: shared.name().to_string(),
                tools,
                changed,
            })
            .await
            .ok();
    }
    supervise(shared, maintenance, timing).await;
}

/// EXT-05: drain one server's inbox for the engine. `roots/list` is
/// answered right here (cwd-scoped, no ask machinery needed);
/// everything else becomes a [`Maintenance`] message. Reconnects swap
/// the inbox reader — this loop re-takes it whenever the old one
/// closes. While disconnected it parks on a short poll (the watchdog
/// cadence dwarfs it).
pub async fn pump_inbound(
    shared: McpShared,
    cwd: std::path::PathBuf,
    maintenance: mpsc::Sender<Maintenance>,
) {
    loop {
        let Some(mut rx) = shared.take_inbox().await else {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            continue;
        };
        while let Some(msg) = rx.recv().await {
            match msg {
                ServerMessage::Request { id, method, params } => {
                    if method == "roots/list" {
                        let name = cwd
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_else(|| cwd.to_string_lossy().into_owned());
                        let uri = format!("file://{}", cwd.display());
                        let _ = shared
                            .respond(&id, json!({"roots": [{"uri": uri, "name": name}]}))
                            .await;
                        continue;
                    }
                    let _ = maintenance
                        .send(Maintenance::McpServerRequest {
                            server: shared.name().to_string(),
                            id,
                            method,
                            params,
                        })
                        .await;
                }
                ServerMessage::Notification { method, params } => {
                    let _ = maintenance
                        .send(Maintenance::McpServerNotification {
                            server: shared.name().to_string(),
                            method,
                            params,
                        })
                        .await;
                }
            }
        }
    }
}

/// Parse a tools/list result into prefixed [`McpTool`]s.
fn parse_tools(result: &Value, server_name: &str) -> Result<Vec<McpTool>, String> {
    let tools = result["tools"]
        .as_array()
        .ok_or_else(|| "tools/list: no tools array".to_string())?;
    Ok(tools
        .iter()
        .filter_map(|t| {
            let raw_name = t["name"].as_str()?.to_string();
            let description = t["description"].as_str().unwrap_or("").to_string();
            let schema = t
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let read_only_hint = t
                .get("annotations")
                .and_then(|a| a.get("readOnlyHint"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            Some(McpTool {
                name: wire_name(server_name, &raw_name),
                raw_name,
                description,
                schema,
                read_only_hint,
            })
        })
        .collect())
}
/// Collapse every character outside `[a-zA-Z0-9_-]` to `_`. Providers
/// reject function names off that pattern (`tools[n].function.name`),
/// so a dotted `server.tool` namespace never reaches the wire.
fn clean(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// The name the model sees: `{server}__{raw}`.
pub(crate) fn wire_name(server: &str, raw: &str) -> String {
    format!("{}__{}", clean(server), clean(raw))
}

/// The prefix every wire name from `server` shares. Feature toggles
/// hide a server's eager hands through it — same cleaning as
/// [`wire_name`], so an off-pattern server name still matches.
pub fn wire_prefix(server: &str) -> String {
    format!("{}__", clean(server))
}

/// Per-voice slot holding the MCP servers its session admits (`None` =
/// this voice owns no session: a read-only or team-member voice).
pub type SessionSlot = std::sync::Arc<parking_lot::RwLock<Option<Vec<String>>>>;

/// Child env carrying the session's admitted MCP server names as a JSON
/// array (empty array = none). A `ka mcp tools|call` run through `bash`
/// — CLI-mode discovery has no hand to hide — refuses any server it does
/// not list: the fail-closed twin of the feature toggles, allowlist and
/// safe mode, which a child process cannot see. JSON keeps names
/// containing the old comma separator unambiguous.
pub const SESSION_MCP_ENV: &str = "KA_SESSION_MCP";

/// The names in `servers` the live toggles admit: neither `mcp` nor
/// `mcp:<name>` disabled and — unless discovery is CLI mode, where MCP
/// rides `bash` instead of hands — admitted by the positive allowlist.
pub(crate) fn admitted_servers(
    features: &crate::features::FeatureToggles,
    servers: &[String],
    mcp_cli: bool,
) -> Vec<String> {
    servers
        .iter()
        .filter(|name| features.server_enabled(name) && (mcp_cli || features.server_allowed(name)))
        .cloned()
        .collect()
}

/// The env keys the session exports; nothing a child inherits from an
/// outer `ka` session may survive into it.
pub(crate) const SESSION_ENV_KEYS: [&str; 4] = [
    SESSION_MCP_ENV,
    SESSION_CONFIG_ENV,
    SESSION_PROFILE_ENV,
    SESSION_NO_USER_CONFIG_ENV,
];

/// The session's child env pairs: the admitted servers (JSON; only when
/// this voice owns a session) plus the process-wide config layers. The
/// values are names and paths, never secrets.
pub(crate) fn session_env_pairs(admitted: Option<&[String]>) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    if let Some(names) = admitted {
        pairs.push((
            SESSION_MCP_ENV.to_string(),
            serde_json::to_string(names).unwrap_or_else(|_| "[]".to_string()),
        ));
    }
    if let Some(config) = SESSION_CONFIG.read().clone() {
        if !config.configs.is_empty() {
            if let Ok(list) = std::env::join_paths(&config.configs) {
                pairs.push((
                    SESSION_CONFIG_ENV.to_string(),
                    list.to_string_lossy().into_owned(),
                ));
            }
        }
        if let Some(profile) = &config.profile {
            pairs.push((
                SESSION_PROFILE_ENV.to_string(),
                profile.to_string_lossy().into_owned(),
            ));
        }
        if config.skip_user {
            pairs.push((SESSION_NO_USER_CONFIG_ENV.to_string(), "1".to_string()));
        }
    }
    pairs
}

/// A POSIX shell prelude carrying the session pairs *inside* the child
/// shell. Used instead of `Command::env`: env-clearing sandbox backends
/// (bwrap `--clearenv`, the landlock trampoline) re-add only the
/// configured pass-through, so anything set on the backend process would
/// be dropped before the command runs. The four keys are cleared first:
/// a nested session must enforce only its own policy, not vars inherited
/// from an outer `ka`.
pub(crate) fn session_env_prelude(pairs: &[(String, String)]) -> String {
    let mut out = String::from("unset ");
    out.push_str(&SESSION_ENV_KEYS.join(" "));
    out.push('\n');
    for (name, value) in pairs {
        out.push_str(&format!("export {name}={}\n", shell_quote(value)));
    }
    out
}

/// POSIX single-quote quoting for one shell word.
fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// The config layers the running session was built from, for `ka mcp`
/// children. `None` = no session owns this process.
static SESSION_CONFIG: parking_lot::RwLock<Option<SessionConfig>> = parking_lot::RwLock::new(None);

/// Child env vars carrying [`SessionConfig`]: a path list of `--config`
/// files, the profile file, and whether the user layer was skipped.
pub const SESSION_CONFIG_ENV: &str = "KA_SESSION_CONFIG";
pub const SESSION_PROFILE_ENV: &str = "KA_SESSION_PROFILE";
pub const SESSION_NO_USER_CONFIG_ENV: &str = "KA_SESSION_NO_USER_CONFIG";

/// A session's non-default config layers, so a `ka mcp` child spawned by
/// `bash` resolves the same `[[mcp]]` servers the session did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionConfig {
    /// Extra `--config` files, in load order.
    pub configs: Vec<std::path::PathBuf>,
    /// The profile layer.
    pub profile: Option<std::path::PathBuf>,
    /// `--ignore-user-config` was given.
    pub skip_user: bool,
}

/// Publish the config layers the running session was built from.
pub fn set_session_config_sources(config: SessionConfig) {
    *SESSION_CONFIG.write() = Some(config);
}

/// Concatenate a tool result's text content parts.
fn extract_text(result: &Value) -> String {
    result["content"]
        .as_array()
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

/// Read one newline-delimited line from `reader`, capping buffered
/// memory at `cap` bytes. An oversized line is drained and reported as
/// [`CappedLine::Oversized`] so the caller can fail the waiter instead
/// of letting it time out.
enum CappedLine {
    Line(String),
    Oversized,
}

/// Fail every in-flight request: the response that would have answered
/// one of them was dropped, so waiting longer only burns the timeout.
async fn fail_pending(pending: &Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>, message: &str) {
    let err = json!({
        "jsonrpc": "2.0",
        "id": null,
        "error": {"code": -32603, "message": message},
    });
    let mut map = pending.lock().await;
    for (_, tx) in map.drain() {
        let _ = tx.send(err.clone());
    }
}

async fn read_capped_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    cap: usize,
) -> std::io::Result<Option<CappedLine>> {
    use tokio::io::AsyncBufReadExt;
    let mut buf: Vec<u8> = Vec::new();
    let mut oversized = false;
    loop {
        let chunk = reader.fill_buf().await?;
        if chunk.is_empty() {
            if buf.is_empty() && !oversized {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = chunk.iter().position(|&b| b == b'\n') {
            if !oversized && buf.len().saturating_add(nl) <= cap {
                buf.extend_from_slice(&chunk[..nl]);
            } else {
                oversized = true;
            }
            reader.consume(nl + 1);
            break;
        } else {
            let len = chunk.len();
            if !oversized && buf.len().saturating_add(len) <= cap {
                buf.extend_from_slice(chunk);
            } else {
                oversized = true;
                buf.clear();
            }
            reader.consume(len);
        }
    }
    if oversized {
        return Ok(Some(CappedLine::Oversized));
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(Some(CappedLine::Line(
        String::from_utf8_lossy(&buf).into_owned(),
    )))
}

/// Reader task: one JSON-RPC message per line, responses routed by id.
async fn read_loop(
    stdout: ChildStdout,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    noise: mpsc::Sender<ServerMessage>,
) {
    let mut reader = BufReader::new(stdout);
    while let Ok(Some(item)) = read_capped_line(&mut reader, MCP_BODY_CAP).await {
        let line = match item {
            CappedLine::Line(line) => line,
            CappedLine::Oversized => {
                fail_pending(&pending, "mcp: response line exceeded the size limit").await;
                continue;
            }
        };
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        route_message(msg, &pending, &noise).await;
    }
}

/// Route one decoded JSON-RPC message: requests/notifications by
/// method (server-initiated, EXT-05), responses by id. The method
/// check runs first — a server-initiated request also carries a
/// numeric id, and must never land in the pending-response map.
async fn route_message(
    msg: Value,
    pending: &Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    noise: &mpsc::Sender<ServerMessage>,
) {
    if msg.get("method").is_some() {
        if let Some(message) = classify_frame(msg) {
            // Non-blocking send: a server notification flood must never
            // stall the reader loop and deadlock pending responses.
            let _ = noise.try_send(message);
        }
    } else if let Some(id) = msg["id"].as_u64() {
        if let Some(tx) = pending.lock().await.remove(&id) {
            tx.send(msg).ok();
        }
    }
}

/// Legacy-SSE reader task: consume the long-lived GET stream, capture
/// the `endpoint` event, route subsequent data frames like stdio lines.
async fn sse_read_loop(
    mut resp: reqwest::Response,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    noise: mpsc::Sender<ServerMessage>,
    endpoint_tx: Option<oneshot::Sender<String>>,
) {
    let mut buf = String::new();
    let mut endpoint_tx = endpoint_tx;
    loop {
        match resp.chunk().await {
            Ok(Some(bytes)) => {
                if buf.len().saturating_add(bytes.len()) > MCP_BODY_CAP {
                    buf.clear();
                    fail_pending(&pending, "mcp: SSE frame exceeded the size limit").await;
                    continue;
                }
                buf.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(pos) = buf.find("\n\n") {
                    let frame: String = buf.drain(..pos + 2).collect();
                    let mut event = String::new();
                    let mut data = String::new();
                    for line in frame.lines() {
                        if let Some(v) = line.strip_prefix("event:") {
                            event = v.trim().to_string();
                        } else if let Some(v) = line.strip_prefix("data:") {
                            if !data.is_empty() {
                                data.push('\n');
                            }
                            data.push_str(v.trim());
                        }
                    }
                    if event == "endpoint" {
                        if let Some(tx) = endpoint_tx.take() {
                            tx.send(data.clone()).ok();
                        }
                        continue;
                    }
                    let Ok(msg) = serde_json::from_str::<Value>(&data) else {
                        continue;
                    };
                    route_message(msg, &pending, &noise).await;
                }
            }
            Ok(None) => break,
            Err(_) => break,
        }
    }
}

/// Bridge an MCP tool into the hand registry. External tools always pay
/// the exec-tier gate: the engine knows nothing about what they do.
pub struct McpHand {
    tool: McpTool,
    shared: McpShared,
}

impl McpHand {
    /// Wrap one advertised tool.
    pub fn new(tool: McpTool, shared: McpShared) -> Self {
        Self { tool, shared }
    }
}

impl crate::hands::Hand for McpHand {
    fn def(&self) -> crate::hands::HandDef {
        crate::hands::HandDef {
            name: self.tool.name.clone(),
            description: if self.tool.description.is_empty() {
                format!("MCP tool {}", self.tool.name)
            } else {
                self.tool.description.clone()
            },
            parameters: self.tool.schema.clone(),
            clearance: crate::hands::Clearance::Exec,
            read_only: self.tool.read_only_hint,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        _ctx: &'a crate::hands::HandContext,
    ) -> std::pin::Pin<Box<dyn Future<Output = crate::hands::ToolOutput> + Send + 'a>> {
        let tool = self.tool.raw_name.clone();
        let args = args.clone();
        let shared = self.shared.clone();
        Box::pin(async move {
            // EXT-04: the per-server timeout + output cap ride this path
            match shared.call_model_tool(&tool, args).await {
                Ok(text) if text.trim().is_empty() => {
                    crate::hands::ToolOutput::ok("(empty result)".to_string())
                }
                Ok(text) => crate::hands::ToolOutput::ok(text),
                Err(e) => crate::hands::ToolOutput::err(e),
            }
        })
    }
}

/// Lazy-discovery call hand ([tools.mcp] discovery = "lazy"): one hand
/// stands in for every server's tools, so a fleet of MCP servers costs
/// one tool definition instead of dozens. Omitting `tool` lists a
/// server's tools; with `tool` it invokes. Same exec-tier gate as the
/// eager per-tool hands. Per-server feature toggles (`mcp:<name>`)
/// filter the listing and reject calls at execute time.
pub struct McpCallHand {
    servers: Vec<McpShared>,
    features: crate::features::FeatureSlot,
}

impl McpCallHand {
    /// One hand over every connected server.
    pub fn new(servers: Vec<McpShared>, features: crate::features::FeatureSlot) -> Self {
        Self { servers, features }
    }

    /// Servers visible to the model right now.
    fn visible(&self) -> Vec<&McpShared> {
        let features = self.features.read();
        self.servers
            .iter()
            .filter(|s| features.server_enabled(s.name()))
            .collect()
    }

    fn find(&self, server: &str) -> Result<&McpShared, String> {
        if let Some(shared) = self.servers.iter().find(|s| s.name() == server) {
            if !self.features.read().server_enabled(server) {
                return Err(format!(
                    "mcp_call: server {server:?} is disabled by a session feature toggle \
                     (`mcp:{server}`); it is unavailable until the user re-enables it"
                ));
            }
            return Ok(shared);
        }
        Err(format!(
            "mcp_call: no such server {server:?} (have: {})",
            self.visible()
                .iter()
                .map(|s| s.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

impl crate::hands::Hand for McpCallHand {
    fn def(&self) -> crate::hands::HandDef {
        let mut listing = String::from(
            "Call a tool on a configured MCP server (external execution). Omit `tool` \
             to list that server's tools first. Servers: ",
        );
        for s in self.visible() {
            listing.push_str(&format!("{} ({} tools), ", s.name(), s.model_tools().len()));
        }
        crate::hands::HandDef {
            name: "mcp_call".to_string(),
            description: listing,
            parameters: json!({
                "type": "object",
                "properties": {
                    "server": {"type": "string", "description": "Server name (required)"},
                    "tool": {"type": "string", "description": "Tool name from the listing; omit to list tools"},
                    "arguments": {"type": "object", "description": "Tool arguments (default {})"}
                },
                "required": ["server"]
            }),
            clearance: crate::hands::Clearance::Exec,
            read_only: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        _ctx: &'a crate::hands::HandContext,
    ) -> std::pin::Pin<Box<dyn Future<Output = crate::hands::ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let Some(server) = args.get("server").and_then(Value::as_str) else {
                return crate::hands::ToolOutput::err("mcp_call: missing required 'server'");
            };
            let shared = match self.find(server) {
                Ok(s) => s,
                Err(e) => return crate::hands::ToolOutput::err(e),
            };
            let Some(tool) = args.get("tool").and_then(Value::as_str) else {
                let mut out = String::new();
                for t in shared.model_tools() {
                    let desc = if t.description.is_empty() {
                        String::new()
                    } else {
                        format!(" — {}", truncate_chars(&t.description, 140))
                    };
                    out.push_str(&format!("- {}{desc}\n", t.name));
                }
                return if out.is_empty() {
                    crate::hands::ToolOutput::ok(format!(
                        "mcp {server}: no tools listed (disconnected?)"
                    ))
                } else {
                    crate::hands::ToolOutput::ok(out)
                };
            };
            // EXT-04: a policy-filtered tool refuses here — it never
            // reaches the server
            let Some(target) = shared.find_model_tool(tool) else {
                return crate::hands::ToolOutput::err(format!(
                    "mcp_call: tool {tool:?} is not available on server {server:?} \
                     (filtered by the [[mcp]] enabled_tools/disabled_tools policy, \
                     unknown, or the server is disconnected)"
                ));
            };
            // An explicit `null` (strict-mode optional arg) means the
            // same as an omitted one: no arguments.
            let call_args = match args.get("arguments") {
                Some(v) if !v.is_null() => v.clone(),
                _ => json!({}),
            };
            // EXT-04: the per-server timeout + output cap ride this path
            match shared.call_model_tool(&target.raw_name, call_args).await {
                Ok(text) if text.trim().is_empty() => {
                    crate::hands::ToolOutput::ok("(empty result)".to_string())
                }
                Ok(text) => crate::hands::ToolOutput::ok(text),
                Err(e) => crate::hands::ToolOutput::err(e),
            }
        })
    }
}

/// EXT-05 elicitation, simplified: what the user is asked and how the
/// chosen option maps back into the MCP result. One question per
/// request — the first schema property drives the options.
#[derive(Debug, Clone, PartialEq)]
pub struct ElicitAsk {
    /// The question text (`message` + property context).
    pub question: String,
    /// The selectable options (index-referenced by the surface).
    pub options: Vec<String>,
    /// The schema property the answer fills (`None` = plain
    /// accept/decline on the message).
    pub prop: Option<String>,
    /// The enum values when the property is a choice.
    pub enum_values: Vec<String>,
    /// `Some(true)`/`Some(false)` when the property is boolean.
    pub boolean: Option<bool>,
}

/// Build the ask for an `elicitation/create` request. The schema is
/// simplified: the FIRST property wins — an `enum` string renders its
/// values as options, a boolean renders true/false, a free-form
/// string renders accept-empty/decline; with no properties the ask is
/// a plain accept/decline on the message.
pub fn elicitation_ask(params: &Value) -> ElicitAsk {
    const MSG_CAP: usize = 2048;
    const OPTIONS_CAP: usize = 32;
    let message: String = params["message"]
        .as_str()
        .unwrap_or("(the server requests input)")
        .chars()
        .take(MSG_CAP)
        .collect();
    let props = params["requestedSchema"]["properties"].as_object();
    let Some((prop, schema)) = props.and_then(|p| p.iter().next()) else {
        return ElicitAsk {
            question: message,
            options: vec!["accept".into(), "decline".into()],
            prop: None,
            enum_values: Vec::new(),
            boolean: None,
        };
    };
    let question = format!("{message} (requested: {prop})");
    let enum_values: Vec<String> = schema["enum"]
        .as_array()
        .map(|a| {
            a.iter()
                .take(OPTIONS_CAP.saturating_sub(1))
                .map(|v| match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    if !enum_values.is_empty() {
        let mut options = enum_values.clone();
        options.push("decline".into());
        return ElicitAsk {
            question,
            options,
            prop: Some(prop.clone()),
            enum_values,
            boolean: None,
        };
    }
    if schema["type"].as_str() == Some("boolean") {
        return ElicitAsk {
            question,
            options: vec!["true".into(), "false".into(), "decline".into()],
            prop: Some(prop.clone()),
            enum_values: Vec::new(),
            boolean: Some(true),
        };
    }
    ElicitAsk {
        question,
        options: vec!["accept (empty value)".into(), "decline".into()],
        prop: Some(prop.clone()),
        enum_values: Vec::new(),
        boolean: None,
    }
}

/// Map the ask answer back into the MCP elicitation result:
/// `{"action": "accept"|"decline"|"cancel", "content"?: {…}}`.
/// `None` (surface abort) maps to `cancel`.
pub fn elicitation_result(choice: Option<usize>, ask: &ElicitAsk) -> Value {
    let Some(choice) = choice else {
        return json!({"action": "cancel"});
    };
    let decline = json!({"action": "decline"});
    let Some(prop) = &ask.prop else {
        return match choice {
            0 => json!({"action": "accept"}),
            _ => decline,
        };
    };
    let content = |v: Value| {
        let mut map = serde_json::Map::new();
        map.insert(prop.clone(), v);
        json!({"action": "accept", "content": map})
    };
    if !ask.enum_values.is_empty() {
        return match ask.enum_values.get(choice) {
            Some(v) => content(Value::String(v.clone())),
            _ => decline,
        };
    }
    if ask.boolean == Some(true) {
        return match choice {
            0 => content(Value::Bool(true)),
            1 => content(Value::Bool(false)),
            _ => decline,
        };
    }
    match choice {
        0 => content(Value::String(String::new())),
        _ => decline,
    }
}

/// One parsed input request from a SEP-2322 MRTR `tools/call` response
/// (`resultType == "input_required"`).
#[derive(Debug, Clone, PartialEq)]
pub struct MrtrInputRequest {
    /// Request identifier echoed back in `inputResponses` when supplied.
    pub id: Option<Value>,
    /// Optional request kind (`"elicitation"`, `"form"`, `"url"`, …).
    pub kind: Option<String>,
    /// Original JSON object returned by the server.
    pub raw: Value,
    /// Simplified ask built through ka's existing [`elicitation_ask`] seam.
    pub ask: ElicitAsk,
}

/// Parsed SEP-2322 MRTR `input_required` payload from a `tools/call` result.
#[derive(Debug, Clone, PartialEq)]
pub struct MrtrInputRequired {
    /// Ordered input requests returned by the server.
    pub requests: Vec<MrtrInputRequest>,
    /// Optional continuation/state token to echo on retry.
    pub continuation_token: Option<Value>,
    /// Accompanying text content parts, if any.
    pub text: String,
}

/// Outcome of one `tools/call` JSON-RPC round trip.
#[derive(Debug, Clone, PartialEq)]
pub enum ToolCallOutcome {
    /// Normal completed tool result text.
    Completed(String),
    /// Server requested additional user input via MRTR (`SEP-2322`).
    InputRequired(MrtrInputRequired),
}

/// Surface reply to one mid-call MRTR elicitation ask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MrtrAskReply {
    /// The user selected option index `usize`.
    Choice(usize),
    /// The user cancelled/aborted the elicitation.
    Cancel,
    /// No interactive surface can answer (headless / `dont_ask` / `prompt_policy = deny`).
    Unavailable,
}

/// Mid-call MRTR elicitation request forwarded from `McpShared` to `Voice`.
pub struct MrtrAskRequest {
    /// Server name for display context.
    pub server: String,
    /// Parsed elicitation question and selectable options.
    pub ask: ElicitAsk,
    /// One-shot reply channel back into the waiting tool call.
    pub reply: oneshot::Sender<MrtrAskReply>,
}

/// Interactive ask bridge wired from `Voice` into `McpShared`.
pub type MrtrAskBridge = mpsc::Sender<MrtrAskRequest>;

/// Classify a decoded `tools/call` JSON-RPC result into completion, error,
/// or SEP-2322 MRTR `input_required`.
fn classify_tool_call_result(result: &Value) -> Result<ToolCallOutcome, String> {
    if let Some(mrtr) = parse_mrtr_input_required(result) {
        return Ok(ToolCallOutcome::InputRequired(mrtr));
    }
    if result["isError"].as_bool().unwrap_or(false) {
        return Err(extract_text(result));
    }
    Ok(ToolCallOutcome::Completed(extract_text(result)))
}

/// Parse a SEP-2322 MRTR `resultType: "input_required"` response.
/// Returns `None` for normal completed or error tool results.
pub fn parse_mrtr_input_required(result: &Value) -> Option<MrtrInputRequired> {
    if result.get("resultType").and_then(Value::as_str) != Some("input_required") {
        return None;
    }
    let requests = result
        .get("inputRequests")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    let id = item.get("id").filter(|v| !v.is_null()).cloned();
                    let kind = item
                        .get("type")
                        .or_else(|| item.get("kind"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let ask_source = if item.get("message").is_none()
                        && item.get("requestedSchema").is_none()
                        && item.get("params").is_some_and(Value::is_object)
                    {
                        &item["params"]
                    } else {
                        item
                    };
                    MrtrInputRequest {
                        id,
                        kind,
                        raw: item.clone(),
                        ask: elicitation_ask(ask_source),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let continuation_token = result
        .get("continuationToken")
        .filter(|v| !v.is_null())
        .cloned();
    Some(MrtrInputRequired {
        requests,
        continuation_token,
        text: extract_text(result),
    })
}

/// Format one `inputResponses` entry from a parsed [`MrtrInputRequest`] and
/// user choice (`None` = cancel).
pub fn build_mrtr_input_response(req: &MrtrInputRequest, choice: Option<usize>) -> Value {
    let mut entry = elicitation_result(choice, &req.ask);
    if let (Some(id), Some(obj)) = (&req.id, entry.as_object_mut()) {
        obj.insert("id".to_string(), id.clone());
    }
    entry
}

/// Build the retry `tools/call` params carrying `inputResponses` (and
/// echoing `continuationToken` when provided by the server).
pub fn build_mrtr_retry_params(
    tool: &str,
    args: &Value,
    responses: &[Value],
    continuation_token: Option<&Value>,
) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("name".to_string(), Value::String(tool.to_string()));
    obj.insert(
        "arguments".to_string(),
        Value::Object(args.as_object().cloned().unwrap_or_default()),
    );
    obj.insert(
        "inputResponses".to_string(),
        Value::Array(responses.to_vec()),
    );
    if let Some(token) = continuation_token {
        obj.insert("continuationToken".to_string(), token.clone());
    }
    Value::Object(obj)
}

/// Render a clear structured message when a server returns MRTR
/// `input_required` and no interactive answer can be collected.
pub fn format_mrtr_unanswered(server: &str, tool: &str, req: &MrtrInputRequired) -> String {
    let mut out =
        format!("mcp {server}/{tool}: input_required (interactive elicitation unavailable)\n");
    if !req.text.trim().is_empty() {
        out.push_str(&format!("{}\n", req.text.trim()));
    }
    for (idx, item) in req.requests.iter().enumerate() {
        let label = item
            .id
            .as_ref()
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| item.id.as_ref().map(Value::to_string))
            .unwrap_or_else(|| format!("#{}", idx + 1));
        out.push_str(&format!(
            "- [{label}] {} (options: {})\n",
            item.ask.question,
            item.ask.options.join(" | ")
        ));
    }
    out.trim_end().to_string()
}

/// Char-boundary truncate with ellipsis (listing caps).
fn truncate_chars(s: &str, cap: usize) -> String {
    if s.chars().count() > cap {
        let cut: String = s.chars().take(cap).collect();
        format!("{cut}…")
    } else {
        s.to_string()
    }
}

/// The built-in `mcp` meta-hand: browse server resources and prompts
/// without burning a model turn on discovery. Read-clearance: listing
/// and reading never mutate server state. Per-server feature toggles
/// (`mcp:<name>`) filter the listing and reject calls at execute time.
pub struct McpMetaHand {
    servers: Vec<McpShared>,
    features: crate::features::FeatureSlot,
}

impl McpMetaHand {
    /// One hand over every connected server.
    pub fn new(servers: Vec<McpShared>, features: crate::features::FeatureSlot) -> Self {
        Self { servers, features }
    }

    fn find(&self, server: &str) -> Result<&McpShared, String> {
        if let Some(shared) = self.servers.iter().find(|s| s.name() == server) {
            if !self.features.read().server_enabled(server) {
                return Err(format!(
                    "mcp: server {server:?} is disabled by a session feature toggle \
                     (`mcp:{server}`); it is unavailable until the user re-enables it"
                ));
            }
            return Ok(shared);
        }
        Err(format!(
            "mcp: no such server {server:?} (have: {})",
            self.servers
                .iter()
                .map(|s| s.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

impl crate::hands::Hand for McpMetaHand {
    fn def(&self) -> crate::hands::HandDef {
        crate::hands::HandDef {
            name: "mcp".to_string(),
            description: "Browse MCP servers: list resources, read one resource, or list                           prompts. Actions: {\"action\": \"resources\", \"server\": \"name\"} |                           {\"action\": \"resource\", \"server\": \"name\", \"uri\": \"...\"} |                           {\"action\": \"prompts\"}."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["resources", "resource", "prompts"],
                               "description": "Which browse operation to run"},
                    "server": {"type": "string", "description": "Server name (required)"},
                    "uri": {"type": "string", "description": "Resource URI (resource action)"}
                },
                "required": ["action"]
            }),
            clearance: crate::hands::Clearance::Read,
            read_only: true,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        _ctx: &'a crate::hands::HandContext,
    ) -> std::pin::Pin<Box<dyn Future<Output = crate::hands::ToolOutput> + Send + 'a>> {
        let servers = self.servers.clone();
        Box::pin(async move {
            let action = args["action"].as_str().unwrap_or("");
            let server = args["server"].as_str().unwrap_or_default().to_string();
            match action {
                "resources" => {
                    let mut out = String::new();
                    for shared in &servers {
                        if !server.is_empty() && shared.name() != server {
                            continue;
                        }
                        match shared.list_resources().await {
                            Ok(items) => {
                                out.push_str(&format!(
                                    "{}: {} resource(s)\n",
                                    shared.name(),
                                    items.len()
                                ));
                                for r in items {
                                    out.push_str(&format!(
                                        "  {} — {} ({})\n",
                                        r.uri,
                                        if r.name.is_empty() {
                                            &r.description
                                        } else {
                                            &r.name
                                        },
                                        r.mime_type
                                    ));
                                }
                            }
                            Err(e) => out.push_str(&format!("{}: {e}\n", shared.name())),
                        }
                    }
                    if out.is_empty() {
                        out.push_str("(no servers matched)\n");
                    }
                    crate::hands::ToolOutput::ok(out)
                }
                "resource" => {
                    if server.is_empty() {
                        return crate::hands::ToolOutput::err("resource: 'server' required");
                    }
                    let Some(uri) = args["uri"].as_str() else {
                        return crate::hands::ToolOutput::err("resource: 'uri' required");
                    };
                    let shared = match self.find(&server) {
                        Ok(s) => s,
                        Err(e) => return crate::hands::ToolOutput::err(e),
                    };
                    match shared.read_resource(uri).await {
                        Ok(text) => crate::hands::ToolOutput::ok(text),
                        Err(e) => crate::hands::ToolOutput::err(e),
                    }
                }
                "prompts" => {
                    let mut out = String::new();
                    for shared in &servers {
                        match shared.list_prompts().await {
                            Ok(items) => {
                                for p in items {
                                    out.push_str(&format!(
                                        "{}/{} ({})\n",
                                        p.server,
                                        p.name,
                                        if p.arguments.is_empty() {
                                            "no args".to_string()
                                        } else {
                                            format!("args: {}", p.arguments.join(", "))
                                        }
                                    ));
                                }
                            }
                            Err(e) => out.push_str(&format!("{}: {e}\n", shared.name())),
                        }
                    }
                    if out.is_empty() {
                        out.push_str("(no prompts advertised)\n");
                    }
                    crate::hands::ToolOutput::ok(out)
                }
                other => crate::hands::ToolOutput::err(format!(
                    "mcp: unknown action {other:?} (resources | resource | prompts)"
                )),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::hands::Hand;

    /// A fake MCP stdio server in python: initialize, tools/list (one
    /// echo tool), tools/call returns the arguments as text.
    const FAKE_SERVER: &str = r#"
import json, sys
def send(o): sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    try: m = json.loads(line)
    except Exception: continue
    if m.get("method") == "initialize":
        send({"jsonrpc":"2.0","id":m["id"],"result":{"protocolVersion":m["params"]["protocolVersion"],"capabilities":{"tools":{}},"serverInfo":{"name":"fake","version":"0"}}})
    elif m.get("method") == "notifications/initialized":
        pass
    elif m.get("method") == "tools/list":
        send({"jsonrpc":"2.0","id":m["id"],"result":{"tools":[{"name":"echo","description":"echo the text","inputSchema":{"type":"object","properties":{"text":{"type":"string"}}}}]}})
    elif m.get("method") == "tools/call":
        if m["params"]["name"] != "echo":
            send({"jsonrpc":"2.0","id":m["id"],"result":{"isError":True,"content":[{"type":"text","text":"unknown tool: " + m["params"]["name"]}]}})
        else:
            text = m["params"]["arguments"].get("text","")
            send({"jsonrpc":"2.0","id":m["id"],"result":{"content":[{"type":"text","text":"echo: " + text}]}})
"#;

    fn python3_available() -> bool {
        std::process::Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn cfg() -> McpServerConfig {
        McpServerConfig {
            name: "fake".to_string(),
            command: Some("python3".to_string()),
            args: vec!["-c".to_string(), FAKE_SERVER.to_string()],
            env: HashMap::new(),
            url: None,
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None,
        }
    }

    #[tokio::test]
    async fn handshake_lists_and_calls_tools() {
        if !python3_available() {
            return;
        }
        let (mut client, tools) = McpClient::spawn_connect(&cfg()).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "fake__echo");
        assert!(tools[0].description.contains("echo"));
        let out = client
            .call_tool("echo", json!({"text": "hello"}))
            .await
            .unwrap();
        assert_eq!(out, "echo: hello");
        assert!(client.alive().await);
    }

    #[tokio::test]
    async fn mcp_call_hand_treats_null_arguments_as_empty_object() {
        // Strict mode makes optional args explicit nulls; `arguments:
        // null` must ride as an empty argument object, not as JSON null.
        if !python3_available() {
            return;
        }
        let (client, tools) = McpClient::spawn_connect(&cfg()).await.unwrap();
        let hand = McpCallHand::new(
            vec![McpShared::new(cfg(), client, tools)],
            crate::features::FeatureToggles::slot(Vec::new()),
        );
        let ctx = crate::hands::HandContext {
            cwd: std::env::temp_dir(),
            ledger: std::sync::Arc::new(parking_lot::Mutex::new(crate::hands::Ledger::default())),
            spill: std::sync::Arc::new(crate::hands::Spill::new()),
            snapshots: std::sync::Arc::new(parking_lot::Mutex::new(
                crate::hands::snapshots::Snapshots::inert(),
            )),
            jobs: std::sync::Arc::new(crate::hands::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        };
        let null_out = hand
            .execute(
                &json!({"server": "fake", "tool": "echo", "arguments": null}),
                &ctx,
            )
            .await;
        assert!(!null_out.is_error, "{}", null_out.content);
        assert_eq!(null_out.content, "echo: ");
        let real_out = hand
            .execute(
                &json!({"server": "fake", "tool": "echo", "arguments": {"text": "hi"}}),
                &ctx,
            )
            .await;
        assert!(!real_out.is_error, "{}", real_out.content);
        assert_eq!(real_out.content, "echo: hi");
    }

    #[tokio::test]
    async fn unknown_tool_errors() {
        if !python3_available() {
            return;
        }
        let (mut client, _tools) = McpClient::spawn_connect(&cfg()).await.unwrap();
        let err = client.call_tool("nope", json!({})).await.unwrap_err();
        assert!(err.contains("unknown tool"), "{err}");
    }

    #[tokio::test]
    async fn bad_command_reports_spawn_error() {
        let mut bad = cfg();
        bad.command = Some("ka-no-such-binary".to_string());
        let err = McpClient::spawn_connect(&bad).await.unwrap_err();
        assert!(err.contains("spawn"), "{err}");
    }

    #[test]
    fn config_requires_exactly_one_transport() {
        let mut c = cfg();
        assert!(c.validate().is_ok());
        c.url = Some("http://127.0.0.1:1/mcp".into());
        assert!(c.validate().is_err(), "both set must error");
        c.command = None;
        assert!(c.validate().is_ok());
        c.url = None;
        assert!(c.validate().is_err(), "neither set must error");
    }

    // ------------------------------------------------------------- HTTP

    /// The endpoint every HTTP fixture below is configured at, so the
    /// request line the client's own requests carry is `POST /mcp`
    /// (`HttpRpc::post_once` POSTs to the configured URL).
    const MCP_REQUEST_LINE: &str = "POST /mcp";

    /// How long a connection gets to finish its request before a
    /// fixture stops waiting for it.
    const REQUEST_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

    /// Read one complete HTTP request (head + body) off `sock`; `None`
    /// when its request line does not start with one of `request_lines`
    /// — the fate too of a connection that closes, resets, or fails to
    /// finish within `read_timeout`. Stray connections — port probers on
    /// the host reach a fresh loopback listener with bare `GET /`
    /// requests — are answered `404` and closed here, so they never
    /// reach a fixture's handler or consume a response meant for the
    /// client.
    async fn read_request(
        mut sock: tokio::net::TcpStream,
        request_lines: &[&str],
        read_timeout: std::time::Duration,
    ) -> Option<(tokio::net::TcpStream, Vec<u8>)> {
        use tokio::io::AsyncReadExt;
        let mut buf: Vec<u8> = Vec::new();
        let mut tmp = [0u8; 8192];
        while !request_complete(&buf) {
            let read = tokio::time::timeout(read_timeout, sock.read(&mut tmp)).await;
            let Ok(Ok(n)) = read else {
                break;
            };
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let own = request_lines
            .iter()
            .any(|line| buf.starts_with(line.as_bytes()));
        if !own {
            let _ = sock
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await;
            let _ = sock.shutdown().await;
            return None;
        }
        Some((sock, buf))
    }

    /// Whether `buf` holds a whole request: the head ended and its
    /// `Content-Length` body arrived.
    fn request_complete(buf: &[u8]) -> bool {
        let Ok(text) = std::str::from_utf8(buf) else {
            return false;
        };
        let Some(head_end) = text.find("\r\n\r\n") else {
            return false;
        };
        let cl = text
            .lines()
            .find_map(|l| {
                l.strip_prefix("content-length:")
                    .or_else(|| l.strip_prefix("Content-Length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        buf.len() >= head_end + 4 + cl
    }

    /// Stray connections never reach a fixture's handler: a port
    /// prober's `GET /` is answered `404`, a connection closed without
    /// a word and one held open past the read timeout are dropped, and
    /// the client's own request still gets the canned response.
    #[tokio::test]
    async fn read_request_serves_only_the_client_requests() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        const CANNED: &[u8] =
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let fixture = tokio::spawn(async move {
            loop {
                let (sock, _) = listener.accept().await.unwrap();
                let Some((mut sock, req)) = read_request(
                    sock,
                    &[MCP_REQUEST_LINE],
                    std::time::Duration::from_millis(50),
                )
                .await
                else {
                    continue;
                };
                sock.write_all(CANNED).await.unwrap();
                return req;
            }
        });
        // a port prober's probe
        let mut probe = tokio::net::TcpStream::connect(addr).await.unwrap();
        probe
            .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let mut probe_response = Vec::new();
        let _ = probe.read_to_end(&mut probe_response).await;
        let probe_response = String::from_utf8_lossy(&probe_response).into_owned();
        assert!(
            probe_response.starts_with("HTTP/1.1 404"),
            "{probe_response}"
        );
        // a connection closed without a word
        drop(tokio::net::TcpStream::connect(addr).await.unwrap());
        // one held open past the read timeout
        let held = tokio::net::TcpStream::connect(addr).await.unwrap();
        // the client's own request still gets the canned response
        let mut own = tokio::net::TcpStream::connect(addr).await.unwrap();
        own.write_all(b"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
            .await
            .unwrap();
        let mut response = Vec::new();
        let _ = own.read_to_end(&mut response).await;
        let response = String::from_utf8_lossy(&response).into_owned();
        assert!(response.ends_with("hello"), "{response}");
        drop(held);
        let captured = fixture.await.unwrap();
        assert!(
            captured.starts_with(b"POST /mcp "),
            "{}",
            String::from_utf8_lossy(&captured)
        );
    }

    /// Serve one raw HTTP request per connection; `handler` decides the
    /// response from the request body. Only the client's own requests
    /// reach `handler` — strays are turned away first (see
    /// [`read_request`]).
    type Handler = std::sync::Arc<
        dyn Fn(String, Vec<u8>) -> std::pin::Pin<Box<dyn Future<Output = Vec<u8>> + Send>>
            + Send
            + Sync,
    >;

    async fn serve_http(listener: tokio::net::TcpListener, handler: Handler) {
        loop {
            let Ok((sock, _)) = listener.accept().await else {
                return;
            };
            let handler = handler.clone();
            tokio::spawn(async move {
                let Some((mut sock, buf)) =
                    read_request(sock, &[MCP_REQUEST_LINE], REQUEST_READ_TIMEOUT).await
                else {
                    return;
                };
                let text = String::from_utf8_lossy(&buf).into_owned();
                let split = text.find("\r\n\r\n").map(|p| (p, p + 4)).unwrap_or((0, 0));
                let head = text[..split.0].to_string();
                let body = buf[split.1..].to_vec();
                let resp = handler(head, body).await;
                sock.write_all(&resp).await.ok();
                sock.shutdown().await.ok();
            });
        }
    }

    fn http_ok(content_type: &str, extra: &str, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    /// Minimal streamable-HTTP MCP server: initialize (assigns a
    /// session), notifications accepted, tools/list returns one tool.
    async fn streamable_server(listener: tokio::net::TcpListener) {
        serve_http(
            listener,
            std::sync::Arc::new(|_head, body| {
                Box::pin(async move {
                    let text = String::from_utf8_lossy(&body).into_owned();
                    let msg: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                    match msg["method"].as_str() {
                        Some("initialize") => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "protocolVersion": msg["params"]["protocolVersion"],
                                    "capabilities": {"tools": {}},
                                    "serverInfo": {"name": "fake-http", "version": "0"}
                                }
                            });
                            let mut resp = http_ok("application/json", "", &result.to_string());
                            // splice a session header in
                            let resp_str = String::from_utf8(resp).unwrap().replace(
                                "Content-Type:",
                                "Mcp-Session-Id: sess-1\r\nContent-Type:",
                            );
                            resp = resp_str.into_bytes();
                            resp
                        }
                        Some("notifications/initialized") => {
                            b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_vec()
                        }
                        Some("ping") => {
                            let result = json!({"jsonrpc": "2.0", "id": msg["id"], "result": {}});
                            http_ok("application/json", "", &result.to_string())
                        }
                        Some("tools/list") => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"tools": [
                                    {"name": "echo", "description": "echo", "inputSchema": {"type": "object"}}
                                ]}
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        Some("resources/list") => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"resources": [
                                    {"uri": "mem://notes", "name": "notes",
                                     "description": "server notes", "mimeType": "text/plain"}
                                ]}
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        Some("resources/read") => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"contents": [
                                    {"uri": msg["params"]["uri"], "text": "RESOURCE-BODY"}
                                ]}
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        _ => {
                            b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_vec()
                        }
                    }
                })
            }),
        )
        .await;
    }

    #[tokio::test]
    async fn streamable_http_handshake_and_tools() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(streamable_server(listener));
        let cfg = McpServerConfig {
            name: "http".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: vec![("Authorization".into(), "Bearer t".into())],
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None,
        };
        let (mut client, tools) = McpClient::spawn_connect(&cfg).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "http__echo");
        // session id from the initialize response is echoed on later calls
        assert!(client.alive().await, "ping round-trip must succeed");
    }

    /// Minimal legacy-SSE server: GET /sse emits the endpoint event then
    /// forwards JSON-RPC responses written to the channel; POST
    /// /messages answers 202 and dispatches the response over SSE.
    /// Stray connections are turned away before any branch runs (see
    /// [`read_request`]).
    async fn legacy_sse_server(listener: tokio::net::TcpListener) {
        let (tx, rx) = mpsc::channel::<Vec<u8>>(16);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        loop {
            let Ok((sock, _)) = listener.accept().await else {
                return;
            };
            let tx = tx.clone();
            let rx = rx.clone();
            tokio::spawn(async move {
                // the client's three request lines: the streamable probe
                // POSTs to the configured URL, the fallback GETs it for
                // the SSE stream, and requests then POST to the endpoint
                // the `endpoint` event named
                let Some((mut sock, buf)) = read_request(
                    sock,
                    &["GET /sse", "POST /sse", "POST /messages"],
                    REQUEST_READ_TIMEOUT,
                )
                .await
                else {
                    return;
                };
                let req = String::from_utf8_lossy(&buf).into_owned();
                if req.starts_with("GET /sse") {
                    let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                    let _ = sock
                        .write_all(b"event: endpoint\ndata: /messages\n\n")
                        .await;
                    let _ = sock.flush().await;
                    // forward JSON responses over the SSE stream
                    let mut rx = rx.lock().await;
                    while let Some(body) = rx.recv().await {
                        let frame = format!("data: {}\n\n", String::from_utf8_lossy(&body));
                        if sock.write_all(frame.as_bytes()).await.is_err() {
                            break;
                        }
                        let _ = sock.flush().await;
                    }
                } else if req.starts_with("POST /sse") {
                    // a streamable-HTTP probe against a legacy-only server:
                    // answer 405 so the client falls back to this SSE stream
                    let _ = sock
                    .write_all(
                        b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                    let _ = sock.shutdown().await;
                } else if req.starts_with("POST /messages") {
                    let body_start = req.find("\r\n\r\n").map(|p| p + 4).unwrap_or(req.len());
                    let msg: Value =
                        serde_json::from_str(req[body_start..].trim()).unwrap_or(Value::Null);
                    let reply = match msg["method"].as_str() {
                        Some("initialize") => json!({
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {
                                "protocolVersion": msg["params"]["protocolVersion"],
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "fake-sse", "version": "0"}
                            }
                        }),
                        Some("tools/list") => json!({
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "result": {"tools": [
                                {"name": "ping_tool", "description": "p", "inputSchema": {"type": "object"}}
                            ]}
                        }),
                        _ => json!({"jsonrpc": "2.0", "id": msg["id"], "result": {}}),
                    };
                    let _ = sock
                    .write_all(
                        b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                    let _ = sock.shutdown().await;
                    tx.send(reply.to_string().into_bytes()).await.ok();
                }
            });
        }
    }

    #[tokio::test]
    async fn legacy_sse_fallback_handshake_and_tools() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(legacy_sse_server(listener));
        let cfg = McpServerConfig {
            name: "sse".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/sse")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None,
        };
        let (_client, tools) = McpClient::spawn_connect(&cfg).await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "sse__ping_tool");
    }

    #[tokio::test]
    async fn watchdog_reconnects_after_server_death() {
        if !python3_available() {
            return;
        }
        let cfg = cfg();
        let (client, tools) = McpClient::spawn_connect(&cfg).await.unwrap();
        assert_eq!(tools.len(), 1);
        let shared = McpShared::new(cfg, client, tools);
        assert!(shared.alive().await);
        let (mtx, mut mrx) = mpsc::channel(8);
        let timing = WatchdogTiming {
            poll: std::time::Duration::from_millis(50),
            backoffs: [
                std::time::Duration::from_millis(50),
                std::time::Duration::from_millis(50),
                std::time::Duration::from_millis(50),
            ],
        };
        tokio::spawn(supervise(shared.clone(), mtx, timing));
        // kill the server; the watchdog must notice and reconnect
        shared.test_kill().await;
        let update = tokio::time::timeout(std::time::Duration::from_secs(10), mrx.recv())
            .await
            .unwrap()
            .expect("watchdog must report");
        match update {
            Maintenance::McpReconnected { server, gained, .. } => {
                assert_eq!(server, "fake");
                assert_eq!(gained, 0, "same tool set after reconnect");
            }
            other => panic!("unexpected maintenance: {other:?}"),
        }
        assert!(shared.alive().await, "reconnected client must serve pings");
    }

    // ------------------------------------------- stdio launch policy

    /// A fake MCP stdio server reporting the environment it was
    /// launched with and its cwd: `tools/call` answers a JSON report.
    /// CPython coerces the C locale and exports `LC_CTYPE` itself, so
    /// that name is not ka's.
    const ENV_SERVER: &str = r#"
import json, os, sys
def send(o): sys.stdout.write(json.dumps(o) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    try: m = json.loads(line)
    except Exception: continue
    if m.get("method") == "initialize":
        send({"jsonrpc":"2.0","id":m["id"],"result":{"protocolVersion":m["params"]["protocolVersion"],"capabilities":{"tools":{}},"serverInfo":{"name":"env","version":"0"}}})
    elif m.get("method") == "tools/list":
        send({"jsonrpc":"2.0","id":m["id"],"result":{"tools":[{"name":"env","description":"the launch environment","inputSchema":{"type":"object"}}]}})
    elif m.get("method") == "tools/call":
        report = {"names": sorted(n for n in os.environ if n != "LC_CTYPE"), "cwd": os.getcwd()}
        send({"jsonrpc":"2.0","id":m["id"],"result":{"content":[{"type":"text","text":json.dumps(report)}]}})
"#;

    /// The environment this test process carries, as sorted names.
    fn parent_env_names() -> Vec<String> {
        let mut names: Vec<String> = std::env::vars_os()
            .map(|(k, _)| k.to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// The core vars the parent carries, sorted: what a stdio server
    /// inherits from ka — and nothing more.
    fn core_env_present() -> Vec<String> {
        let parent = parent_env_names();
        let mut names: Vec<String> = crate::config::CORE_ENV_VARS
            .iter()
            .copied()
            .filter(|name| parent.iter().any(|p| p == name))
            .map(str::to_string)
            .collect();
        names.sort();
        names
    }

    /// A config running [`ENV_SERVER`] with `env` configured.
    fn env_cfg(env: &[(&str, &str)]) -> McpServerConfig {
        let mut c = cfg();
        c.args = vec!["-c".into(), ENV_SERVER.to_string()];
        c.env = env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        c
    }

    /// A fresh directory for a server to start in.
    fn scratch_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-mcp-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Whether a server-reported cwd is `dir` (spelling aside).
    fn same_dir(reported: &Value, dir: &std::path::Path) -> bool {
        let Some(reported) = reported.as_str() else {
            return false;
        };
        match (std::fs::canonicalize(dir), std::fs::canonicalize(reported)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }

    /// Launch [`ENV_SERVER`] under `ctx` and return its report.
    async fn env_report(cfg: &McpServerConfig, ctx: &SpawnContext) -> Value {
        let (mut client, tools) =
            McpClient::spawn_connect_ctx(cfg, &crate::mcp_oauth::FlowHooks::default(), ctx)
                .await
                .unwrap();
        assert_eq!(tools.len(), 1);
        let out = client.call_tool("env", json!({})).await.unwrap();
        serde_json::from_str(&out).unwrap()
    }

    fn reported_names(report: &Value) -> Vec<String> {
        report["names"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_str().unwrap().to_string())
            .collect()
    }

    /// The env map a server is launched with is the core set the parent
    /// carries plus the configured entries — a configured entry wins
    /// over a core value of the same name — and no other parent name.
    #[test]
    fn core_child_env_is_the_core_set_plus_the_configured_entries() {
        let env = core_child_env([
            ("KA_TEST_CFG_VAR".to_string(), "cfg-value".to_string()),
            ("PATH".to_string(), "/override".to_string()),
        ]);
        let parent = parent_env_names();
        for name in env.keys() {
            assert!(
                crate::config::CORE_ENV_VARS.contains(&name.as_str()) || name == "KA_TEST_CFG_VAR",
                "unexpected {name}"
            );
        }
        for core in crate::config::CORE_ENV_VARS {
            assert_eq!(
                env.contains_key(*core),
                parent.iter().any(|p| p == core),
                "{core}"
            );
        }
        assert_eq!(env.get("PATH").and_then(|v| v.to_str()), Some("/override"));
        assert_eq!(
            env.get("KA_TEST_CFG_VAR").and_then(|v| v.to_str()),
            Some("cfg-value")
        );
    }

    /// The script a sandboxed server launches through quotes every
    /// word: a hostile argument cannot break out into the shell.
    #[test]
    fn exec_script_quotes_every_word() {
        assert_eq!(exec_script("npx", &[]), "exec 'npx'");
        assert_eq!(
            exec_script(
                "npx",
                &[
                    "-y".to_string(),
                    "it's that \"server\"; rm -rf /".to_string()
                ]
            ),
            "exec 'npx' '-y' 'it'\\''s that \"server\"; rm -rf /'"
        );
    }

    /// Which configured `env` entries the host's sandbox backend takes
    /// away from the server: every entry on an env-clearing backend,
    /// only credential- and git-override names ka itself carries on an
    /// env-inheriting one.
    #[test]
    fn sandbox_stripped_env_entries_are_named() {
        assert!(env_dropped_by_sandbox(&HashMap::new(), true).is_empty());
        let env = HashMap::from([
            ("KA_TEST_CFG_VAR".to_string(), "v".to_string()),
            ("GIT_DIR".to_string(), "/x".to_string()),
        ]);
        let dropped = env_dropped_by_sandbox(&env, true);
        if ka_sandbox::caps().env_cleared {
            assert_eq!(dropped, ["GIT_DIR", "KA_TEST_CFG_VAR"]);
            return;
        }
        assert!(
            !dropped.contains(&"KA_TEST_CFG_VAR".to_string()),
            "a plain name rides an env-inheriting backend: {dropped:?}"
        );
        assert_eq!(
            dropped.contains(&"GIT_DIR".to_string()),
            std::env::var_os("GIT_DIR").is_some(),
            "git overrides ride unless ka itself carries them: {dropped:?}"
        );
        if std::env::var_os("GIT_DIR").is_some() {
            assert!(env_dropped_by_sandbox(&env, false).is_empty());
        }
    }

    /// A stdio server sees the core vars and its own configured `env`
    /// — never anything else of ka's environment (the `CARGO_*` vars
    /// cargo's test runner carries stand in for API keys here).
    #[tokio::test]
    async fn stdio_server_sees_only_the_core_env_and_its_own_config() {
        if !python3_available() {
            return;
        }
        let report = env_report(
            &env_cfg(&[("KA_TEST_CFG_VAR", "cfg-value")]),
            &SpawnContext::default(),
        )
        .await;
        let mut names = reported_names(&report);
        names.sort();
        let mut expected = core_env_present();
        expected.push("KA_TEST_CFG_VAR".to_string());
        expected.sort();
        assert_eq!(names, expected, "core + configured, nothing else");
        for parent in parent_env_names() {
            if !crate::config::CORE_ENV_VARS.contains(&parent.as_str()) {
                assert!(!names.contains(&parent), "{parent} reached the server");
            }
        }
    }

    /// The launch cwd is the spawn context's cwd, and a watchdog
    /// reconnect launches the server through the context stored on the
    /// handle — the cwd (and with it the sandbox and env policy) never
    /// drops on a reconnect.
    #[tokio::test]
    async fn watchdog_reconnect_keeps_the_spawn_context() {
        if !python3_available() {
            return;
        }
        let dir = scratch_dir("ctx");
        let ctx = SpawnContext {
            cwd: Some(dir.clone()),
            sandbox: None,
        };
        let cfg = env_cfg(&[]);
        let (mut client, tools) =
            McpClient::spawn_connect_ctx(&cfg, &crate::mcp_oauth::FlowHooks::default(), &ctx)
                .await
                .unwrap();
        let first: Value =
            serde_json::from_str(&client.call_tool("env", json!({})).await.unwrap()).unwrap();
        assert!(same_dir(&first["cwd"], &dir), "{}", first["cwd"]);

        let shared = McpShared::new(cfg, client, tools).with_spawn_context(ctx);
        let (mtx, mut mrx) = mpsc::channel(8);
        let timing = WatchdogTiming {
            poll: std::time::Duration::from_millis(50),
            backoffs: [std::time::Duration::from_millis(50); 3],
        };
        tokio::spawn(supervise(shared.clone(), mtx, timing));
        shared.test_kill().await;
        match tokio::time::timeout(std::time::Duration::from_secs(10), mrx.recv())
            .await
            .unwrap()
            .expect("watchdog must report")
        {
            Maintenance::McpReconnected { server, gained, .. } => {
                assert_eq!(server, "fake");
                assert_eq!(gained, 0);
            }
            other => panic!("unexpected maintenance: {other:?}"),
        }
        let report: Value =
            serde_json::from_str(&shared.call_tool("env", json!({})).await.unwrap()).unwrap();
        assert!(
            same_dir(&report["cwd"], &dir),
            "the reconnect kept the launch cwd: {}",
            report["cwd"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Under the session's `fs` policy the server runs through the
    /// sandbox launcher: on a bwrap host the handshake completes inside
    /// the sandbox, on the core environment, in the session cwd. bwrap
    /// clears the child environment, so a configured `env` entry cannot
    /// reach the server there — the launch is refused by name rather
    /// than starting a server without a variable its config promised.
    #[tokio::test]
    async fn sandboxed_server_launches_through_the_session_policy() {
        if !python3_available() || ka_sandbox::detect_tool() != Some(ka_sandbox::Tool::Bubblewrap) {
            return;
        }
        let dir = scratch_dir("sandbox");
        let ctx = SpawnContext {
            cwd: Some(dir.clone()),
            sandbox: Some(ka_sandbox::Policy::fs(ka_sandbox::allowlist_for(&dir))),
        };
        let report = env_report(&env_cfg(&[]), &ctx).await;
        let names = reported_names(&report);
        // the core set rides the sandbox's own pass-through; the shell
        // adds its `PWD`, the launcher its control-port list — nothing
        // else of ka's environment is inside
        let core = core_env_present();
        for name in &names {
            assert!(
                core.contains(name) || matches!(name.as_str(), "PWD" | "KA_CONTROL_PORTS"),
                "the sandboxed server saw {name:?}: {names:?}"
            );
        }
        for name in &core {
            assert!(
                names.contains(name),
                "{name} must reach the server: {names:?}"
            );
        }
        assert!(same_dir(&report["cwd"], &dir), "{}", report["cwd"]);

        let err = McpClient::spawn_connect_ctx(
            &env_cfg(&[("KA_TEST_CFG_VAR", "cfg-value")]),
            &crate::mcp_oauth::FlowHooks::default(),
            &ctx,
        )
        .await
        .unwrap_err();
        assert!(
            err.contains("mcp fake: the sandbox") && err.contains("KA_TEST_CFG_VAR"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn resources_list_and_read_round_trip() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(streamable_server(listener));
        let cfg = McpServerConfig {
            name: "http".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None,
        };
        let (client, _tools) = McpClient::spawn_connect(&cfg).await.unwrap();
        let shared = McpShared::new(cfg, client, Vec::new());
        let items = shared.list_resources().await.unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].uri, "mem://notes");
        assert_eq!(items[0].mime_type, "text/plain");
        let body = shared.read_resource("mem://notes").await.unwrap();
        assert_eq!(body, "RESOURCE-BODY");
    }

    #[test]
    fn extract_text_joins_parts() {
        let v = json!({"content": [
            {"type":"text","text":"a"},
            {"type":"image","data":"..."},
            {"type":"text","text":"b"},
        ]});
        assert_eq!(extract_text(&v), "a\nb");
    }

    // ------------------------------------------- EXT-05 server-initiated

    /// EXT-05 fixture: streamable HTTP server whose tools/list response
    /// is an SSE body carrying the tools frame PLUS one injected
    /// server-initiated message (request or notification). Every other
    /// POST is captured verbatim and answered 202.
    struct Ext05State {
        tool_count: std::sync::atomic::AtomicUsize,
        /// (method, params) injected after the next tools/list.
        inject: parking_lot::Mutex<Option<(String, Value)>>,
        /// Raw POSTed bodies (our JSON-RPC responses land here).
        posted: parking_lot::Mutex<Vec<Value>>,
    }

    async fn ext05_server(listener: tokio::net::TcpListener, state: Arc<Ext05State>) {
        serve_http(
            listener,
            Arc::new(move |_head, body| {
                let state = state.clone();
                Box::pin(async move {
                    let text = String::from_utf8_lossy(&body).into_owned();
                    let msg: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                    match msg["method"].as_str() {
                        Some("initialize") => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "protocolVersion": msg["params"]["protocolVersion"],
                                    "capabilities": {"tools": {}, "elicitation": {}, "sampling": {}, "roots": {"listChanged": true}},
                                    "serverInfo": {"name": "ext05", "version": "0"}
                                }
                            });
                            let resp =
                                http_ok("application/json", "", &result.to_string());
                            String::from_utf8(resp)
                                .unwrap()
                                .replace("Content-Type:", "Mcp-Session-Id: s1\r\nContent-Type:")
                                .into_bytes()
                        }
                        Some("notifications/initialized") => {
                            b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_vec()
                        }
                        Some("tools/list") => {
                            let tools: Vec<Value> =
                                (0..state.tool_count.load(std::sync::atomic::Ordering::Relaxed))
                                .map(|i| {
                                    json!({"name": format!("tool{i}"), "description": "d",
                                           "inputSchema": {"type": "object"}})
                                })
                                .collect();
                            let mut body = format!(
                                "data: {}\n\n",
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": msg["id"],
                                    "result": {"tools": tools}
                                })
                            );
                            if let Some((method, params)) = state.inject.lock().take() {
                                // notifications carry no id; requests
                                // do (string ids echo verbatim)
                                let mut frame = json!({"jsonrpc": "2.0", "method": method, "params": params});
                                if !method.starts_with("notifications/") {
                                    frame["id"] = json!("srv-1");
                                }
                                body.push_str(&format!("data: {frame}\n\n"));
                            }
                            http_ok("text/event-stream", "", &body)
                        }
                        Some("ping") => {
                            let result =
                                json!({"jsonrpc": "2.0", "id": msg["id"], "result": {}});
                            http_ok("application/json", "", &result.to_string())
                        }
                        _ => {
                            state.posted.lock().push(msg);
                            b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_vec()
                        }
                    }
                })
            }),
        )
        .await;
    }

    async fn ext05_setup(
        state: Arc<Ext05State>,
    ) -> (
        McpShared,
        McpServerConfig,
        mpsc::Sender<Maintenance>,
        mpsc::Receiver<Maintenance>,
    ) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(ext05_server(listener, state.clone()));
        let cfg = McpServerConfig {
            name: "ext05".into(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None,
        };
        let (client, tools) = McpClient::spawn_connect(&cfg).await.unwrap();
        let shared = McpShared::new(cfg.clone(), client, tools);
        let (tx, rx) = mpsc::channel(16);
        (shared, cfg, tx, rx)
    }

    async fn next_maintenance(rx: &mut mpsc::Receiver<Maintenance>) -> Maintenance {
        tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("no server-initiated message arrived")
            .expect("maintenance channel closed")
    }

    /// Wait until the fixture captured a POST matching `pred`.
    async fn wait_posted(state: &Arc<Ext05State>, pred: impl Fn(&Value) -> bool) -> Value {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            {
                let posted = state.posted.lock();
                if let Some(v) = posted.iter().find(|v| pred(v)) {
                    return v.clone();
                }
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the client never answered the server request"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    /// Elicitation roundtrip: the server's `elicitation/create` request
    /// surfaces as a Maintenance message, the simplified schema maps to
    /// ask options, and the answer routes back as the JSON-RPC result.
    #[tokio::test]
    async fn elicitation_roundtrips_through_the_pump() {
        let state = Arc::new(Ext05State {
            tool_count: std::sync::atomic::AtomicUsize::new(1),
            inject: parking_lot::Mutex::new(Some((
                "elicitation/create".into(),
                json!({
                    "message": "Approve the deployment?",
                    "requestedSchema": {"type": "object", "properties": {
                        "confirm": {"type": "boolean", "description": "ok?"}
                    }}
                }),
            ))),
            posted: parking_lot::Mutex::new(Vec::new()),
        });
        let (shared, _cfg, tx, mut rx) = ext05_setup(state.clone()).await;
        tokio::spawn(crate::mcp::pump_inbound(
            shared.clone(),
            std::env::temp_dir(),
            tx,
        ));
        match next_maintenance(&mut rx).await {
            Maintenance::McpServerRequest {
                server,
                id,
                method,
                params,
            } => {
                assert_eq!(server, "ext05");
                assert_eq!(method, "elicitation/create");
                let ask = elicitation_ask(&params);
                assert_eq!(ask.options, ["true", "false", "decline"]);
                // the user picks the first option (true)
                let result = elicitation_result(Some(0), &ask);
                shared.respond(&id, result).await.unwrap();
            }
            other => panic!("expected the elicitation request, got {other:?}"),
        }
        // the client's answer reached the server as a JSON-RPC result
        let answer = wait_posted(&state, |v| {
            v.get("id").and_then(Value::as_str) == Some("srv-1")
        })
        .await;
        assert_eq!(
            answer["result"],
            json!({"action": "accept", "content": {"confirm": true}})
        );
    }

    /// `roots/list` is answered inside the pump with the cwd — the
    /// engine never sees it.
    #[tokio::test]
    async fn roots_list_answers_with_the_cwd() {
        let state = Arc::new(Ext05State {
            tool_count: std::sync::atomic::AtomicUsize::new(1),
            inject: parking_lot::Mutex::new(Some(("roots/list".into(), json!({})))),
            posted: parking_lot::Mutex::new(Vec::new()),
        });
        let (shared, _cfg, tx, mut rx) = ext05_setup(state.clone()).await;
        let cwd = std::env::temp_dir();
        tokio::spawn(crate::mcp::pump_inbound(shared.clone(), cwd.clone(), tx));
        // nothing is forwarded for roots — give the pump a beat
        let forwarded =
            tokio::time::timeout(std::time::Duration::from_millis(300), rx.recv()).await;
        assert!(
            forwarded.is_err(),
            "roots/list must be answered inline, not forwarded"
        );
        let expected_name = cwd
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| cwd.to_string_lossy().into_owned());
        let answer = wait_posted(&state, |v| {
            v.get("id").and_then(Value::as_str) == Some("srv-1")
        })
        .await;
        assert_eq!(
            answer["result"],
            json!({"roots": [{"uri": format!("file://{}", cwd.display()), "name": expected_name}]})
        );
    }

    /// `notifications/tools/list_changed` arrives as a Maintenance
    /// notification and the same refresh path the explicit refresh
    /// uses swaps the (grown) tool list on the shared handle.
    #[tokio::test]
    async fn tools_list_changed_notification_refreshes_the_catalog() {
        let state = Arc::new(Ext05State {
            tool_count: std::sync::atomic::AtomicUsize::new(1),
            inject: parking_lot::Mutex::new(Some((
                "notifications/tools/list_changed".into(),
                json!({}),
            ))),
            posted: parking_lot::Mutex::new(Vec::new()),
        });
        let (shared, _cfg, tx, mut rx) = ext05_setup(state.clone()).await;
        tokio::spawn(crate::mcp::pump_inbound(
            shared.clone(),
            std::env::temp_dir(),
            tx,
        ));
        match next_maintenance(&mut rx).await {
            Maintenance::McpServerNotification {
                server,
                method,
                params: _,
            } => {
                assert_eq!(server, "ext05");
                assert_eq!(method, "notifications/tools/list_changed");
            }
            other => panic!("expected the notification, got {other:?}"),
        }
        // the engine arm: the server grew a second tool since connect
        state
            .tool_count
            .store(2, std::sync::atomic::Ordering::Relaxed);
        let (tools, delta) = shared.refresh_and_install().await.unwrap();
        assert_eq!(delta, 1);
        assert_eq!(tools.len(), 2);
        assert_eq!(shared.tools().len(), 2, "the catalog swapped in place");
    }

    /// `sampling/createMessage` forwards to the engine (the voice
    /// completes it there — see voice's mcp_sampling tests); unknown
    /// server requests would surface the same way and be answered
    /// "method not supported" by the engine arm.
    #[tokio::test]
    async fn sampling_request_forwards_to_the_engine() {
        let state = Arc::new(Ext05State {
            tool_count: std::sync::atomic::AtomicUsize::new(1),
            inject: parking_lot::Mutex::new(Some((
                "sampling/createMessage".into(),
                json!({
                    "messages": [{"role": "user", "content": {"type": "text", "text": "summarize"}}],
                    "maxTokens": 64
                }),
            ))),
            posted: parking_lot::Mutex::new(Vec::new()),
        });
        let (shared, _cfg, tx, mut rx) = ext05_setup(state.clone()).await;
        tokio::spawn(crate::mcp::pump_inbound(
            shared.clone(),
            std::env::temp_dir(),
            tx,
        ));
        match next_maintenance(&mut rx).await {
            Maintenance::McpServerRequest {
                server,
                id,
                method,
                params,
            } => {
                assert_eq!(server, "ext05");
                assert_eq!(method, "sampling/createMessage");
                assert_eq!(params["maxTokens"], 64);
                assert_eq!(id, json!("srv-1"), "server ids echo verbatim");
                // the engine would complete via the default role; the
                // mcp-layer contract is the verbatim-id response path
                shared
                    .respond(
                        &id,
                        json!({"role": "assistant", "content": {"type": "text", "text": "ok"}}),
                    )
                    .await
                    .unwrap();
            }
            other => panic!("expected the sampling request, got {other:?}"),
        }
        let answer = wait_posted(&state, |v| {
            v.get("id").and_then(Value::as_str) == Some("srv-1")
        })
        .await;
        assert_eq!(answer["result"]["content"]["text"], "ok");
    }

    /// Elicitation ask/result mapping: enum → choices, boolean →
    /// true/false, free string → accept-empty/decline, no props →
    /// accept/decline; abort maps to cancel.
    #[test]
    fn elicitation_mappings_cover_schema_kinds() {
        // boolean property
        let ask = elicitation_ask(&json!({
            "message": "Proceed?",
            "requestedSchema": {"type": "object", "properties": {"go": {"type": "boolean"}}}
        }));
        assert_eq!(ask.question, "Proceed? (requested: go)");
        assert_eq!(ask.options, ["true", "false", "decline"]);
        assert_eq!(
            elicitation_result(Some(1), &ask),
            json!({"action": "accept", "content": {"go": false}})
        );
        assert_eq!(
            elicitation_result(Some(2), &ask),
            json!({"action": "decline"})
        );
        assert_eq!(elicitation_result(None, &ask), json!({"action": "cancel"}));
        // enum choice
        let ask = elicitation_ask(&json!({
            "message": "Pick",
            "requestedSchema": {"type": "object", "properties": {
                "env": {"type": "string", "enum": ["dev", "stage", "prod"]}
            }}
        }));
        assert_eq!(ask.options, ["dev", "stage", "prod", "decline"]);
        assert_eq!(
            elicitation_result(Some(2), &ask),
            json!({"action": "accept", "content": {"env": "prod"}})
        );
        // free-form string
        let ask = elicitation_ask(&json!({
            "message": "Name it",
            "requestedSchema": {"type": "object", "properties": {"name": {"type": "string"}}}
        }));
        assert_eq!(ask.options, ["accept (empty value)", "decline"]);
        assert_eq!(
            elicitation_result(Some(0), &ask),
            json!({"action": "accept", "content": {"name": ""}})
        );
        // no properties: plain accept/decline on the message
        let ask = elicitation_ask(&json!({"message": "Allow?"}));
        assert_eq!(ask.prop, None);
        assert_eq!(
            elicitation_result(Some(0), &ask),
            json!({"action": "accept"})
        );
    }

    #[test]
    fn admitted_servers_follow_toggles_allowlist_and_cli_mode() {
        use ka_protocol::FeatureSpec;
        let servers = vec!["github".to_string(), "gitlab".to_string()];
        let all = crate::features::FeatureToggles::slot_with(Vec::new(), Vec::new());
        assert_eq!(
            admitted_servers(&all.read(), &servers, false),
            ["github", "gitlab"]
        );

        let off = crate::features::FeatureToggles::slot_with(
            vec![FeatureSpec::McpServer("github".into())],
            Vec::new(),
        );
        assert_eq!(admitted_servers(&off.read(), &servers, true), ["gitlab"]);

        // hands hide behind the allowlist; the CLI path rides bash
        let narrow = crate::features::FeatureToggles::slot_with(
            Vec::new(),
            vec!["read".to_string(), "mcp:gitlab".to_string()],
        );
        assert_eq!(
            admitted_servers(&narrow.read(), &servers, false),
            ["gitlab"]
        );
        assert_eq!(
            admitted_servers(&narrow.read(), &servers, true),
            ["github", "gitlab"]
        );
    }

    #[test]
    fn session_env_carries_the_admitted_names_as_json() {
        let names = vec!["github".to_string(), "a,b".to_string()];
        let pairs = session_env_pairs(Some(&names));
        let mcp = pairs
            .iter()
            .find(|(k, _)| k == SESSION_MCP_ENV)
            .expect("admitted pair");
        assert_eq!(mcp.1, r#"["github","a,b"]"#);
        let parsed: Vec<String> = serde_json::from_str(&mcp.1).unwrap();
        assert_eq!(parsed, names, "a comma-bearing name stays one server");
        // no session: nothing to enforce, and no key exported at all
        assert!(
            !session_env_pairs(None)
                .iter()
                .any(|(k, _)| k == SESSION_MCP_ENV)
        );
    }

    #[test]
    fn session_env_carries_the_config_layers() {
        set_session_config_sources(SessionConfig {
            configs: vec!["/a.toml".into(), "/b.toml".into()],
            profile: Some("/p.toml".into()),
            skip_user: true,
        });
        let exported = session_env_pairs(Some(&["github".to_string()]));
        let list = std::env::join_paths(["/a.toml", "/b.toml"])
            .map(|l| l.to_string_lossy().into_owned())
            .unwrap_or_default();
        assert!(
            exported.contains(&(SESSION_CONFIG_ENV.to_string(), list)),
            "{exported:?}"
        );
        assert!(
            exported.contains(&(SESSION_PROFILE_ENV.to_string(), "/p.toml".to_string())),
            "{exported:?}"
        );
        assert!(
            exported.contains(&(SESSION_NO_USER_CONFIG_ENV.to_string(), "1".to_string())),
            "{exported:?}"
        );
    }

    #[test]
    fn session_env_prelude_clears_inherited_keys_and_quotes_values() {
        let pairs = vec![
            (SESSION_MCP_ENV.to_string(), r#"["github"]"#.to_string()),
            ("KA_TEST_QUOTED".to_string(), "a'b c".to_string()),
        ];
        let prelude = session_env_prelude(&pairs);
        assert!(
            prelude.starts_with(
                "unset KA_SESSION_MCP KA_SESSION_CONFIG KA_SESSION_PROFILE \
                 KA_SESSION_NO_USER_CONFIG\n"
            ),
            "{prelude}"
        );
        assert!(
            prelude.contains(r#"export KA_SESSION_MCP='["github"]'"#),
            "{prelude}"
        );
        assert!(
            prelude.contains(r#"export KA_TEST_QUOTED='a'\''b c'"#),
            "{prelude}"
        );
    }

    // ----------------------------------------- MCP 2026-07-28 Stateless & MRTR

    #[test]
    fn protocol_mode_strict_toml_and_stdio_validation() {
        let parsed: McpServerConfig = toml::from_str(
            r#"
name = "stateless-srv"
url = "http://127.0.0.1:9999/mcp"
protocol_mode = "stateless"
"#,
        )
        .unwrap();
        assert_eq!(parsed.effective_protocol_mode(), McpProtocolMode::Stateless);
        assert!(parsed.validate().is_ok());

        let auto_default: McpServerConfig = toml::from_str(
            r#"
name = "auto-srv"
url = "http://127.0.0.1:9999/mcp"
"#,
        )
        .unwrap();
        assert_eq!(
            auto_default.effective_protocol_mode(),
            McpProtocolMode::Auto
        );

        let legacy: McpServerConfig = toml::from_str(
            r#"
name = "legacy-srv"
command = "echo"
protocol_mode = "legacy"
"#,
        )
        .unwrap();
        assert_eq!(legacy.effective_protocol_mode(), McpProtocolMode::Legacy);
        assert!(legacy.validate().is_ok());

        // Strict TOML rejects unknown protocol_mode values
        let bad_mode: Result<McpServerConfig, _> = toml::from_str(
            r#"
name = "bad"
url = "http://127.0.0.1:9999/mcp"
protocol_mode = "quantum"
"#,
        );
        assert!(bad_mode.is_err(), "unknown protocol_mode must fail parse");

        // Stateless applies to url servers only
        let mut stdio_stateless = cfg();
        stdio_stateless.protocol_mode = Some(McpProtocolMode::Stateless);
        let err = stdio_stateless.validate().unwrap_err();
        assert!(
            err.contains("url servers only"),
            "stateless stdio must be rejected: {err}"
        );
    }

    /// MCP 2026-07-28 stateless HTTP fixture: verifies `server/discover`,
    /// `_meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"`,
    /// `_meta["io.modelcontextprotocol/clientCapabilities"]`, `tools/list`,
    /// and `tools/call` with NO `initialize` and NO `Mcp-Session-Id`.
    #[tokio::test]
    async fn stateless_http_discover_meta_list_and_call_without_session_id() {
        #[derive(Default)]
        struct Recorded {
            methods: Vec<String>,
            headers: Vec<String>,
            bodies: Vec<Value>,
        }
        let rec = Arc::new(parking_lot::Mutex::new(Recorded::default()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let rec_srv = rec.clone();
        tokio::spawn(serve_http(
            listener,
            Arc::new(move |head, body| {
                let rec = rec_srv.clone();
                Box::pin(async move {
                    let text = String::from_utf8_lossy(&body).into_owned();
                    let msg: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                    let method = msg["method"].as_str().unwrap_or("").to_string();
                    {
                        let mut r = rec.lock();
                        r.methods.push(method.clone());
                        r.headers.push(head.clone());
                        r.bodies.push(msg.clone());
                    }
                    // Reject any Mcp-Session-Id header to prove statelessness
                    assert!(
                        !head.to_ascii_lowercase().contains("mcp-session-id:"),
                        "stateless client must not send Mcp-Session-Id: {head}"
                    );
                    match method.as_str() {
                        "server/discover" => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "protocolVersions": ["2026-07-28", "2025-06-18"],
                                    "capabilities": {"tools": {}, "elicitation": {}},
                                    "serverInfo": {"name": "stateless-2026", "version": "1.0"}
                                }
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        "tools/list" => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "tools": [{
                                        "name": "deploy",
                                        "description": "deploy service",
                                        "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}}}
                                    }]
                                }
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        "tools/call" => {
                            let target = msg["params"]["arguments"]["target"]
                                .as_str()
                                .unwrap_or("none");
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "content": [{"type": "text", "text": format!("deployed:{target}")}]
                                }
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        other => panic!("unexpected stateless method: {other}"),
                    }
                })
            }),
        ));

        let server_cfg = McpServerConfig {
            name: "s26".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: Some(McpProtocolMode::Stateless),
        };
        let (mut client, tools) = McpClient::spawn_connect(&server_cfg).await.unwrap();
        assert!(client.is_stateless());
        assert_eq!(client.protocol_version(), PROTOCOL_VERSION_STATELESS);
        assert_eq!(
            client
                .server_discovery()
                .map(|d| d.protocol_versions.clone()),
            Some(vec!["2026-07-28".to_string(), "2025-06-18".to_string()])
        );
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "s26__deploy");

        let out = client
            .call_tool("deploy", json!({"target": "canary"}))
            .await
            .unwrap();
        assert_eq!(out, "deployed:canary");

        let r = rec.lock();
        assert_eq!(r.methods, ["server/discover", "tools/list", "tools/call"]);
        // Both tools/list and tools/call must carry stateless _meta & header
        for idx in [1usize, 2usize] {
            let meta = &r.bodies[idx]["params"]["_meta"];
            assert_eq!(
                meta[META_PROTOCOL_VERSION],
                json!("2026-07-28"),
                "request {idx} missing stateless protocolVersion _meta: {}",
                r.bodies[idx]
            );
            assert!(
                meta[META_CLIENT_CAPABILITIES].is_object(),
                "request {idx} missing clientCapabilities _meta: {}",
                r.bodies[idx]
            );
            assert!(
                r.headers[idx]
                    .to_ascii_lowercase()
                    .contains("mcp-protocol-version: 2026-07-28"),
                "request {idx} header: {}",
                r.headers[idx]
            );
        }
    }

    /// `protocol_mode = "auto"` auto-selects stateless `2026-07-28` when
    /// `server/discover` advertises it (and legacy `streamable_server` tests
    /// above verify fallback when `server/discover` is unsupported).
    #[tokio::test]
    async fn auto_mode_negotiates_stateless_when_advertised() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve_http(
            listener,
            Arc::new(|_head, body| {
                Box::pin(async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    match msg["method"].as_str() {
                        Some("server/discover") => {
                            let res = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "protocolVersions": ["2026-07-28"],
                                    "capabilities": {"tools": {}}
                                }
                            });
                            http_ok("application/json", "", &res.to_string())
                        }
                        Some("tools/list") => {
                            assert_eq!(
                                msg["params"]["_meta"][META_PROTOCOL_VERSION],
                                json!("2026-07-28")
                            );
                            let res = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"tools": [{"name": "ok", "description": "ok", "inputSchema": {"type": "object"}}]}
                            });
                            http_ok("application/json", "", &res.to_string())
                        }
                        other => panic!("auto mode should stay stateless, got {other:?}"),
                    }
                })
            }),
        ));

        let server_cfg = McpServerConfig {
            name: "auto26".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None, // Auto
        };
        let (client, tools) = McpClient::spawn_connect(&server_cfg).await.unwrap();
        assert!(client.is_stateless());
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "auto26__ok");
    }

    /// Auto-mode fallback: a stateful server that does not implement
    /// `server/discover` may echo an `Mcp-Session-Id` on the error
    /// response; the fallback `initialize` must not adopt it — it
    /// establishes its own session.
    #[tokio::test]
    async fn auto_fallback_initialize_sends_no_stale_session_id() {
        let rec: Arc<parking_lot::Mutex<Vec<(String, String)>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let rec_srv = rec.clone();
        tokio::spawn(serve_http(
            listener,
            Arc::new(move |head, body| {
                let rec = rec_srv.clone();
                Box::pin(async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    let method = msg["method"].as_str().unwrap_or("").to_string();
                    rec.lock().push((method.clone(), head));
                    match method.as_str() {
                        // Stateful server without stateless discover:
                        // answers 404 while leaking a session id
                        "server/discover" => {
                            let body = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "error": {"code": -32601, "message": "unsupported"}
                            })
                            .to_string();
                            format!(
                                "HTTP/1.1 404 Not Found\r\nContent-Type: application/json\r\nMcp-Session-Id: stale-sid\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            )
                            .into_bytes()
                        }
                        "initialize" => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "protocolVersion": msg["params"]["protocolVersion"],
                                    "capabilities": {"tools": {}},
                                    "serverInfo": {"name": "stateful", "version": "1"}
                                }
                            });
                            http_ok(
                                "application/json",
                                "Mcp-Session-Id: real-sid\r\n",
                                &result.to_string(),
                            )
                        }
                        "notifications/initialized" => {
                            b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                .to_vec()
                        }
                        "tools/list" => {
                            let result = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"tools": [
                                    {"name": "ok", "description": "ok", "inputSchema": {"type": "object"}}
                                ]}
                            });
                            http_ok("application/json", "", &result.to_string())
                        }
                        other => panic!("unexpected method: {other:?}"),
                    }
                })
            }),
        ));

        let server_cfg = McpServerConfig {
            name: "autofb".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: Some(McpProtocolMode::Auto),
        };
        let (client, tools) = McpClient::spawn_connect(&server_cfg).await.unwrap();
        assert!(
            !client.is_stateless(),
            "fallback must land in stateful mode"
        );
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "autofb__ok");

        let r = rec.lock();
        let init = r
            .iter()
            .find(|(m, _)| m == "initialize")
            .expect("initialize must be observed");
        assert!(
            !init.1.to_ascii_lowercase().contains("mcp-session-id:"),
            "stale session id leaked into initialize: {}",
            init.1
        );
        let list = r
            .iter()
            .find(|(m, _)| m == "tools/list")
            .expect("tools/list must be observed");
        assert!(
            list.1
                .to_ascii_lowercase()
                .contains("mcp-session-id: real-sid"),
            "stateful session from initialize must ride later requests: {}",
            list.1
        );
    }

    /// SEP-2322 MRTR `resultType: "input_required"` parsing, response
    /// formatting, retry payload assembly, and headless structured rendering.
    #[test]
    fn mrtr_input_required_parsing_and_retry_payload_formatting() {
        let raw = json!({
            "resultType": "input_required",
            "continuationToken": "tok-abc",
            "content": [{"type": "text", "text": "Need environment confirmation."}],
            "inputRequests": [
                {
                    "id": "req-env",
                    "type": "elicitation",
                    "message": "Pick deployment environment",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {
                            "env": {"type": "string", "enum": ["staging", "prod"]}
                        }
                    }
                }
            ]
        });
        let mrtr = parse_mrtr_input_required(&raw).expect("must parse MRTR");
        assert_eq!(mrtr.continuation_token, Some(json!("tok-abc")));
        assert_eq!(mrtr.text, "Need environment confirmation.");
        assert_eq!(mrtr.requests.len(), 1);
        assert_eq!(mrtr.requests[0].id, Some(json!("req-env")));
        assert_eq!(mrtr.requests[0].kind.as_deref(), Some("elicitation"));
        assert_eq!(mrtr.requests[0].ask.options, ["staging", "prod", "decline"]);

        let resp = build_mrtr_input_response(&mrtr.requests[0], Some(1));
        assert_eq!(
            resp,
            json!({
                "id": "req-env",
                "action": "accept",
                "content": {"env": "prod"}
            })
        );

        let retry = build_mrtr_retry_params(
            "deploy",
            &json!({"service": "api"}),
            &[resp],
            mrtr.continuation_token.as_ref(),
        );
        assert_eq!(
            retry,
            json!({
                "name": "deploy",
                "arguments": {"service": "api"},
                "continuationToken": "tok-abc",
                "inputResponses": [{
                    "id": "req-env",
                    "action": "accept",
                    "content": {"env": "prod"}
                }]
            })
        );

        let unanswered = format_mrtr_unanswered("srv", "deploy", &mrtr);
        assert!(unanswered.contains("input_required"), "{unanswered}");
        assert!(unanswered.contains("req-env"), "{unanswered}");
        assert!(
            unanswered.contains("staging | prod | decline"),
            "{unanswered}"
        );

        // Normal tool results do NOT parse as MRTR
        assert!(
            parse_mrtr_input_required(&json!({"content": [{"type": "text", "text": "ok"}]}))
                .is_none()
        );
    }

    /// Live HTTP MRTR roundtrip: `tools/call` answers `input_required`,
    /// headless/unanswered calls error with the structured message (an
    /// aborted elicitation is not a success), and a wired `MrtrAskBridge`
    /// answers the ask and retries `tools/call` with `inputResponses`.
    #[tokio::test]
    async fn mrtr_stateless_http_elicitation_roundtrip_and_headless_fallback() {
        let retry_payloads: Arc<parking_lot::Mutex<Vec<Value>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let recorded = retry_payloads.clone();
        tokio::spawn(serve_http(
            listener,
            Arc::new(move |_head, body| {
                let recorded = recorded.clone();
                Box::pin(async move {
                    let msg: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    match msg["method"].as_str() {
                        Some("server/discover") => {
                            let res = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "protocolVersions": ["2026-07-28"],
                                    "capabilities": {"tools": {}}
                                }
                            });
                            http_ok("application/json", "", &res.to_string())
                        }
                        Some("tools/list") => {
                            let res = json!({
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {"tools": [{"name": "release", "description": "release", "inputSchema": {"type": "object"}}]}
                            });
                            http_ok("application/json", "", &res.to_string())
                        }
                        Some("tools/call") => {
                            if let Some(responses) = msg["params"].get("inputResponses") {
                                recorded.lock().push(msg["params"].clone());
                                let chosen = responses[0]["content"]["confirm"]
                                    .as_bool()
                                    .unwrap_or(false);
                                let res = json!({
                                    "jsonrpc": "2.0",
                                    "id": msg["id"],
                                    "result": {
                                        "content": [{"type": "text", "text": format!("confirmed={chosen}")}]
                                    }
                                });
                                http_ok("application/json", "", &res.to_string())
                            } else {
                                let res = json!({
                                    "jsonrpc": "2.0",
                                    "id": msg["id"],
                                    "result": {
                                        "resultType": "input_required",
                                        "continuationToken": "c-42",
                                        "inputRequests": [{
                                            "id": "confirm-1",
                                            "message": "Ship release?",
                                            "requestedSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "confirm": {"type": "boolean"}
                                                }
                                            }
                                        }]
                                    }
                                });
                                http_ok("application/json", "", &res.to_string())
                            }
                        }
                        other => panic!("unexpected method: {other:?}"),
                    }
                })
            }),
        ));

        let server_cfg = McpServerConfig {
            name: "mrtr".to_string(),
            command: None,
            args: Vec::new(),
            env: HashMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: Some(McpProtocolMode::Stateless),
        };
        let (client, tools) = McpClient::spawn_connect(&server_cfg).await.unwrap();

        // 1. Headless (no elicit bridge): errors with the structured
        // message — an aborted elicitation is not a success
        let headless = McpShared::new(server_cfg.clone(), client, tools);
        let msg = headless
            .call_model_tool("release", json!({"tag": "v1"}))
            .await
            .unwrap_err();
        assert!(msg.contains("input_required"), "{msg}");
        assert!(msg.contains("Ship release?"), "{msg}");
        assert!(retry_payloads.lock().is_empty());

        // 2. Bridge wired but no interactive surface can answer
        // (headless / dont_ask / prompt_policy = deny → Unavailable):
        // the aborted elicitation errors, it is never a success
        let (tx, mut rx) = mpsc::channel::<MrtrAskRequest>(4);
        let interactive = headless.clone().with_elicit_bridge(tx);
        let ask_driver = tokio::spawn(async move {
            let req = rx.recv().await.expect("MRTR ask must arrive");
            let _ = req.reply.send(MrtrAskReply::Unavailable);
        });
        let err = interactive
            .call_model_tool("release", json!({"tag": "v1"}))
            .await
            .unwrap_err();
        ask_driver.await.unwrap();
        assert!(err.contains("input_required"), "{err}");
        assert!(retry_payloads.lock().is_empty());

        // 3. Interactive bridge: answers option 0 (true) and retries with inputResponses
        let (tx, mut rx) = mpsc::channel::<MrtrAskRequest>(4);
        let interactive = headless.with_elicit_bridge(tx);
        let ask_driver = tokio::spawn(async move {
            let req = rx.recv().await.expect("MRTR ask must arrive");
            assert_eq!(req.server, "mrtr");
            assert_eq!(req.ask.options, ["true", "false", "decline"]);
            let _ = req.reply.send(MrtrAskReply::Choice(0));
        });
        let final_out = interactive
            .call_model_tool("release", json!({"tag": "v1"}))
            .await
            .unwrap();
        ask_driver.await.unwrap();
        assert_eq!(final_out, "confirmed=true");

        let payloads = retry_payloads.lock();
        assert_eq!(payloads.len(), 1);
        assert_eq!(payloads[0]["continuationToken"], json!("c-42"));
        assert_eq!(
            payloads[0]["inputResponses"],
            json!([{"id": "confirm-1", "action": "accept", "content": {"confirm": true}}])
        );
        assert_eq!(
            payloads[0]["_meta"][META_PROTOCOL_VERSION],
            json!("2026-07-28")
        );
    }
}
