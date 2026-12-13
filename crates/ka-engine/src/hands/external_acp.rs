//! Opt-in external ACP v2/v1 harness delegate (`external_agent` hand).
//!
//! Spawns a user-configured local ACP coding agent (`[[external_agents]]` in
//! `ka.toml`) over stdio JSON-RPC 2.0 (`initialize` → `session/new` →
//! `session/prompt`) through the session `[sandbox]` policy exactly like
//! bash (fail-closed when the enforcement backend is missing), aggregates
//! `session/update` text deltas, auto-denies
//! unexpected `session/request_permission` calls unless explicitly allowed in
//! config, enforces `timeout_secs`, and kills the entire child process group
//! on timeout or drop.
//!
//! Strictly gated off in `--safe-mode` (`bare_mode`), on leaf team members,
//! and whenever `[[external_agents]]` is empty.

use std::path::Path;
use std::pin::Pin;
use std::process::Stdio;
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::Command;

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};
use crate::config::{ExternalAgentConfig, ShellEnvPolicy};
use crate::features::FeatureSlot;

/// Preferred ACP protocol version sent during `initialize`.
const ACP_CLIENT_PROTOCOL_V2: u64 = 2;
/// Fallback ACP protocol version if a strict v1 agent rejects v2.
const ACP_CLIENT_PROTOCOL_V1: u64 = 1;
/// Maximum single JSON-RPC line accepted from an external ACP child (4 MiB).
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum aggregated assistant text collected from one external turn (512 KiB).
const MAX_OUTPUT_BYTES: usize = 512 * 1024;

/// Whether the `external_agent` hand may be registered for this engine session.
/// Strictly off in `--safe-mode`, on leaf team members, or when unconfigured.
pub fn should_register_external_agents(
    agents: &[ExternalAgentConfig],
    bare_mode: bool,
    leaf: bool,
) -> bool {
    !agents.is_empty() && !bare_mode && !leaf
}

/// The opt-in `external_agent` hand over configured `[[external_agents]]`.
pub struct ExternalAcpHand {
    agents: Vec<ExternalAgentConfig>,
    features: FeatureSlot,
}

impl ExternalAcpHand {
    /// Construct the hand over the session's configured external ACP agents.
    pub fn new(agents: Vec<ExternalAgentConfig>, features: FeatureSlot) -> Self {
        Self { agents, features }
    }

    fn visible_agents(&self) -> Vec<&ExternalAgentConfig> {
        let toggles = self.features.read();
        self.agents
            .iter()
            .filter(|a| toggles.agent_enabled(&a.name))
            .collect()
    }
}

impl Hand for ExternalAcpHand {
    fn def(&self) -> HandDef {
        let visible = self.visible_agents();
        let names: Vec<Value> = visible
            .iter()
            .map(|a| Value::String(a.name.clone()))
            .collect();
        let mut desc = String::from(
            "Delegate a bounded task or second-opinion review to a configured external ACP \
             coding agent over stdio (Exec clearance; unexpected permission requests are \
             auto-denied unless explicitly allowed in config). Configured agents: ",
        );
        for (idx, a) in visible.iter().enumerate() {
            if idx > 0 {
                desc.push_str(", ");
            }
            desc.push_str(&a.name);
            if let Some(d) = a
                .description
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                desc.push_str(&format!(" ({d})"));
            }
        }
        HandDef {
            name: "external_agent".to_string(),
            description: desc,
            parameters: json!({
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "description": "Name of a configured [[external_agents]] entry",
                        "enum": names,
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Bounded task or review prompt to send to the external agent",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Optional working directory (default: session cwd)",
                    }
                },
                "required": ["agent", "prompt"]
            }),
            clearance: Clearance::Exec,
            read_only: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            if crate::conventions::bare_mode() {
                return ToolOutput::err("external_agent: disabled in safe mode");
            }
            let Some(agent_name) = args
                .get("agent")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("external_agent: missing required 'agent'");
            };
            let Some(prompt) = args
                .get("prompt")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            else {
                return ToolOutput::err("external_agent: missing required non-empty 'prompt'");
            };
            if !self.features.read().agent_enabled(agent_name) {
                return ToolOutput::err(format!(
                    "external_agent: agent {agent_name:?} is disabled by a session feature toggle"
                ));
            }
            let Some(agent_cfg) = self.agents.iter().find(|a| a.name == agent_name) else {
                let avail: Vec<&str> = self
                    .visible_agents()
                    .into_iter()
                    .map(|a| a.name.as_str())
                    .collect();
                return ToolOutput::err(format!(
                    "external_agent: unknown agent {agent_name:?} (configured: {})",
                    avail.join(", ")
                ));
            };
            let cwd = args
                .get("cwd")
                .and_then(Value::as_str)
                .map(|p| super::read::resolve(ctx, p))
                .unwrap_or_else(|| ctx.cwd.clone());
            match run_external_acp(agent_cfg, prompt, &cwd, &ctx.shell_env, &ctx.sandbox).await {
                Ok(text) if text.trim().is_empty() => {
                    ToolOutput::ok("(external agent returned empty response)")
                }
                Ok(text) => ToolOutput::ok(text),
                Err(e) => ToolOutput::err(e),
            }
        })
    }
}

/// Drop guard that kills the spawned ACP child's process group on timeout,
/// error, or future cancellation (matching `bash.rs`'s safe process-tree kill).
struct KillGuard {
    pid: Option<u32>,
    armed: bool,
}

impl KillGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(pid) = self.pid {
            #[cfg(unix)]
            super::bash::kill_tree(pid);
            #[cfg(not(unix))]
            let _ = pid;
        }
    }
}

enum BoundedLine {
    Line(String),
    TooLong,
    Eof,
}

async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> std::io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let mut oversized = false;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if oversized {
                return Ok(BoundedLine::TooLong);
            }
            if buf.is_empty() {
                return Ok(BoundedLine::Eof);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if !oversized && buf.len().saturating_add(pos) <= max_bytes {
                buf.extend_from_slice(&available[..pos]);
            } else {
                oversized = true;
            }
            reader.consume(pos + 1);
            if oversized {
                return Ok(BoundedLine::TooLong);
            }
            break;
        }
        let len = available.len();
        if !oversized && buf.len().saturating_add(len) <= max_bytes {
            buf.extend_from_slice(available);
        } else {
            oversized = true;
        }
        reader.consume(len);
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(BoundedLine::Line(
        String::from_utf8_lossy(&buf).into_owned(),
    ))
}

async fn send_rpc<W: AsyncWrite + Unpin>(stdin: &mut W, msg: &Value) -> Result<(), String> {
    let mut line = serde_json::to_string(msg).map_err(|e| format!("serialize rpc: {e}"))?;
    line.push('\n');
    stdin
        .write_all(line.as_bytes())
        .await
        .map_err(|e| format!("write to external agent: {e}"))?;
    stdin
        .flush()
        .await
        .map_err(|e| format!("flush external agent stdin: {e}"))
}

/// Extract assistant text delta from one ACP `session/update` params object.
fn extract_update_text(params: &Value) -> Option<String> {
    let update = params.get("update").unwrap_or(params);
    if let Some(kind) = update.get("sessionUpdate").and_then(Value::as_str) {
        if kind != "agent_message_chunk" && kind != "message_chunk" {
            return None;
        }
    }
    if let Some(content) = update.get("content") {
        if let Some(t) = content.get("text").and_then(Value::as_str) {
            return Some(t.to_string());
        }
        if let Some(s) = content.as_str() {
            return Some(s.to_string());
        }
        if let Some(parts) = content.as_array() {
            let joined: String = parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect();
            if !joined.is_empty() {
                return Some(joined);
            }
        }
    }
    update
        .get("text")
        .or_else(|| update.get("delta"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Choose the fail-closed (or explicitly permitted `allow_once`) response for
/// an incoming `session/request_permission` request from the child agent.
fn permission_response(id: Value, params: &Value, allow_permissions: bool) -> (Value, bool) {
    let options = params.get("options").and_then(Value::as_array);
    let pick_by_kinds = |kinds: &[&str]| -> Option<String> {
        options?.iter().find_map(|opt| {
            let kind = opt.get("kind").and_then(Value::as_str)?;
            if kinds.contains(&kind) {
                opt.get("optionId")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            } else {
                None
            }
        })
    };

    if allow_permissions {
        if let Some(option_id) = pick_by_kinds(&["allow_once"]) {
            return (
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "outcome": {"outcome": "selected", "optionId": option_id},
                        "option": {"optionId": option_id},
                        "optionId": option_id,
                    }
                }),
                false,
            );
        }
    }

    // Fail-closed deny: prefer an explicit reject option; otherwise cancel.
    if let Some(reject_id) = pick_by_kinds(&["reject_once", "reject_always"]) {
        (
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "outcome": {"outcome": "selected", "optionId": reject_id},
                    "option": {"optionId": reject_id},
                    "optionId": reject_id,
                }
            }),
            true,
        )
    } else {
        (
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "outcome": {"outcome": "cancelled"},
                }
            }),
            true,
        )
    }
}

fn append_bounded(out: &mut String, truncated: &mut bool, chunk: &str) {
    if *truncated || chunk.is_empty() {
        return;
    }
    let remaining = MAX_OUTPUT_BYTES.saturating_sub(out.len());
    if chunk.len() <= remaining {
        out.push_str(chunk);
    } else {
        let mut end = remaining;
        while end > 0 && !chunk.is_char_boundary(end) {
            end -= 1;
        }
        out.push_str(&chunk[..end]);
        *truncated = true;
    }
}

/// Wait for the JSON-RPC response carrying `expected_id`, collecting any
/// `session/update` text deltas and handling server-to-client requests along
/// the way.
async fn read_rpc_response<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: &mut R,
    stdin: &mut W,
    expected_id: u64,
    allow_permissions: bool,
    collected: &mut String,
    truncated: &mut bool,
    denied_permissions: &mut usize,
) -> Result<Value, String> {
    loop {
        let line = match read_bounded_line(reader, MAX_LINE_BYTES)
            .await
            .map_err(|e| format!("read from external agent: {e}"))?
        {
            BoundedLine::Eof => {
                return Err(format!(
                    "external agent exited before responding to request id {expected_id}"
                ));
            }
            BoundedLine::TooLong => {
                return Err("external agent sent a JSON-RPC line exceeding 4 MiB".to_string());
            }
            BoundedLine::Line(l) => l,
        };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };

        if let Some(method) = msg.get("method").and_then(Value::as_str) {
            match method {
                "session/update" => {
                    if let Some(text) = extract_update_text(&msg["params"]) {
                        append_bounded(collected, truncated, &text);
                    }
                }
                "session/request_permission" => {
                    if let Some(req_id) = msg.get("id").filter(|v| !v.is_null()).cloned() {
                        let (reply, denied) =
                            permission_response(req_id, &msg["params"], allow_permissions);
                        if denied {
                            *denied_permissions += 1;
                        }
                        send_rpc(stdin, &reply).await?;
                    }
                }
                _ => {
                    if let Some(req_id) = msg.get("id").filter(|v| !v.is_null()).cloned() {
                        let reply = json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32601,
                                "message": format!("method not supported by ka external ACP client: {method}")
                            }
                        });
                        send_rpc(stdin, &reply).await?;
                    }
                }
            }
            continue;
        }

        if msg.get("id").and_then(Value::as_u64) == Some(expected_id) {
            // JSON-RPC success results may carry `"error": null` (ACP
            // agents have shipped it) — only a real error object is one.
            if let Some(err) = msg.get("error").filter(|v| !v.is_null()) {
                return Err(format!("acp error: {err}"));
            }
            return Ok(msg["result"].clone());
        }
    }
}

/// Single-quote a fragment for safe shell embedding (mirrors
/// `bash::sh_quote`).
fn sh_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

/// Run one bounded stdio ACP session (`initialize` → `session/new` →
/// `session/prompt`) against `agent`, returning the aggregated assistant text.
/// The launch routes through the session `[sandbox]` policy exactly like
/// bash; a policy that cannot be enforced fails the call closed.
pub async fn run_external_acp(
    agent: &ExternalAgentConfig,
    prompt: &str,
    cwd: &Path,
    shell_env: &ShellEnvPolicy,
    sandbox: &ka_sandbox::Policy,
) -> Result<String, String> {
    let timeout = agent.effective_timeout();
    // Wrap the launch like bash: `wrap_command` fail-closes when the
    // policy is on but no enforcement tool is available, and the proxy
    // env rides the backend itself for env-clearing backends.
    let mut script = sh_quote(&agent.command);
    for arg in &agent.args {
        script.push(' ');
        script.push_str(&sh_quote(arg));
    }
    let argv = ka_sandbox::wrap_command(sandbox, &script, cwd)
        .map_err(|e| format!("external_agent {}: sandbox: {e}", agent.name))?;
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    shell_env.apply_to(&mut cmd);
    // [sandbox] PERM-03: a domain-restricted policy keeps the loopback
    // proxy live and injects its URL (applied LAST so the policy wins
    // over inherited or [shell] env_set proxy vars); Err fails the call
    // closed rather than running the agent without its configured filter.
    match ka_sandbox::proxy_env(sandbox) {
        Ok(Some(env)) => {
            for (name, value) in env.vars() {
                cmd.env(name, value);
            }
        }
        Ok(None) => {}
        Err(e) => return Err(format!("external_agent {}: sandbox proxy: {e}", agent.name)),
    }
    // CVE-2026-82533: propagate registered loopback control-plane ports
    // to child processes so nested proxies enforce isolation.
    if let Some(ports) = ka_sandbox::control_ports_env() {
        cmd.env("KA_CONTROL_PORTS", ports);
    }
    #[cfg(unix)]
    cmd.process_group(0);

    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "external_agent {}: failed to spawn {:?}: {e}",
            agent.name, agent.command
        )
    })?;
    let mut guard = KillGuard {
        pid: child.id(),
        armed: true,
    };

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| format!("external_agent {}: child stdin unavailable", agent.name))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("external_agent {}: child stdout unavailable", agent.name))?;
    let mut reader = BufReader::new(stdout);

    let allow_permissions = agent.permissions_allowed();
    let exchange = async {
        let mut collected = String::new();
        let mut truncated = false;
        let mut denied_permissions = 0usize;
        let mut next_id = 1u64;

        // 1. initialize (prefer ACP v2; fall back once to v1 on RPC error)
        let init_id = next_id;
        next_id += 1;
        send_rpc(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": init_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": ACP_CLIENT_PROTOCOL_V2,
                    "clientInfo": {"name": "ka", "version": env!("CARGO_PKG_VERSION")},
                    "clientCapabilities": {},
                }
            }),
        )
        .await?;
        let init_res = read_rpc_response(
            &mut reader,
            &mut stdin,
            init_id,
            allow_permissions,
            &mut collected,
            &mut truncated,
            &mut denied_permissions,
        )
        .await;
        if let Err(v2_err) = init_res {
            if v2_err.starts_with("acp error:") {
                let fallback_id = next_id;
                next_id += 1;
                send_rpc(
                    &mut stdin,
                    &json!({
                        "jsonrpc": "2.0",
                        "id": fallback_id,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": ACP_CLIENT_PROTOCOL_V1,
                            "clientInfo": {"name": "ka", "version": env!("CARGO_PKG_VERSION")},
                            "clientCapabilities": {},
                        }
                    }),
                )
                .await?;
                read_rpc_response(
                    &mut reader,
                    &mut stdin,
                    fallback_id,
                    allow_permissions,
                    &mut collected,
                    &mut truncated,
                    &mut denied_permissions,
                )
                .await?;
            } else {
                return Err(v2_err);
            }
        }

        // 2. session/new
        let new_id = next_id;
        next_id += 1;
        send_rpc(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": new_id,
                "method": "session/new",
                "params": {
                    "cwd": cwd.to_string_lossy(),
                    "mcpServers": [],
                }
            }),
        )
        .await?;
        let new_res = read_rpc_response(
            &mut reader,
            &mut stdin,
            new_id,
            allow_permissions,
            &mut collected,
            &mut truncated,
            &mut denied_permissions,
        )
        .await?;
        let session_id = new_res
            .get("sessionId")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "session/new response missing sessionId".to_string())?
            .to_string();

        // 3. session/prompt
        let prompt_id = next_id;
        send_rpc(
            &mut stdin,
            &json!({
                "jsonrpc": "2.0",
                "id": prompt_id,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [{"type": "text", "text": prompt}],
                }
            }),
        )
        .await?;
        let prompt_res = read_rpc_response(
            &mut reader,
            &mut stdin,
            prompt_id,
            allow_permissions,
            &mut collected,
            &mut truncated,
            &mut denied_permissions,
        )
        .await?;

        if collected.is_empty() {
            if let Some(fallback) = prompt_res
                .get("text")
                .and_then(Value::as_str)
                .or_else(|| prompt_res.pointer("/content/text").and_then(Value::as_str))
            {
                append_bounded(&mut collected, &mut truncated, fallback);
            }
        }
        if truncated {
            collected.push_str("\n[external_agent output truncated at 512 KiB]");
        }
        if collected.trim().is_empty() && denied_permissions > 0 {
            collected = format!(
                "(external agent returned no text; {denied_permissions} permission request(s) auto-denied)"
            );
        }
        Ok::<String, String>(collected)
    };

    let outcome = tokio::time::timeout(timeout, exchange).await;
    drop(stdin);

    match outcome {
        Ok(res) => {
            if tokio::time::timeout(Duration::from_millis(200), child.wait())
                .await
                .is_ok_and(|w| w.is_ok())
            {
                guard.disarm();
            } else {
                let _ = child.start_kill();
            }
            res.map_err(|e| format!("external_agent {}: {e}", agent.name))
        }
        Err(_) => {
            let _ = child.start_kill();
            // `guard` remains armed and kills the entire process group on drop.
            Err(format!(
                "external_agent {}: timed out after {}s (killed)",
                agent.name,
                timeout.as_secs()
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::features::FeatureToggles;
    use crate::hands::{Ledger, Spill};

    fn python3_available() -> bool {
        std::process::Command::new("python3")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    fn test_ctx(cwd: std::path::PathBuf) -> HandContext {
        HandContext {
            cwd,
            ledger: std::sync::Arc::new(parking_lot::Mutex::new(Ledger::default())),
            spill: std::sync::Arc::new(Spill::new()),
            snapshots: std::sync::Arc::new(parking_lot::Mutex::new(
                crate::hands::snapshots::Snapshots::inert(),
            )),
            jobs: std::sync::Arc::new(crate::hands::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: false,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: ShellEnvPolicy::default(),
        }
    }

    /// Mock stdio ACP agent: handles `initialize`, `session/new`,
    /// `session/prompt`, sends an unexpected `session/request_permission`
    /// and verifies the client auto-denies it, streams two `session/update`
    /// text deltas (plus one thought chunk that must not leak into the
    /// assistant reply), and finishes with `end_turn`.
    #[tokio::test]
    async fn mock_acp_agent_aggregates_updates_and_denies_unexpected_permission() {
        if !python3_available() {
            return;
        }
        let script = r#"
import json, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    if method == "initialize":
        ver = min(msg.get("params", {}).get("protocolVersion", 1), 2)
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": ver}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "ext-sess-1"}})
    elif method == "session/prompt":
        prompt_id = msg["id"]
        sid = msg["params"]["sessionId"]
        prompt_text = msg["params"]["prompt"][0]["text"]
        # Ask for an unexpected permission — client MUST auto-deny it
        send({
            "jsonrpc": "2.0",
            "id": 99,
            "method": "session/request_permission",
            "params": {
                "sessionId": sid,
                "toolCall": {"title": "rm -rf /"},
                "options": [
                    {"optionId": "0", "name": "allow", "kind": "allow_once"},
                    {"optionId": "1", "name": "always", "kind": "allow_always"},
                    {"optionId": "2", "name": "deny", "kind": "reject_once"},
                ],
            },
        })
        perm_line = sys.stdin.readline()
        perm_resp = json.loads(perm_line)
        denied = perm_resp.get("result", {}).get("optionId") == "2"
        # Thought chunks must be skipped; message chunks must be concatenated
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": {"type": "text", "text": "secret thinking"},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"reviewed({prompt_text}): "},
                },
            },
        })
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"looks good [denied={denied}]"},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": prompt_id, "result": {"stopReason": "end_turn"}})
        break
"#;
        let agent = ExternalAgentConfig {
            name: "mock-codex".to_string(),
            command: "python3".to_string(),
            args: vec!["-u".to_string(), "-c".to_string(), script.to_string()],
            timeout_secs: Some(15),
            description: Some("mock ACP reviewer".to_string()),
            allow_permissions: None,
        };
        let hand = ExternalAcpHand::new(vec![agent], FeatureToggles::slot(Vec::new()));
        assert_eq!(hand.def().name, "external_agent");
        assert_eq!(hand.def().clearance, Clearance::Exec);
        assert!(!hand.def().read_only);

        let ctx = test_ctx(std::env::temp_dir());
        let out = hand
            .execute(
                &json!({"agent": "mock-codex", "prompt": "check diff"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "unexpected error: {}", out.content);
        assert_eq!(
            out.content,
            "reviewed(check diff): looks good [denied=True]"
        );
        assert!(!out.content.contains("secret thinking"));
    }

    /// A hanging external ACP agent is terminated promptly at `timeout_secs`
    /// and its process group (including child sleepers) is killed.
    #[tokio::test]
    async fn mock_acp_agent_timeout_kills_child_process() {
        if !python3_available() {
            return;
        }
        let pid_file = std::env::temp_dir().join(format!(
            "ka-ext-acp-pid-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_file(&pid_file);
        let script = format!(
            r#"
import json, os, subprocess, sys, time

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    if m == "initialize":
        send({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"protocolVersion": 2}}}})
    elif m == "session/new":
        sleeper = subprocess.Popen(["sleep", "60"])
        with open({pid_path:?}, "w") as f:
            f.write(f"{{os.getpid()}}\n{{sleeper.pid}}\n")
        send({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"sessionId": "hang-1"}}}})
    elif m == "session/prompt":
        time.sleep(60)
"#,
            pid_path = pid_file.display().to_string()
        );
        let agent = ExternalAgentConfig {
            name: "hanger".to_string(),
            command: "python3".to_string(),
            args: vec!["-u".to_string(), "-c".to_string(), script],
            timeout_secs: Some(1),
            description: None,
            allow_permissions: None,
        };
        let hand = ExternalAcpHand::new(vec![agent], FeatureToggles::slot(Vec::new()));
        let ctx = test_ctx(std::env::temp_dir());

        let start = std::time::Instant::now();
        let out = hand
            .execute(&json!({"agent": "hanger", "prompt": "hang forever"}), &ctx)
            .await;
        assert!(out.is_error, "timeout must error: {}", out.content);
        assert!(
            out.content.contains("timed out"),
            "error must report timeout: {}",
            out.content
        );
        assert!(
            start.elapsed() < Duration::from_secs(6),
            "timeout must trigger promptly, took {:?}",
            start.elapsed()
        );

        // Give the OS a short beat to reap killed processes, then verify both
        // the mock agent and its grandchild sleeper are dead.
        #[cfg(unix)]
        if let Ok(contents) = std::fs::read_to_string(&pid_file) {
            tokio::time::sleep(Duration::from_millis(150)).await;
            for raw in contents.lines().filter(|l| !l.trim().is_empty()) {
                let alive = std::process::Command::new("kill")
                    .args(["-0", raw.trim()])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                assert!(!alive, "process {raw} survived timeout kill");
            }
        }
        let _ = std::fs::remove_file(&pid_file);
    }

    /// F21: a JSON-RPC success response carrying `"error": null` is
    /// accepted (with its result), not treated as an RPC error; a real
    /// error object still fails. Drives `read_rpc_response` directly
    /// over an in-memory reader/writer.
    #[tokio::test]
    async fn rpc_null_error_field_is_not_an_rpc_error() {
        let stream = concat!(
            r#"{"jsonrpc":"2.0","method":"session/update","params":{"update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"hi"}}}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":1,"error":null,"result":{"protocolVersion":2}}"#,
            "\n",
        );
        let mut reader = stream.as_bytes();
        let mut stdin = Vec::new();
        let mut collected = String::new();
        let mut truncated = false;
        let mut denied = 0usize;
        let result = read_rpc_response(
            &mut reader,
            &mut stdin,
            1,
            false,
            &mut collected,
            &mut truncated,
            &mut denied,
        )
        .await;
        assert_eq!(result.unwrap(), json!({"protocolVersion": 2}));
        assert_eq!(collected, "hi");

        // a server-to-client permission request still gets its
        // fail-closed reply written to the writer
        let stream = concat!(
            r#"{"jsonrpc":"2.0","id":7,"method":"session/request_permission","params":{"options":[{"optionId":"deny-1","kind":"reject_once"}]}}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":3,"error":null,"result":{"stopReason":"end_turn"}}"#,
            "\n",
        );
        let mut reader = stream.as_bytes();
        let mut stdin = Vec::new();
        let mut collected = String::new();
        let mut truncated = false;
        let mut denied = 0usize;
        let result = read_rpc_response(
            &mut reader,
            &mut stdin,
            3,
            false,
            &mut collected,
            &mut truncated,
            &mut denied,
        )
        .await;
        assert_eq!(result.unwrap(), json!({"stopReason": "end_turn"}));
        assert_eq!(denied, 1);
        let reply: Value = serde_json::from_slice(&stdin).unwrap();
        assert_eq!(reply["id"], json!(7));
        assert_eq!(reply["result"]["optionId"], json!("deny-1"));

        // a genuine error object still fails the call
        let stream = r#"{"jsonrpc":"2.0","id":2,"error":{"code":-32601,"message":"nope"}}"#;
        let mut reader = stream.as_bytes();
        let mut stdin = Vec::new();
        let mut collected = String::new();
        let mut truncated = false;
        let mut denied = 0usize;
        let err = read_rpc_response(
            &mut reader,
            &mut stdin,
            2,
            false,
            &mut collected,
            &mut truncated,
            &mut denied,
        )
        .await
        .unwrap_err();
        assert!(err.contains("acp error"), "{err}");
    }

    /// F12: a non-Off sandbox policy routes the launch through
    /// `wrap_command` — an unresolvable write grant refuses before any
    /// process is spawned (bash's fail-closed posture).
    #[tokio::test]
    async fn sandbox_policy_fails_closed_when_grant_cannot_resolve() {
        // without the fix the python mock would simply run to success,
        // so the guard keeps this test honest on pythonless hosts
        if !python3_available() {
            return;
        }
        let agent = ExternalAgentConfig {
            name: "gated".to_string(),
            command: "python3".to_string(),
            args: vec![
                "-u".to_string(),
                "-c".to_string(),
                "print('must never run')".to_string(),
            ],
            timeout_secs: Some(15),
            description: None,
            allow_permissions: None,
        };
        let hand = ExternalAcpHand::new(vec![agent], FeatureToggles::slot(Vec::new()));
        let mut ctx = test_ctx(std::env::temp_dir());
        ctx.sandbox = ka_sandbox::Policy::Fs {
            // "/" is a broad root: wrap_command refuses the grant on
            // every host, before backend detection
            allow_write: vec!["/".into()],
            allow_net: false,
            pass_env: Vec::new(),
            net: ka_sandbox::NetDomains::default(),
            protect_git_internals: true,
        };
        let out = hand
            .execute(&json!({"agent": "gated", "prompt": "hi"}), &ctx)
            .await;
        assert!(
            out.is_error,
            "sandboxed launch must fail closed: {}",
            out.content
        );
        assert!(out.content.contains("sandbox"), "{}", out.content);
    }

    /// F12: a domain-restricted sandbox policy injects the loopback
    /// proxy env into the external agent child (the policy wins over
    /// [shell] env), mirroring bash's PERM-03 contract; Policy::Off
    /// injects nothing.
    #[tokio::test]
    async fn domain_policy_injects_proxy_env_into_external_agent() {
        // wrap_command needs an enforcement backend; on hosts without
        // one the fs launch fails closed before any env is injected
        if ka_sandbox::detect_tool().is_none() || !python3_available() {
            return;
        }
        let script = r#"
import json, os, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 2}})
    elif m == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "sbx-1"}})
    elif m == "session/prompt":
        text = "proxy=" + (os.environ.get("HTTPS_PROXY") or "unset") \
            + " no_proxy=" + (os.environ.get("NO_PROXY") or "unset")
        send({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": text},
                },
            },
        })
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
        break
"#;
        let agent = ExternalAgentConfig {
            name: "sbx".to_string(),
            command: "python3".to_string(),
            args: vec!["-u".to_string(), "-c".to_string(), script.to_string()],
            timeout_secs: Some(15),
            description: None,
            allow_permissions: None,
        };
        let hand = ExternalAcpHand::new(vec![agent], FeatureToggles::slot(Vec::new()));
        let mut ctx = test_ctx(std::env::temp_dir());
        ctx.sandbox = ka_sandbox::Policy::Fs {
            allow_write: vec!["/tmp".into()],
            allow_net: false,
            pass_env: Vec::new(),
            net: ka_sandbox::NetDomains {
                allow: vec!["example.com".into()],
                deny: Vec::new(),
            },
            protect_git_internals: true,
        };
        // the policy proxy must win over [shell] env_set
        ctx.shell_env
            .set
            .insert("HTTPS_PROXY".into(), "http://10.9.9.9:1".into());
        let out = hand
            .execute(&json!({"agent": "sbx", "prompt": "report env"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("proxy=http://127.0.0.1:"),
            "policy proxy must reach the agent child: {}",
            out.content
        );
        assert!(
            out.content.contains(&format!(
                "no_proxy={}",
                ka_sandbox::proxy::NO_PROXY_LOOPBACK
            )),
            "NO_PROXY loopback contract must hold: {}",
            out.content
        );

        // Policy::Off injects nothing: a stripped shell env shows both
        // proxy vars unset in the child
        ctx.sandbox = ka_sandbox::Policy::Off;
        ctx.shell_env.mode = crate::config::ShellEnvMode::None;
        ctx.shell_env.set.remove("HTTPS_PROXY");
        let out = hand
            .execute(&json!({"agent": "sbx", "prompt": "report env"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("proxy=unset no_proxy=unset"),
            "unrestricted policy must inject no proxy env: {}",
            out.content
        );
    }

    /// Registration gate: off when `external_agents` is empty, off in
    /// `--safe-mode`, off on leaf team members, and present in engine
    /// `Event::Inventory` only when configured in normal mode.
    #[tokio::test]
    async fn external_agent_registration_gate_and_engine_inventory() {
        let sample = vec![ExternalAgentConfig {
            name: "codex".to_string(),
            command: "echo".to_string(),
            args: Vec::new(),
            timeout_secs: None,
            description: Some("external reviewer".to_string()),
            allow_permissions: None,
        }];
        assert!(!should_register_external_agents(&[], false, false));
        assert!(!should_register_external_agents(&sample, true, false));
        assert!(!should_register_external_agents(&sample, false, true));
        assert!(should_register_external_agents(&sample, false, false));

        // Real engine spawn with empty external_agents -> NOT registered
        let dir = std::env::temp_dir().join(format!(
            "ka-ext-acp-reg-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let collect_tools = |cfg: crate::Config| async move {
            let mut handle = crate::spawn(cfg);
            drop(handle.commands);
            while let Some(evt) = handle.events.recv().await {
                if let ka_protocol::Event::Inventory { tools, .. } = evt {
                    return tools;
                }
            }
            Vec::new()
        };

        let empty_tools = collect_tools(crate::Config {
            cwd: Some(dir.to_string_lossy().into_owned()),
            ..crate::Config::default()
        })
        .await;
        assert!(
            !empty_tools.iter().any(|t| t == "external_agent"),
            "external_agent must NOT register when external_agents is empty: {empty_tools:?}"
        );

        let configured_tools = collect_tools(crate::Config {
            cwd: Some(dir.to_string_lossy().into_owned()),
            external_agents: sample,
            ..crate::Config::default()
        })
        .await;
        assert!(
            configured_tools.iter().any(|t| t == "external_agent"),
            "external_agent must register when external_agents is configured: {configured_tools:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
