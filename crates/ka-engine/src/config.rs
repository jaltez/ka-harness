//! Layered strict-TOML configuration.
//!
//! Chain (lowest → highest): built-in defaults → user `~/.config/ka/ka.toml`
//! → project `.ka/ka.toml` → environment (`KA_MODEL`, `KA_MODE`) → CLI flags.
//! Every textual layer is parsed strictly: unknown keys are hard errors that
//! carry the TOML position, so typos never silently pass.
//!
//! Optional spend/context guards live under `[guards]` (both default off):
//!
//! ```toml
//! [guards]
//! spend_usd = 2.0   # ask before the session's total cost crosses $2.00
//! context_pct = 90  # ask when the context meter first passes 90%
//! ```
//!
//! On the first crossing per session per guard the engine poses the
//! existing `Event::Ask` flow with `[continue, stop]`; `stop` aborts the
//! current turn cleanly. Each guard latches once per session.

use ka_protocol::{Effort, Mode};
use serde::{Deserialize, Serialize};

/// One permission rule: first matching rule wins at gate time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    /// Tool the rule applies to (`bash`, `read`, ...).
    pub tool: String,
    /// Glob pattern matched against the call's primary argument (bash:
    /// command line; file tools: path; search tools: pattern). `None`
    /// matches every call of the tool.
    #[serde(default)]
    pub pattern: Option<String>,
    /// What to do when it matches.
    pub verdict: Verdict,
    /// Optional ratchet rationale explaining why this rule exists
    /// (e.g. `"2026-11-04: model ran git push --force during rebase"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incident: Option<String>,
    /// Optional model tag/version at which this workaround should be
    /// re-evaluated for removal (e.g. `"anthropic/claude-sonnet-5"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_after_model: Option<String>,
}

impl Rule {
    /// Canonical identifier for local hit-counter metrics (`metrics.jsonl`):
    /// `<tool>:<pattern>` when a pattern is set, else `<tool>:*`.
    pub fn metric_name(&self) -> String {
        match self.pattern.as_deref() {
            Some(pat) => format!("{}:{pat}", self.tool),
            None => format!("{}:*", self.tool),
        }
    }
}

/// One hook: a shell command or an HTTP handler run around tool calls
/// or at turn end. `command` and `url` are mutually exclusive — exactly
/// one must be configured (a config-parse error otherwise).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Hook {
    /// When to run.
    pub event: HookEvent,
    /// Only this tool (None = every tool).
    #[serde(default)]
    pub tool: Option<String>,
    /// Shell command. Tool-call hooks receive the tool name + arguments
    /// on stdin; `stop` hooks receive `{"event": "stop", "stop": "done"
    /// | "aborted" | "error"}`. Exit 2 blocks the call (pre_tool_use)
    /// with stderr as the reason.
    #[serde(default)]
    pub command: String,
    /// Per-hook timeout in seconds (EXT-02). Default
    /// [`DEFAULT_HOOK_TIMEOUT_SECS`]; hard-capped at
    /// [`MAX_HOOK_TIMEOUT_SECS`] (a config-parse error outside 1–600).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Fire-and-forget (EXT-02, `async = true` in TOML): the hook runs
    /// detached, its exit (or failure) surfaces as a transcript note,
    /// and it can never block the turn — exit 2 does not block, stdout
    /// steering is ignored, the result is discarded.
    #[serde(rename = "async", default)]
    pub async_: Option<bool>,
    /// HTTP handler (EXT-02): the same JSON envelope a command hook
    /// receives on stdin is POSTed to this URL; the JSON response body
    /// follows the same exit/steering contract (`decision: "block"`
    /// with `reason` blocks like exit 2, `decision: "allow"`
    /// pre-approves, `mode`/`note`/`updated_input`/`feedback` steer).
    /// A non-2xx status or a network error is a hook failure.
    #[serde(default)]
    pub url: Option<String>,
    /// Optional ratchet rationale explaining why this hook exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incident: Option<String>,
    /// Optional model tag/version at which this hook workaround should be
    /// re-evaluated for removal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_after_model: Option<String>,
}

/// Default per-hook timeout in seconds.
pub const DEFAULT_HOOK_TIMEOUT_SECS: u64 = 10;
/// Hard cap for `timeout_secs` (a chatty hook must not pin a turn for
/// minutes).
pub const MAX_HOOK_TIMEOUT_SECS: u64 = 600;

impl Hook {
    /// The effective timeout: `timeout_secs` when set (the config
    /// validator already bounds it), else the 10 s default.
    pub fn effective_timeout_secs(&self) -> u64 {
        self.timeout_secs
            .unwrap_or(DEFAULT_HOOK_TIMEOUT_SECS)
            .min(MAX_HOOK_TIMEOUT_SECS)
    }

    /// Whether this hook is fire-and-forget.
    pub fn is_async(&self) -> bool {
        self.async_ == Some(true)
    }

    /// Canonical identifier for local hit-counter metrics (`metrics.jsonl`):
    /// `<event>:<tool-or-*>` plus a compact handler hint when non-empty.
    pub fn metric_name(&self) -> String {
        let ev = self.event.wire_name();
        let tool = self.tool.as_deref().unwrap_or("*");
        let target = self
            .url
            .as_deref()
            .filter(|u| !u.trim().is_empty())
            .unwrap_or(self.command.as_str())
            .trim();
        if target.is_empty() {
            format!("{ev}:{tool}")
        } else {
            let short: String = target.chars().take(64).collect();
            format!("{ev}:{tool}:{short}")
        }
    }
}

/// Hook trigger points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HookEvent {
    /// Before a tool executes; exit 2 blocks it.
    PreToolUse,
    /// After a tool finished; exit 2 marks the result an error.
    PostToolUse,
    /// After a turn finishes, any stop kind (`{"event":"stop",
    /// "stop":"done"|"aborted"|"error"}`).
    Stop,
    /// After a turn finishes — same point as `stop`, claude-compat
    /// spelling (`{"event":"turn_end","stop":…}`).
    TurnEnd,
    /// Once when a session (strand) attaches (`{"event":
    /// "session_start","cwd":…}`).
    SessionStart,
    /// Once when the session ends — the engine's command channel closed
    /// (`{"event":"session_end","cwd":…}`).
    SessionEnd,
    /// A user prompt was submitted, before the turn starts
    /// (`{"event":"user_prompt_submit","prompt":…}`).
    UserPromptSubmit,
    /// Before a digest/compaction runs (`{"event":"pre_compact",
    /// "focus":…}`). Only advisory steering; cannot stop the digest.
    PreCompact,
    /// A `delegate` spawn started (EXT-01): `{"event":"subagent_start",
    /// "agent":…,"task":…}`. Advisory.
    SubagentStart,
    /// A delegate run finished (EXT-01): `{"event":"subagent_stop",
    /// "agent":…,"task":…,"status":"finished"|"failed","summary":…}`.
    /// Advisory; cancelled tasks do not fire it.
    SubagentStop,
    /// A `SetModel` is about to apply (EXT-01):
    /// `{"event":"pre_model_switch","from":…,"to":…}`. Advisory; cannot
    /// veto the switch.
    PreModelSwitch,
    /// A `SetModel` applied (EXT-01): `{"event":"post_model_switch",
    /// "from":…,"to":…}`. Advisory.
    PostModelSwitch,
    /// A digest/compaction finished (EXT-01): `{"event":"post_compact",
    /// "tokens_before":…,"tokens_after":…}`. Advisory.
    PostCompact,
    /// A permission ask is about to be posed (EXT-01):
    /// `{"event":"permission_request","tool":…,"argument":…}`. Fires
    /// BEFORE the ask and is advisory only — it can never block,
    /// answer, or replace the ask.
    PermissionRequest,
    /// A permission decision refused a call (EXT-01): a deny-class gate
    /// verdict or the user answering deny on the ask —
    /// `{"event":"permission_denied","tool":…,"reason":…}`. Advisory.
    PermissionDenied,
}

impl HookEvent {
    /// The `"event"` value hooks receive on stdin.
    pub fn wire_name(self) -> &'static str {
        match self {
            HookEvent::PreToolUse => "pre_tool_use",
            HookEvent::PostToolUse => "post_tool_use",
            HookEvent::Stop => "stop",
            HookEvent::TurnEnd => "turn_end",
            HookEvent::SessionStart => "session_start",
            HookEvent::SessionEnd => "session_end",
            HookEvent::UserPromptSubmit => "user_prompt_submit",
            HookEvent::PreCompact => "pre_compact",
            HookEvent::SubagentStart => "subagent_start",
            HookEvent::SubagentStop => "subagent_stop",
            HookEvent::PreModelSwitch => "pre_model_switch",
            HookEvent::PostModelSwitch => "post_model_switch",
            HookEvent::PostCompact => "post_compact",
            HookEvent::PermissionRequest => "permission_request",
            HookEvent::PermissionDenied => "permission_denied",
        }
    }
}

/// Rule verdicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// Run without asking.
    Allow,
    /// Always ask, regardless of mode.
    Ask,
    /// Refuse outright.
    Deny,
}

/// Ask-vs-deny policy for reviewable permission asks
/// (`[permissions] prompt_policy`). The default asks; `deny` refuses
/// every reviewable ask outright (headless serve/CI runs stay
/// unattended without `--dangerously`). Hardstops, protected paths and
/// rule-authored asks are NOT reviewable — they keep their own course.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum PromptPolicy {
    /// Pose reviewable asks to the surface (the default).
    #[default]
    Ask,
    /// Deny every reviewable ask (`prompt policy denies: …`).
    Deny,
}

/// Which clearance tiers the `[guards] auto_review` fast-role reviewer
/// pre-screens (`[guards] auto_review_tier`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum AutoReviewTier {
    /// Only exec-tier asks (the default).
    #[default]
    Exec,
    /// Exec-tier asks plus reviewable write-tier asks.
    #[serde(rename = "exec+write")]
    ExecWrite,
}

/// One named permission profile (`[permissions.profiles.<name>]`):
/// a reusable rule set a `[permissions] profile = "<name>"` activation
/// puts ahead of the global `[[rules]]`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct PermissionProfile {
    /// Rules of this profile (same shape as `[[rules]]`).
    pub rules: Vec<Rule>,
    /// Inherit another profile's rules (resolved through arbitrary
    /// chains at activation; a cycle or unknown name is a config
    /// error). The extending profile's own rules sort FIRST — a child
    /// overrides its parent under first-match-wins.
    pub extends: Option<String>,
}

/// Persistent tool allowlist (`[permissions] allow = [...]` in a ka.toml
/// layer). Listed tools skip the permission ask for the rest of the
/// session; picking "always" on an ask appends here (project layer).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Permissions {
    /// Tool names auto-allowed without asking.
    pub allow: Vec<String>,
    /// Activate a named profile from `profiles` (None = no profile).
    /// Unknown names are a config error at parse time.
    pub profile: Option<String>,
    /// Named rule sets (`[permissions.profiles.<name>]`). The active
    /// profile's rules evaluate BEFORE `[[rules]]` (more specific
    /// first, CFG-03-coherent).
    pub profiles: std::collections::BTreeMap<String, PermissionProfile>,
    /// Ask-vs-deny policy for reviewable asks (default ask).
    pub prompt_policy: Option<PromptPolicy>,
}

/// Spend/context guard thresholds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Guards {
    /// USD total for the session at which the engine asks to continue
    /// (None = disabled).
    pub spend_usd: Option<f64>,
    /// Context-window percentage (1–100) at which the engine asks to
    /// continue (None = disabled).
    pub context_pct: Option<u64>,
    /// Opt-in auto-review of exec-tier permission asks (roadmap 9.4,
    /// default false): the `fast`-role model reviews each ask and
    /// auto-allows only unmistakably safe commands — it can never deny
    /// (anything short of confident falls through to you) and every
    /// auto-allow surfaces as a transcript note. Inert in --safe-mode.
    pub auto_review: Option<bool>,
    /// Which tiers auto_review pre-screens: `"exec"` (default) or
    /// `"exec+write"` (reviewable write-tier asks — the plain
    /// "modify files?" asks — also pass the reviewer, same
    /// auto-allow-only contract).
    pub auto_review_tier: Option<AutoReviewTier>,
    /// Opt-in second opinion on flagged web results (default false):
    /// when true, the `fast`-role model classifies every web result the
    /// always-on deterministic heuristic flagged and its verdict rides
    /// the warning. The heuristic itself is always on; this only arms
    /// the classifier. Inert in --safe-mode.
    pub injection_check: Option<bool>,
}

/// Shell environment policy ([shell]): what environment bash (and
/// monitor-spawned) children inherit from the parent. Default `all` —
/// the full parent environment. The internal `KA_SESSION_*` policy vars
/// always ride the sandboxed command's shell prelude, whatever the mode.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Shell {
    /// `"all"` (default: inherit everything), `"core"` (only the
    /// core shell vars: PATH/HOME/SHELL/TERM/TMPDIR/USER/LOGNAME/LANG)
    /// or `"none"` (inherit no parent vars; the internal `KA_SESSION_*`
    /// policy vars still come from the shell prelude).
    pub env: Option<ShellEnvMode>,
    /// Extra vars to pass through under `"core"`/`"none"` (names, not
    /// values — the parent's value for each name is inherited). Under
    /// `"all"` this is a no-op.
    pub env_keep: Vec<String>,
    /// Vars injected into every child regardless of mode, overriding
    /// inherited values (`env_set = { CARGO_TERM_COLOR = "always" }`).
    pub env_set: std::collections::BTreeMap<String, String>,
    /// Preserve the shell's final working directory and exported
    /// environment variables across consecutive `bash` calls (default
    /// false). Cwd updates are bounded inside the workspace roots.
    pub persistent: Option<bool>,
}

/// `[shell] env` values.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ShellEnvMode {
    /// The child inherits the full parent environment (the default).
    #[default]
    All,
    /// Only the core shell vars (plus `env_keep`/`env_set`).
    Core,
    /// No inherited parent environment (plus `env_keep`/`env_set`);
    /// the always-carried internal `KA_SESSION_*` policy vars still
    /// arrive via the sandboxed command's shell prelude.
    None,
}

/// The vars a `"core"` environment always carries.
pub const CORE_ENV_VARS: &[&str] = &[
    "PATH", "HOME", "SHELL", "TERM", "TMPDIR", "USER", "LOGNAME", "LANG",
];

/// A resolved [shell] environment policy, ready to apply to child
/// processes (bash hand, monitor spawns).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShellEnvPolicy {
    /// Inheritance mode.
    pub mode: ShellEnvMode,
    /// Extra passthrough var names (`env_keep`).
    pub keep: Vec<String>,
    /// Injected vars (`env_set`), applied last so they win.
    pub set: std::collections::BTreeMap<String, String>,
    /// Preserve final cwd + exported env across consecutive bash calls.
    pub persistent: bool,
}

impl ShellEnvPolicy {
    /// Apply to a tokio child command (bash hand).
    pub fn apply_to(&self, cmd: &mut tokio::process::Command) {
        match self.mode {
            ShellEnvMode::All => {}
            ShellEnvMode::Core => {
                cmd.env_clear();
                for name in CORE_ENV_VARS {
                    if let Some(v) = std::env::var_os(name) {
                        cmd.env(name, v);
                    }
                }
            }
            ShellEnvMode::None => {
                cmd.env_clear();
            }
        }
        if self.mode != ShellEnvMode::All {
            for name in &self.keep {
                if let Some(v) = std::env::var_os(name) {
                    cmd.env(name, v);
                }
            }
        }
        for (k, v) in &self.set {
            cmd.env(k, v);
        }
    }

    /// Apply to a std child command (monitor spawns).
    pub fn apply_to_std(&self, cmd: &mut std::process::Command) {
        match self.mode {
            ShellEnvMode::All => {}
            ShellEnvMode::Core => {
                cmd.env_clear();
                for name in CORE_ENV_VARS {
                    if let Some(v) = std::env::var_os(name) {
                        cmd.env(name, v);
                    }
                }
            }
            ShellEnvMode::None => {
                cmd.env_clear();
            }
        }
        if self.mode != ShellEnvMode::All {
            for name in &self.keep {
                if let Some(v) = std::env::var_os(name) {
                    cmd.env(name, v);
                }
            }
        }
        for (k, v) in &self.set {
            cmd.env(k, v);
        }
    }
}

/// Git automation settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Git {
    /// After each completed engine turn (stop = done), stage the whole
    /// worktree — untracked files and anything you staged yourself
    /// included (`git add -A`) — and commit it as `ka: <first prompt
    /// line>`. Off by default.
    pub auto_commit: Option<bool>,
    /// GIT-03: with `auto_commit` on, generate the commit subject with
    /// this role instead of echoing the first prompt line. Either a
    /// `[roles]` name (`default`, `fast`, or any `[roles.extra]`
    /// entry — bare or `@`-prefixed) or a literal model selector. A
    /// role that fails or does not resolve falls back silently to the
    /// first prompt line.
    pub commit_role: Option<String>,
    /// GIT-03: lines appended under the auto-commit subject (e.g. the
    /// provenance trailer `"Assisted-by: ka"`). Empty lines are
    /// dropped; the subject stays untouched.
    pub trailers: Vec<String>,
}

/// Code-mode script budget ([code]; TOOL-04). The `code` hand runs one
/// JavaScript script per invocation in a fresh embedded QuickJS runtime;
/// these are its two hard limits. Both are opt-in keys with defaults in
/// code (`DEFAULT_CODE_TIMEOUT_MS` / `DEFAULT_CODE_MEMORY_MB`); a value
/// of 0 is refused at parse-validate time (`timeout_ms` 0 would abort
/// every script instantly; `memory_mb` 0 is QuickJS "unlimited").
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Code {
    /// Wall-clock budget for one script run, milliseconds (default
    /// 10000). The runtime interrupt handler aborts execution when it
    /// passes; a hung tool binding is cut off by the same deadline.
    pub timeout_ms: Option<u64>,
    /// QuickJS heap cap for one script run, megabytes (default 16).
    /// Exceeding it surfaces as an out-of-memory error to the model.
    pub memory_mb: Option<u32>,
    /// Opt-in interactive ask-bubbling: when true, ask-tier calls inside a
    /// running `code` script suspend and prompt the user (Allow once / Deny)
    /// instead of failing closed with a denial string. Default false.
    pub interactive_asks: Option<bool>,
}

/// Default wall-clock budget for one `code` script run (milliseconds).
pub const DEFAULT_CODE_TIMEOUT_MS: u64 = 10_000;
/// Default QuickJS heap cap for one `code` script run (megabytes).
pub const DEFAULT_CODE_MEMORY_MB: u32 = 16;

/// Default timeout in seconds for one opt-in external ACP agent turn (120 s).
pub const DEFAULT_EXTERNAL_AGENT_TIMEOUT_SECS: u64 = 120;
/// Hard cap for `[[external_agents]] timeout_secs` (3600 s).
pub const MAX_EXTERNAL_AGENT_TIMEOUT_SECS: u64 = 3600;

/// One opt-in external ACP coding agent (`[[external_agents]]` in `ka.toml`).
///
/// Enables cross-vendor delegation over stdio ACP JSON-RPC 2.0 via the
/// `external_agent` hand (`Clearance::Exec`). Strictly off in `--safe-mode`
/// and never registered when `external_agents` is empty.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExternalAgentConfig {
    /// Logical agent name addressed as `external_agent(agent="<name>", ...)`.
    pub name: String,
    /// Executable command or path speaking ACP JSON-RPC 2.0 over stdio.
    pub command: String,
    /// Arguments passed to the executable (e.g. `["acp"]`).
    #[serde(default)]
    pub args: Vec<String>,
    /// Per-turn wall-clock timeout in seconds (default 120, max 3600).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Optional model-facing description of this external agent's strengths.
    #[serde(default)]
    pub description: Option<String>,
    /// Explicitly allow `allow_once` replies to `session/request_permission`
    /// requests from this agent (default `false` — unexpected permission
    /// requests are auto-denied fail-closed).
    #[serde(default)]
    pub allow_permissions: Option<bool>,
}

impl ExternalAgentConfig {
    /// Effective per-turn timeout (default 120 s, clamped to 1..=3600 s).
    pub fn effective_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_secs(
            self.timeout_secs
                .unwrap_or(DEFAULT_EXTERNAL_AGENT_TIMEOUT_SECS)
                .clamp(1, MAX_EXTERNAL_AGENT_TIMEOUT_SECS),
        )
    }

    /// Whether unexpected `session/request_permission` requests may be
    /// approved (`allow_once`); defaults to `false` (fail-closed deny).
    pub fn permissions_allowed(&self) -> bool {
        self.allow_permissions.unwrap_or(false)
    }
}

/// Delegate & team settings ([delegate]; EXT-12). The `delegate` hand
/// itself needs no config; this table currently carries only the agent
/// teams cap.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Delegate {
    /// EXT-12 agent teams: the maximum number of live team members one
    /// session may hold (default 8). A spawn over the cap refuses; `0`
    /// disables teams outright — `team_spawn` refuses with an
    /// informative error (the hand still registers, safe mode aside).
    /// Members are persistent child sessions (own strands, named
    /// `<parent-stem>/team/<name>`) the parent drives multi-turn via
    /// `team_send`.
    pub team_max: Option<u32>,
}

impl Delegate {
    /// The effective live-member cap (`[delegate] team_max`; default
    /// 8, `0` = teams disabled).
    pub fn effective_team_max(&self) -> u32 {
        self.team_max
            .unwrap_or(crate::hands::teams::TEAM_MAX_DEFAULT)
    }
}

impl Code {
    /// The effective per-run timeout (config value or the default).
    pub fn effective_timeout_ms(&self) -> u64 {
        self.timeout_ms.unwrap_or(DEFAULT_CODE_TIMEOUT_MS)
    }

    /// The effective per-run memory cap (config value or the default).
    pub fn effective_memory_mb(&self) -> u32 {
        self.memory_mb.unwrap_or(DEFAULT_CODE_MEMORY_MB)
    }
}

/// Role → model-selector mappings.
///
/// EXT-11 TOML shape: the two built-in names stay flat
/// (`[roles] default = "…"`, `fast = "…"`); every *additional* role
/// lives in an explicit sub-table — `[roles.extra]` with
/// `review = "vendor/model@high"`. An explicit table (rather than
/// `#[serde(flatten)]`) keeps typo rejection intact: an unknown key
/// directly under `[roles]` is a hard config error, while
/// `roles.extra.<anything>` is a role. Session side: `--model @review`
/// and `SetModel "@review"` resolve through this table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Roles {
    /// Selector for the default (main) model.
    pub default: Option<String>,
    /// Selector for the fast (cheap) role.
    pub fast: Option<String>,
    /// Named roles (the `[roles.extra]` map, keyed by role name),
    /// resolved by `@<name>` selectors.
    #[serde(default)]
    pub extra: std::collections::BTreeMap<String, String>,
}

impl Roles {
    /// Resolve an `@<role>` selector to its configured selector.
    /// `@default`/`@fast` read the built-ins; any other name reads
    /// [`Roles::extra`]. Unknown roles resolve to `None` (callers fall
    /// back to the literal selector, the pre-EXT-11 behavior).
    pub fn resolve(&self, selector: &str) -> Option<&str> {
        let name = selector.strip_prefix('@')?;
        if name.is_empty() {
            return None;
        }
        match name {
            "default" => self.default.as_deref(),
            "fast" => self.fast.as_deref(),
            other => self.extra.get(other).map(String::as_str),
        }
    }
}

/// EXT-11 router strategy for `[virtual_models.<name>]`.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum RouterStrategy {
    /// Each turn takes the next selector in `models`, wrapping around.
    #[default]
    RoundRobin,
    /// Each turn starts at `models[0]`; a provider/auth/network failure
    /// hops to the next entry (the built-in fallback chain, capped at
    /// 2 hops per turn like `[fallback]`).
    Failover,
}

/// EXT-11 virtual model (`[virtual_models.<name>]`): a named router
/// over several selectors. Addressed as `virtual/<name>` (or
/// `@virtual/<name>`) from `--model`, `SetModel`, or a role mapping;
/// the concrete model is picked per turn by
/// [`VirtualModel::strategy`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct VirtualModel {
    /// Member selectors (`vendor/model[@effort]`), in try-order.
    pub models: Vec<String>,
    /// [`RouterStrategy::RoundRobin`] (the default) or
    /// [`RouterStrategy::Failover`].
    pub strategy: Option<RouterStrategy>,
}

impl VirtualModel {
    /// The effective strategy (default round-robin).
    pub fn effective_strategy(&self) -> RouterStrategy {
        self.strategy.unwrap_or_default()
    }
}

/// Per-tool settings (`[tools]` in a ka.toml layer).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Tools {
    /// Maximum number of concurrent tool executions per turn step
    /// (`None` = unbounded in `standard`/`minimal`, defaults to `1` in
    /// `local` posture; `0` = explicit unbounded override).
    pub max_parallel: Option<usize>,
    /// Bash tool settings.
    pub bash: BashTools,
    /// Read tool settings.
    pub read: ReadTools,
    /// Web tool settings.
    pub web: WebTools,
    /// MCP tool settings.
    pub mcp: McpTools,
    /// Structural AST tool settings (`[tools.ast]`).
    pub ast: AstTools,
}

/// AST hand tuning (`[tools.ast]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct AstTools {
    /// Explicit ast-grep binary name or path (None = auto-detect `ast-grep`
    /// then `sg` on PATH).
    pub binary: Option<String>,
}

/// `[tools.mcp] discovery`: how server tools reach the model.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum McpDiscovery {
    /// Every server tool becomes its own hand in context (the default in
    /// `standard` posture).
    #[default]
    Eager,
    /// One `mcp_call` hand stands in for all of them — the model lists
    /// a server's tools on demand. Prefer lazy when servers expose many
    /// tools.
    Lazy,
    /// Zero-schema CLI mode (default in `minimal` posture): no MCP hands
    /// are registered and servers are not spawned at startup; the prompt
    /// names the configured servers so the model queries and calls them
    /// through `ka mcp tools` / `ka mcp call` via `bash`.
    Cli,
}

/// MCP tool tuning (`[tools.mcp]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct McpTools {
    /// `"eager"` (default in `standard`), `"lazy"`, or `"cli"` (default
    /// in `minimal`); see [`McpDiscovery`].
    pub discovery: Option<McpDiscovery>,
}

/// Read tool tuning (`[tools.read]`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields, default)]
pub struct ReadTools {
    /// Image size cap in MB for the read hand (None = 5; 0 = unlimited).
    pub max_image_mb: Option<u32>,
    /// Emit 2-char content hashes (`42:a7\t...`) on text reads so the
    /// `edit` hand can anchor line ranges without re-emitting verbatim
    /// context (None = true).
    pub line_hashes: Option<bool>,
}

/// Web tool tuning (`[tools.web]`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields, default)]
pub struct WebTools {
    /// Allow fetching private/loopback addresses (None = false).
    pub allow_private_hosts: Option<bool>,
}

/// Bash tool tuning (`[tools.bash]`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields, default)]
pub struct BashTools {
    /// Auto-background a bash command still running after this many
    /// milliseconds: it keeps running, the model gets a normal result
    /// pointing at the `jobs` tool. None = the default (30000); 0 = never
    /// background.
    pub background_after_ms: Option<u64>,
    /// Compact verbose output of passing bash commands using embedded
    /// `output_filters.toml` profiles (None = true). Full redacted raw
    /// output is parked in `spill://` whenever filtered; pass `raw = true`
    /// on an individual `bash` tool call to bypass on demand.
    pub output_filter: Option<bool>,
}

/// Multi-root workspace settings (`[workspace]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Workspace {
    /// Additional authorized workspace roots (`--add-dir` adds to this).
    /// Relative entries resolve against the session cwd.
    pub extra_dirs: Vec<String>,
}

/// Worktree hand settings (`[worktree]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Worktree {
    /// Base reference for a new hand worktree: `"head"` (current HEAD,
    /// default) or `"fresh"` (the repository's default branch, preferring
    /// `origin/HEAD`/`origin/main`/`main`/`master`).
    pub base_ref: Option<WorktreeBaseRef>,
}

/// `[worktree] base_ref` vocabulary.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum WorktreeBaseRef {
    /// Start the worktree from the current HEAD.
    #[default]
    Head,
    /// Start the worktree from a fresh default-branch ref when available.
    Fresh,
}

/// Default image size cap for the read hand (5 MB).
pub const DEFAULT_MAX_IMAGE_MB: u32 = 5;

/// Default bash auto-background threshold (30s).
pub const DEFAULT_BACKGROUND_AFTER_MS: u64 = 30_000;

/// Self-update settings ([update]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Update {
    /// GitHub repo (`owner/name`) releases are fetched from.
    pub repo: Option<String>,
    /// Whether the TUI checks for a newer release on startup
    /// (rate-limited to one network hit per 24 h; never installs —
    /// `ka update` stays the only install path).
    pub check: Option<UpdateCheck>,
}

/// `[update] check`: the startup availability check.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum UpdateCheck {
    /// Check on TUI startup (the default).
    #[default]
    Startup,
    /// Never check.
    Off,
}

impl Update {
    /// The effective startup-check policy (default: on).
    pub fn effective_check(&self) -> UpdateCheck {
        self.check.unwrap_or_default()
    }
}

/// One web-search provider (`[[search]]`; entries form a fallback
/// chain — the first entry that fails (no key, network error, parse
/// error) falls through to the next). Layered arrays keep the more
/// specific layer's entries first, so a project `[[search]]` is tried
/// before the user's.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct SearchProvider {
    /// `tavily` | `brave` | `bing` (keyed) | `duckduckgo` | `searxng`
    /// (keyless).
    pub provider: String,
    /// Env var holding the API key. Required for tavily/brave/bing;
    /// ignored by the keyless duckduckgo/searxng backends.
    pub api_key_env: Option<String>,
    /// API base override (fixture tests, proxies). REQUIRED for
    /// `searxng`: the instance URL to query. A private or loopback
    /// target is honored only when `local_base_ok` is set.
    pub base_url: Option<String>,
    /// Optional `[[search.sites]]` entries: each appends `site:<site>`
    /// to this provider's queries.
    pub sites: Vec<SearchSite>,
    /// Whether `base_url` may point at a private or loopback host (a
    /// local SearXNG instance, a fixture). Provenance, never
    /// configuration: only [`Config::parse_user_layer`] sets it — TOML
    /// cannot (the key is unknown there) — so a project layer, i.e.
    /// repo content, never aims `web_search` at loopback or link-local
    /// addresses. Not serialized, and not part of equality.
    #[serde(skip)]
    #[schemars(skip)]
    pub local_base_ok: bool,
}

impl PartialEq for SearchProvider {
    /// Equality over the configured fields only: the same entry is the
    /// same entry whichever layer each copy came from, so layer merges
    /// and tests comparing configs never see the provenance flag.
    fn eq(&self, other: &Self) -> bool {
        self.provider == other.provider
            && self.api_key_env == other.api_key_env
            && self.base_url == other.base_url
            && self.sites == other.sites
    }
}

/// One `[[search.sites]]` entry. v1 handlers are site-scoping only —
/// no per-site scraping logic.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct SearchSite {
    /// Host to scope to (`docs.rs` → `site:docs.rs` in the query).
    pub site: String,
    /// Handler id. Only `auto` (plain site-scoping) exists in v1;
    /// anything else is a per-provider search error.
    pub handler: Option<String>,
}

/// Image generation (`[generate_image]`). GATED: the `generate_image`
/// hand registers only when `provider` names a supported provider AND
/// its API key resolves (`api_key_env` override, else the provider's
/// default env ladder) — an unkeyed config keeps the tool hidden.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct GenerateImage {
    /// `gemini` | `openai` | `grok`. Absent = the hand stays unregistered.
    pub provider: Option<String>,
    /// Env var holding the API key. Defaults per provider:
    /// gemini → `GEMINI_API_KEY`; openai → `OPENAI_API_KEY`;
    /// grok → `GROK_API_KEY`, falling back to `XAI_API_KEY`.
    pub api_key_env: Option<String>,
    /// Model id. Defaults per provider (see
    /// `ImageProvider::default_model`).
    pub model: Option<String>,
    /// Where generated images are saved. Default `<cwd>/.ka/images`.
    pub output_dir: Option<String>,
    /// API base override (fixture tests, proxies).
    pub base_url: Option<String>,
}

/// Sandbox policy ([sandbox]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Sandbox {
    /// `"off"` (default) or `"fs"`.
    pub mode: Option<String>,
    /// Extra writable directories on top of the default allowlist
    /// (cwd, /tmp, XDG state/cache). An "always" answer on a
    /// sandbox-expansion ask appends the granted write paths here
    /// (project layer).
    pub allow_write: Vec<String>,
    /// PERM-03: domains bash children may reach through the loopback
    /// network proxy. `*.example.com` / `example.com` both match the
    /// domain and its subdomains; IP literals must be listed verbatim.
    /// Non-empty ⇒ children get `HTTP_PROXY`/`HTTPS_PROXY`/`NO_PROXY`
    /// injected (filtering = the child uses the proxy; curl/wget/git
    /// respect it). bwrap keeps the child in an unshared network
    /// namespace and reaches the proxy through a sandbox-internal bridge
    /// — raw sockets, UDP and `curl --noproxy '*'` have nowhere to go;
    /// landlock scopes raw TCP to the proxy port on kernels that can
    /// (Linux ≥ 6.7; older kernels refuse a domain-scoped policy) and
    /// never covers UDP; firejail and seatbelt honor the proxy variables
    /// only as far as their network stance allows.
    pub net_allow_domains: Vec<String>,
    /// PERM-03: denied domains — they win over `net_allow_domains`.
    pub net_deny_domains: Vec<String>,
    /// Protect the workspace's git plumbing — `.git/hooks`, `config`,
    /// `info`, `config.worktree`, worktree pointer files and their git
    /// dirs, submodule git dirs, and the same for ancestor repositories
    /// inside a writable root — from writes inside the sandbox via
    /// read-only overlays (`None` = `true`). Git's `GIT_DIR` /
    /// `GIT_CONFIG_*`-style environment overrides are stripped from
    /// sandboxed children while this is on.
    pub protect_git_internals: Option<bool>,
}

/// `[tui] mouse`: terminal mouse handling.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum MouseMode {
    /// SGR button reporting (the default): wheel scrolls, bottom-strip
    /// buttons are clickable, ⇧drag still selects. Alt+M toggles at
    /// runtime.
    #[default]
    Capture,
    /// No capture at all: plain drag selects and pastes with the
    /// terminal's own bindings, the wheel scrolls via alternate-scroll.
    /// kitty has no alternate-scroll — keep `capture` there.
    Native,
}

/// `[tui] image_preview`: how the TUI shows an attached image inline.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum ImagePreviewMode {
    /// Detect the terminal's graphics protocol from its environment:
    /// kitty graphics (kitty, ghostty, WezTerm, Konsole), iTerm2
    /// `OSC 1337` inline images (iTerm2, mintty), or sixel (foot,
    /// mlterm, yaft, BlackBox). An unknown terminal previews nothing:
    /// the attachment stays the `[Image #N]` chip (the default).
    #[default]
    Auto,
    /// Force the kitty graphics protocol.
    Kitty,
    /// Force the iTerm2 inline-image protocol (`OSC 1337`).
    Iterm2,
    /// Force sixel.
    Sixel,
    /// Never draw inline previews.
    Off,
}

/// TUI appearance and notifications ([tui]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Tui {
    /// Title glyph for the transcript window (default ◆).
    pub header_glyph: Option<String>,
    /// Theme name: `.ka/themes/<name>.toml` (project, trust-gated) or
    /// `~/.config/ka/themes/<name>.toml` (user), TOML with `color` and
    /// `symbols` tables over the palette tokens. `essence-dark` (the
    /// default; `default` is its alias) and `essence-light` are built
    /// in. Unknown = the built-in palette. `/theme` switches live.
    /// `"auto"` follows the terminal background: `essence-light` on a
    /// light terminal, `essence-dark` on a dark one. It asks the
    /// terminal (`OSC 11`) right after the first frame and falls back
    /// to `COLORFGBG`; an unset theme reads `COLORFGBG` alone, at zero
    /// startup cost. `/theme auto` re-detects live.
    pub theme: Option<String>,
    /// Inline image previews: `"auto"` (the default) picks the
    /// terminal's graphics protocol from its environment — kitty
    /// graphics (kitty, ghostty, WezTerm, Konsole), iTerm2 `OSC 1337`
    /// (iTerm2, mintty), or sixel (foot, mlterm, yaft, BlackBox) — and
    /// an unknown terminal previews nothing. `"kitty"`, `"iterm2"` and
    /// `"sixel"` force one; `"off"` disables previews. Previews draw
    /// when an image is staged (`/image <path>`, `/clip`) and for
    /// `/image preview [N]`; never under `/plain`.
    pub image_preview: Option<ImagePreviewMode>,
    /// Set the terminal title (tab/window label) to
    /// `ka · <session title>` and update it as the session state
    /// changes. None = true; `false` keeps your title untouched.
    pub title: Option<bool>,
    /// Emit OSC 7577 terminal session-resume sequences so terminals that
    /// support it can restore the active `ka --session <id>` on restart.
    /// None = true; `false` disables emission.
    pub osc_resume: Option<bool>,
    /// Status-line segments in draw order. Recognized ids: `model`,
    /// `mode`, `session`, `effort`, `context`, `cost`, `tokens`,
    /// `cache`, `toggles`, `update`, `diff`. None = the built-in order;
    /// unknown ids are a hard config error.
    pub status_line: Option<Vec<String>>,
    /// Which events notify: subset of `turn_finished` | `ask`
    /// (default: both — exactly today's bell/notify behavior).
    pub notify_on: Option<Vec<String>>,
    /// Only notify when the terminal is unfocused (focus reporting via
    /// CSI u / DECSET 1004, where the terminal supports it). None =
    /// false (always notify, like today).
    pub notify_unfocused: Option<bool>,
    /// Ring the terminal bell when a turn finishes or a permission ask
    /// appears (None = true; terminals mute bells by user choice).
    pub bell: Option<bool>,
    /// Command run when a turn finishes, JSON on stdin:
    /// `{"event":"turn_finished","stop":"done"}`. Example:
    /// `notify-send ka "turn done"`.
    pub notify: Option<String>,
    /// Mouse mode: `"capture"` (default) — SGR button reporting, so
    /// the wheel scrolls, the bottom-strip buttons are clickable and
    /// ⇧drag still selects; or `"native"` — no capture at all, plain
    /// drag selects and pastes with the terminal's own bindings and
    /// the wheel scrolls via alternate-scroll. Alt+M toggles at
    /// runtime either way. kitty has no alternate-scroll — keep
    /// `"capture"` there for the wheel.
    pub mouse: Option<MouseMode>,
    /// Report this agent's state (`idle`/`working`/`blocked`), resume
    /// command, and exit to the Herdr pane hosting it (opt-in; requires
    /// `HERDR_ENV=1` and its pane variables, so it is inert outside
    /// Herdr). Default off.
    pub herdr: Option<bool>,
    /// Auto-dock the live side-by-side `/diff` pane beside the transcript
    /// on wide terminals (`>= 120` cols) whenever the session has changed
    /// files. Default `false`.
    #[serde(default)]
    pub diff_dock: Option<bool>,
    /// Soft diff-churn warning threshold (`added + removed` lines). When
    /// cumulative session edits cross it, highlights the status-line
    /// `diff` badge in warning color and shows a one-time notice.
    #[serde(default)]
    pub diff_budget_lines: Option<usize>,
}

impl Sandbox {
    /// Convert to the sandbox crate's policy config.
    pub fn to_policy_config(&self) -> ka_sandbox::SandboxConfig {
        ka_sandbox::SandboxConfig {
            mode: self.mode.clone(),
            allow_write: self.allow_write.clone(),
            net_allow_domains: self.net_allow_domains.clone(),
            net_deny_domains: self.net_deny_domains.clone(),
            protect_git_internals: self.protect_git_internals,
        }
    }
}

/// Language-server diagnostics ([lsp]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Lsp {
    /// Enable diagnostics feedback (default false).
    pub enable: Option<bool>,
    /// language name → server command (stdio). Only configured
    /// languages spawn, e.g. { rust = "rust-analyzer", python =
    /// "pyright-langserver --stdio", typescript =
    /// "typescript-language-server --stdio" }.
    pub commands: Option<std::collections::BTreeMap<String, String>>,
    /// Act through the server, not just read: adds the `lsp_rename` and
    /// `lsp_actions` hands (Write tier). Default false.
    pub write_through: Option<bool>,
}

/// Prompt assembly ([prompt]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct PromptSettings {
    /// A file whose text replaces ka's built-in identity sentence in
    /// the system prompt (free-form instructions; re-read every turn,
    /// capped at 8 KiB). Ignored in safe mode. Precedence over
    /// `identity_inline`.
    pub identity_file: Option<String>,
    /// Inline text replacing ka's built-in identity sentence, for
    /// setups that keep instructions in the config (capped at 8 KiB,
    /// same as `identity_file`). Used when no `identity_file` is
    /// configured (or it is unreadable); otherwise the built-in
    /// identity applies. Ignored in safe mode.
    pub identity_inline: Option<String>,
}

/// Model pins ([[model_pins]]): a per-directory model override. The
/// FIRST pin whose `path` glob matches the session cwd wins and
/// overwrites the effective `model`; when nothing matches the
/// configured model stands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ModelPin {
    /// Glob matched against the session working directory — the full
    /// path, or any `/`-boundary suffix of it (`projects/ka/*` matches
    /// `/home/me/projects/ka/sub`). `*` spans path separators, like
    /// everywhere else in ka.
    pub path: String,
    /// Model selector (`vendor/model[@effort]`) applied when the glob
    /// matches.
    pub model: String,
}

/// Strand persistence policy ([history]).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields, default)]
pub struct History {
    /// Whether the session persists at all: `"all"` (default) keeps
    /// the normal record-by-record strand file; `"none"` = the session
    /// leaves no persistent trace — nothing is written for the
    /// strand's lifetime, resume/digest persistence included.
    pub persistence: Option<HistoryPersistence>,
    /// Byte ceiling for the strand: once the persisted strand exceeds
    /// it, persistence stops for the rest of the session (the session
    /// keeps working in memory). `None` = unlimited.
    pub max_bytes: Option<u64>,
}

/// `[history] persistence` values.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum HistoryPersistence {
    /// Persist every record as usual (the default).
    #[default]
    All,
    /// The session leaves no persistent trace: the strand is kept in
    /// memory only.
    None,
}

/// DAP debugging probe ([debug]): off by default — spawning debug
/// adapters is the same trust class as stdio MCP. Inert in --safe-mode.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Debug {
    /// Enable the `debug` hand (default false).
    pub enable: Option<bool>,
    /// Adapter overrides: name → stdio launch command, merged over the
    /// embedded catalog. Example: { codelldb = "/opt/codelldb/adapter" }.
    pub adapters: Option<std::collections::BTreeMap<String, String>>,
}

/// Post-edit verification ([verify]): the aider auto-lint/auto-test
/// loop. Lint commands run per edited file; the test command runs once
/// after a turn that edited files — a non-zero exit feeds the output
/// back to the model for one automatic fix round before surfacing.
/// Adaptive effort & stall-escalation routing (`[routing]`).
/// Pure data-over-code: lets sessions run local/cheap models by default and
/// automatically escalate to a stronger model on doom-loops or repeated verify
/// failures, returning automatically once tests pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Routing {
    /// Reasoning effort for read-only / research turns (`Mode::Readonly`).
    pub explore_effort: Option<Effort>,
    /// Reasoning effort for standard implementation turns.
    pub edit_effort: Option<Effort>,
    /// Reasoning effort for verify-fix / retry / escalated debugging turns.
    pub debug_effort: Option<Effort>,
    /// Automatic stall escalation policy (`[routing.escalate]`).
    pub escalate: RoutingEscalate,
}

/// Automatic escalation policy (`[routing.escalate]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct RoutingEscalate {
    /// Model selector (`vendor/model[@effort]`) or `@role` to escalate to.
    pub to: Option<String>,
    /// Trigger list: `"doom_loop"` and/or `"verify_fail_streak:<N>"` (N >= 1).
    pub on: Vec<String>,
    /// When to drop back to the base model: `"verify_pass"` (default),
    /// `"turn_end"`, or `"never"`.
    pub return_on: Option<String>,
    /// Maximum escalations per session (default 3; 0 disables escalation).
    pub max_escalations: Option<u32>,
}

/// Allowed values for `[routing.escalate] return_on`.
pub const ROUTING_RETURN_MODES: [&str; 3] = ["verify_pass", "turn_end", "never"];

impl Routing {
    /// Whether `doom_loop` is enabled as an escalation trigger.
    pub fn doom_loop_enabled(&self) -> bool {
        self.escalate.on.iter().any(|t| t == "doom_loop")
    }

    /// Verify failure streak threshold (`verify_fail_streak:<N>`), if configured.
    pub fn verify_fail_threshold(&self) -> Option<u32> {
        self.escalate.on.iter().find_map(|t| {
            t.strip_prefix("verify_fail_streak:")
                .and_then(|n| n.parse::<u32>().ok())
                .filter(|&n| n >= 1)
        })
    }

    /// Return policy: `"verify_pass"` (default), `"turn_end"`, or `"never"`.
    pub fn effective_return_on(&self) -> &str {
        self.escalate.return_on.as_deref().unwrap_or("verify_pass")
    }

    /// Max escalations allowed per session (default 3).
    pub fn effective_max_escalations(&self) -> u32 {
        self.escalate.max_escalations.unwrap_or(3)
    }
}

/// Default retry cap for `[verify] max_honesty_retries`.
pub const DEFAULT_VERIFY_MAX_HONESTY_RETRIES: u32 = 1;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Verify {
    /// Test command (run in cwd, 15-minute cap). Examples: `cargo test`,
    /// `npm test`.
    pub test: Option<String>,
    /// Lint rules — first matching rule runs per edited file.
    pub lints: Vec<LintRule>,
    /// Deterministic done-claim honesty guard: when `true`, a turn that
    /// mutated files cannot settle as done unless the latest passing
    /// verification ran *after* the latest mutation (bounded by
    /// `max_honesty_retries`). Default `false`.
    #[serde(default)]
    pub require_fresh_pass: Option<bool>,
    /// Maximum honesty-guard follow-up turns per user prompt when
    /// `require_fresh_pass` is enabled (default `1`; `0` disables retries).
    #[serde(default)]
    pub max_honesty_retries: Option<u32>,
}

impl Verify {
    /// Effective `require_fresh_pass` setting (default `false`).
    pub fn effective_require_fresh_pass(&self) -> bool {
        self.require_fresh_pass.unwrap_or(false)
    }

    /// Effective `max_honesty_retries` cap (default `1`).
    pub fn effective_max_honesty_retries(&self) -> u32 {
        self.max_honesty_retries
            .unwrap_or(DEFAULT_VERIFY_MAX_HONESTY_RETRIES)
    }
}

/// Spec-contract gate settings (`[spec]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Spec {
    /// Path to a task contract file (`.toml` or `.md`), resolved relative to
    /// the session working directory when relative.
    pub contract: Option<String>,
}

/// One lint rule ([[verify.lints]]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LintRule {
    /// Glob matched against the edited file's relative path and its
    /// basename (`*.rs` matches `src/a.rs`).
    pub pattern: String,
    /// Command to run. `{file}` is substituted with the edited path;
    /// without the placeholder the path is appended. Examples:
    /// `rustfmt --check {file}`, `cargo fmt --check {file}`.
    pub command: String,
}

/// Auto-poke persistence ([pokes]). Most agent failures are early
/// exits, not wrong answers: when a turn settles while the model's own
/// todo list still has pending or in-progress items, the harness
/// continues the work itself with a bounded auto-continuation round.
/// Pokes stop on non-Done stops (aborts, errors — wire retries have
/// already run), in plan mode, and when the open set stops moving.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Pokes {
    /// Maximum auto-poke rounds per user prompt (0 disables; unset
    /// layers keep the lower layer — default 3, 0 under
    /// `posture = "minimal"`).
    pub max: Option<u32>,
}

/// Context-window policy ([context]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Context {
    /// Auto-promote to a bigger-context sibling on overflow
    /// (None = default true; false opts out).
    pub promote: Option<bool>,
    /// CTX-12: auto-compact trigger as a percent of the context window —
    /// the digest fires once the meter reaches it (1–100). `None` keeps
    /// the reserve-based default: digest when the free space drops below
    /// max(15% of the window, 16k tokens). Settable live for the session
    /// through the protocol's `SetAutoCompact` command.
    pub autocompact_pct: Option<u64>,
    /// CTX-07: minutes of surface inactivity after which the idle task
    /// runs (recap + optional compaction). `None` (default) disables the
    /// idle task entirely.
    pub idle_minutes: Option<u64>,
    /// CTX-07: minimum idle minutes before the idle recap fires. `None`
    /// inherits `idle_minutes` (the recap fires on the first idle tick
    /// past the idle threshold). Ignored when `idle_minutes` is unset.
    pub recap_minutes: Option<u64>,
    /// CTX-07: idle compaction threshold, as a percent of the context
    /// window — while idle past `idle_minutes`, the digest also fires
    /// when the meter reaches this. `None` disables idle compaction.
    pub idle_compact_pct: Option<u64>,
    /// CTX-08: run a one-shot repository prewalk on the first prompt
    /// of a fresh strand — a cheap bounded walk (depth 2, 200 entries)
    /// plus a fast-role brief (≤5 bullets) injected into the context
    /// before the first turn. `None`/false = off; `--prewalk` wins
    /// over the file value (the integrator overlays it).
    pub prewalk: Option<bool>,
    /// MODEL-05: cache warming in the idle tick. `"off"` (default)
    /// never touches the provider cache; `"idle"` re-sends the current
    /// history with `max_tokens = 1` while the surface is quiet — new
    /// turns since the last warm and a last-turn cost ≥ $0.05 gate it —
    /// refreshing the provider cache TTL without emitting any turn
    /// events. Only fires when the active dialect's `cache` is not
    /// `off`.
    pub cache_warming: Option<String>,
    /// Append a one-line resource meter (`[ka] step N | ctx ...`) to
    /// the latest tool result and to follow-up turns so the model sees
    /// its own context consumption, cache hit rate, cost, and elapsed
    /// time. An overlay on outgoing requests only: nothing is persisted
    /// into the strand. Default false (`true` in the `minimal` posture).
    pub model_meter: Option<bool>,
    /// Expose the append-only `context` hand so the model can inspect,
    /// shorten, or drop stale messages from its own working memory
    /// (recorded as `Record::ContextEdit` in the strand, with automatic
    /// rollback if the provider rejects the edited history).
    /// Default false (`true` in the `minimal` posture).
    pub model_edit: Option<bool>,
    /// Prompt-cache firewall: keep the system prompt byte-stable across
    /// turns by moving volatile workspace state (dirty files, branch) to
    /// an ephemeral trailing turn envelope, and track the cached prefix
    /// watermark in `context(action="inspect")` and `model_meter`.
    /// Default true.
    pub cache_firewall: Option<bool>,
    /// Hard prompt-budget ceiling (tokens) on the active context window.
    /// Caps the effective window used for auto-compaction, reserve
    /// calculations, context-guard percentages, and `model_meter` so
    /// large-window models (e.g. 1M) compact cleanly at a deterministic
    /// budget instead of paying quadratic input-token burn. Must be
    /// `>= MIN_ACTIVE_TOKENS` (4096) when set; `None` uses the model's
    /// full context window.
    #[serde(default)]
    pub max_active_tokens: Option<u32>,
}

/// Minimum allowed `[context] max_active_tokens` ceiling.
pub const MIN_ACTIVE_TOKENS: u32 = 4096;

impl Context {
    /// Compute the effective context ceiling (tokens) given a model's
    /// native context window.
    ///
    /// Returns `model_window.min(cap)` when `max_active_tokens = Some(cap)`
    /// and `model_window > 0`, `cap` when `model_window == 0`, or
    /// `model_window` when uncapped.
    pub fn effective_context_ceiling(&self, model_window: u32) -> u32 {
        apply_context_ceiling(model_window, self.max_active_tokens)
    }
}

/// Apply an optional `[context] max_active_tokens` ceiling to a model's
/// native context window.
pub(crate) fn apply_context_ceiling(model_window: u32, max_active_tokens: Option<u32>) -> u32 {
    match max_active_tokens {
        Some(cap) if model_window > 0 => model_window.min(cap),
        Some(cap) => cap,
        None => model_window,
    }
}

/// The cache-warming modes [`Context::cache_warming`] accepts.
pub const CACHE_WARMING_MODES: [&str; 2] = ["off", "idle"];

/// Fallback model chain ([fallback]). When a turn fails on the active
/// model with a provider/auth error after retries are exhausted, the
/// engine re-dispatches the same messages on the next entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Fallback {
    /// Fallback selectors (`vendor/model[@effort]`) in try-order; at
    /// most 2 hops are taken per turn.
    pub models: Vec<String>,
}

/// `[snapshots] mode`: undo snapshot backend.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum SnapshotMode {
    /// Per-file pre-mutation snapshots on `edit`/`write` (default).
    #[default]
    Files,
    /// Whole-working-directory per-turn snapshots in a private git store
    /// borrowing `.git/objects` via `objects/info/alternates` (never writes
    /// to the project's `.git/`), taken asynchronously before tools run so
    /// `/undo` also reverts changes made by `bash`.
    Git,
}

/// Undo snapshot settings (`[snapshots]`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields, default)]
pub struct SnapshotsConfig {
    /// `"files"` (default) or `"git"`; see [`SnapshotMode`].
    pub mode: Option<SnapshotMode>,
}

/// Default probability threshold at or above which `[classifier]` escalates
/// a reviewable call to human `ask` (`soft_deny`).
pub const DEFAULT_CLASSIFIER_SOFT_DENY_THRESHOLD: f64 = 0.45;
/// Default probability threshold at or above which `[classifier]` blocks a
/// reviewable call (`hard_deny`).
pub const DEFAULT_CLASSIFIER_HARD_DENY_THRESHOLD: f64 = 0.85;
/// Default bounded latency cap per `[classifier]` invocation in milliseconds.
pub const DEFAULT_CLASSIFIER_TIMEOUT_MS: u64 = 5_000;
/// Supported opt-in domains under `[classifier] domains`.
pub const CLASSIFIER_DOMAINS: [&str; 3] = ["clearance", "injection", "skill_route"];

/// Calibrated decision-model layer (`[classifier]`): supports `allow` /
/// `soft_deny` (ask user with reason) / `hard_deny` (block) thresholds across
/// opt-in domains (`"clearance"`, `"injection"`, `"skill_route"`).
///
/// Deterministic hardstops, protected paths, and explicit `[[rules]]` always
/// run first and cannot be overridden by the classifier. On timeout or parse
/// error, the layer fails closed to `soft_deny` (human ask), never `allow`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct ClassifierConfig {
    /// Model selector (`vendor/model[@effort]`) or `@<role>` alias (defaults
    /// to `@fast` / `[roles] fast`).
    pub model: Option<String>,
    /// Risk threshold in `0.0..=1.0` at or above which calls escalate to
    /// `soft_deny` / ask (default `0.45`).
    pub soft_deny_threshold: Option<f64>,
    /// Risk threshold in `0.0..=1.0` at or above which calls block with
    /// `hard_deny` (default `0.85`; must be `>= soft_deny_threshold`).
    pub hard_deny_threshold: Option<f64>,
    /// Opt-in active domains (`"clearance"`, `"injection"`, `"skill_route"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domains: Vec<String>,
    /// Bounded latency cap per classification call in milliseconds (default
    /// `5000`; timeout fails closed to `soft_deny`).
    pub timeout_ms: Option<u64>,
}

impl ClassifierConfig {
    /// Effective `soft_deny` threshold (default `0.45`).
    pub fn effective_soft_deny_threshold(&self) -> f64 {
        self.soft_deny_threshold
            .unwrap_or(DEFAULT_CLASSIFIER_SOFT_DENY_THRESHOLD)
    }

    /// Effective `hard_deny` threshold (default `0.85`).
    pub fn effective_hard_deny_threshold(&self) -> f64 {
        self.hard_deny_threshold
            .unwrap_or(DEFAULT_CLASSIFIER_HARD_DENY_THRESHOLD)
    }

    /// Effective bounded timeout in milliseconds (default `5000`).
    pub fn effective_timeout_ms(&self) -> u64 {
        self.timeout_ms.unwrap_or(DEFAULT_CLASSIFIER_TIMEOUT_MS)
    }

    /// Effective bounded timeout as a [`std::time::Duration`].
    pub fn effective_timeout(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.effective_timeout_ms())
    }

    /// Whether `domain` is enabled in `[classifier] domains`.
    pub fn domain_enabled(&self, domain: &str) -> bool {
        self.domains.iter().any(|d| d == domain)
    }
}

/// Default OpenTelemetry `service.name` resource attribute (`[telemetry]`).
pub const DEFAULT_TELEMETRY_SERVICE_NAME: &str = "ka-harness";

/// Opt-in OpenTelemetry `gen_ai` telemetry export (`[telemetry]`).
///
/// Off by default: when both `otlp_endpoint` and `file` are `None` (and
/// `OTEL_EXPORTER_OTLP_ENDPOINT` is unset), the harness allocates no exporter
/// and makes zero steady-state network requests. Privacy-first: prompt text,
/// assistant replies, and tool arguments/outputs are stripped unless
/// `include_content = true`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct TelemetryConfig {
    /// OTLP/HTTP JSON trace endpoint (e.g.
    /// `"http://127.0.0.1:4318/v1/traces"`). Off by default.
    pub otlp_endpoint: Option<String>,
    /// Optional HTTP headers sent with OTLP trace exports as `(name, value)`
    /// pairs; values support `!env:VAR` substitution or literal strings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub otlp_headers: Vec<(String, String)>,
    /// Optional local OTLP JSONL sink path for offline / CI trace capture
    /// with zero network traffic.
    pub file: Option<std::path::PathBuf>,
    /// OpenTelemetry `service.name` resource attribute (default `"ka-harness"`).
    pub service_name: Option<String>,
    /// Export prompt, assistant response, and tool arg/output contents
    /// (default `false` — metadata, tokens, cost, and timing only).
    pub include_content: Option<bool>,
}

impl TelemetryConfig {
    /// Effective `service.name` resource attribute (default `"ka-harness"`).
    pub fn effective_service_name(&self) -> &str {
        self.service_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(DEFAULT_TELEMETRY_SERVICE_NAME)
    }

    /// Whether prompt/tool content export is opted in (default `false`).
    pub fn effective_include_content(&self) -> bool {
        self.include_content.unwrap_or(false)
    }
}

/// Local-only harness hit-counter settings (`[metrics]`).
///
/// Strictly local append-only `<KA_DATA_DIR>/metrics.jsonl`, ZERO network:
/// records which rules, hooks, and skills fire so `ka doctor --decay` can
/// flag unused or expired harness scaffolding.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(deny_unknown_fields, default)]
pub struct MetricsConfig {
    /// Append local hit-counter events to `<KA_DATA_DIR>/metrics.jsonl`
    /// (default `true`; strictly local, zero network).
    pub local_log: Option<bool>,
}

impl MetricsConfig {
    /// Whether local hit-counter logging is enabled (default `true`).
    pub fn effective_local_log(&self) -> bool {
        self.local_log.unwrap_or(true)
    }
}

/// Runtime feature toggles ([features]). The same spec grammar as the
/// `--disable`/`--enable` CLI flags and the `/features` command.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Features {
    /// Specs to disable at startup: `agents`, `skills`, `mcp`, `hooks`,
    /// `web`, `lsp`, `debug`, or one item as `mcp:<server>`,
    /// `skill:<name>`, `tool:<hand>`, `agent:<name>`. Unknown specs are
    /// a hard startup error.
    pub disable: Vec<String>,
    /// Positive allowlist of hands: when set (non-empty), ONLY these
    /// hands are offered — everything else is invisible to the model
    /// and rejected by name at call time (fail-closed, like
    /// `disable`). Entries are hand names (`read`, `bash`,
    /// `github__create_issue`) or a whole server as `mcp:<server>`
    /// (admits that server's tools and the lazy `mcp_call` front
    /// hand). `disable` wins over `allow`.
    pub allow: Vec<String>,
}

/// Harness scaffolding posture (`posture` in `ka.toml` or `--posture`).
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum Posture {
    /// Full scaffolding (the default): all built-in hands, todo prompt
    /// discipline, preemptive auto-digest, and auto-pokes.
    #[default]
    Standard,
    /// Lean posture for frontier models: core hands only
    /// (`MINIMAL_CORE_HANDS`; `mcp` hands join when discovery is
    /// explicitly `eager` or `lazy`), model-facing meter, append-only
    /// model context editing, overflow-only compaction, zero auto-pokes,
    /// and CLI-mode MCP discovery. Any explicitly set config field still
    /// overrides the posture default. An explicit `[features] allow`
    /// REPLACES the core list (it is not additive); an explicitly empty
    /// `allow = []` is treated as unset, so the core list stands. Other
    /// tiers stay hidden even when enabled (LSP, debug, web): name their
    /// hands in `[features] allow` to use them under `minimal`.
    Minimal,
    /// Small-context survival posture tuned for 8B–32B open-weight local
    /// models (Ollama, llama.cpp, LM Studio, vLLM): ultra-lean core hands
    /// (`LOCAL_CORE_HANDS`; `mcp` hands join when discovery is explicitly
    /// `eager` or `lazy`), ultra-compact system prompt (<800 tokens),
    /// serial tool execution (`max_parallel = 1`), bash output filtering,
    /// prompt-cache firewall, tighter 75% auto-compaction threshold,
    /// model-facing resource meter, zero auto-pokes, and CLI-mode MCP
    /// discovery. Any explicitly set config field still overrides the
    /// posture default.
    Local,
}

/// Default positive hand allowlist under `posture = "minimal"` when
/// `[features] allow` is left empty. `jobs` is core by necessity: `bash`
/// promotes any command still running after `background_after_ms` to a
/// job and answers "poll with jobs". `code_map` is a cheap read-only
/// repository map hand and stays available alongside the core coding set.
pub const MINIMAL_CORE_HANDS: [&str; 9] = [
    "read", "edit", "write", "bash", "glob", "grep", "code_map", "jobs", "context",
];

/// Default positive hand allowlist under `posture = "local"` when
/// `[features] allow` is left empty: the essential coding hands plus
/// `jobs` (bash auto-background polling) and `code_map` (cheap read-only
/// repo map), keeping schemas lean so 8B–32B local models do not waste
/// context or misfire on complex meta-tools.
pub const LOCAL_CORE_HANDS: [&str; 8] = [
    "read", "edit", "write", "bash", "glob", "grep", "jobs", "code_map",
];

/// Default `[context] autocompact_pct` threshold under `posture = "local"`.
pub const LOCAL_AUTOCOMPACT_PCT: u64 = 75;

/// Engine configuration. All fields optional at the data level; resolution
/// order is applied by [`Config::overlay`] consumers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Config {
    /// Default model selector (`vendor/model[@effort]`).
    pub model: Option<String>,
    /// Harness scaffolding posture (`standard` | `minimal` | `local`).
    pub posture: Option<Posture>,
    /// Default reasoning effort.
    pub effort: Option<Effort>,
    /// MODEL-03: `service_tier` hint passed through verbatim to
    /// providers that carry the field (anthropic_messages,
    /// openai_chat, openai_responses requests include it only when
    /// set; ka fixes no values). `None` = the field stays absent.
    pub service_tier: Option<String>,
    /// Permission mode: `ask` | `accept_edits` | `allow` | `readonly` |
    /// `dont_ask` (defaults to allow when absent everywhere; the
    /// pre-v0.5 names `guarded`/`free`/`plan` still parse as aliases).
    /// `dont_ask` refuses every ask-class action instead of prompting
    /// (hardstops keep asking).
    pub mode: Option<Mode>,
    /// Role mappings.
    pub roles: Roles,
    /// EXT-11 model routers ([virtual_models.<name>]): selector
    /// `virtual/<name>` picks a member per turn (round-robin or
    /// failover).
    #[serde(default)]
    pub virtual_models: std::collections::BTreeMap<String, VirtualModel>,
    /// Maximum tool-execution steps per prompt before forcing a text reply.
    #[serde(default)]
    pub max_steps: Option<u32>,
    /// Working directory override (default: process cwd).
    #[serde(default)]
    pub cwd: Option<String>,
    /// Permission rules, evaluated first-match-wins before mode logic.
    #[serde(default)]
    pub rules: Vec<Rule>,
    /// Tool-call hooks (exit-2 block contract).
    #[serde(default)]
    pub hooks: Vec<Hook>,
    /// MCP servers (stdio): tools appear as `<name>__<tool>` hands.
    #[serde(default)]
    pub mcp: Vec<crate::mcp::McpServerConfig>,
    /// Persistent tool allowlist ([permissions] allow).
    #[serde(default)]
    pub permissions: Permissions,
    /// Spend/context guard thresholds ([guards]; both default off).
    #[serde(default)]
    pub guards: Guards,
    /// Fallback model chain ([fallback]).
    #[serde(default)]
    pub fallback: Fallback,
    /// Self-update settings ([update]).
    #[serde(default)]
    pub update: Update,
    /// Context-window policy ([context]).
    #[serde(default)]
    pub context: Context,
    /// Web-search provider fallback chain ([[search]]; entries tried in
    /// order, first success wins; `[[search.sites]]` scopes queries).
    #[serde(default)]
    pub search: Vec<SearchProvider>,
    /// Image generation ([generate_image]; gated on provider + key).
    #[serde(default)]
    pub generate_image: GenerateImage,
    /// Sandbox policy ([sandbox]).
    #[serde(default)]
    pub sandbox: Sandbox,
    /// Auto-poke persistence ([pokes]; default max 3, 0 disables).
    #[serde(default)]
    pub pokes: Pokes,
    /// Language-server diagnostics ([lsp]).
    #[serde(default)]
    pub lsp: Lsp,
    /// DAP debugging probe ([debug]).
    #[serde(default)]
    pub debug: Debug,
    /// TUI appearance ([tui]).
    #[serde(default)]
    pub tui: Tui,
    /// Per-tool settings ([tools]).
    #[serde(default)]
    pub tools: Tools,
    /// Shell environment policy ([shell]).
    #[serde(default)]
    pub shell: Shell,
    /// Multi-root workspace policy ([workspace]).
    #[serde(default)]
    pub workspace: Workspace,
    /// Worktree hand settings ([worktree]).
    #[serde(default)]
    pub worktree: Worktree,
    /// Git automation ([git]).
    #[serde(default)]
    pub git: Git,
    /// Delegate & team settings ([delegate]; the EXT-12 teams cap).
    #[serde(default)]
    pub delegate: Delegate,
    /// Code-mode script budget ([code]; the `code` hand, TOOL-04).
    #[serde(default)]
    pub code: Code,
    /// Post-edit verification ([verify]).
    #[serde(default)]
    pub verify: Verify,
    /// Spec-contract gate ([spec]).
    #[serde(default)]
    pub spec: Spec,
    /// Adaptive effort shaping & stall-escalation routing ([routing]).
    #[serde(default)]
    pub routing: Routing,
    /// Runtime feature toggles ([features]).
    #[serde(default)]
    pub features: Features,
    /// Undo snapshot settings ([snapshots]).
    #[serde(default)]
    pub snapshots: SnapshotsConfig,
    /// Prompt assembly ([prompt]).
    #[serde(default)]
    pub prompt: PromptSettings,
    /// Key remapping ([keybindings]): action id → key chord
    /// (`\"session.new\" = \"ctrl+n\"` — quote action ids that carry dots,
    /// TOML dotted-key syntax otherwise applies). Chords are lowercase modifier
    /// chains (`ctrl`, `alt`, `shift`, `super`) plus a key name
    /// (`letters`, `f1`…, `enter`, `esc`, `tab`, …) joined by `+`.
    /// Values are validated at startup: unknown action ids or chords
    /// are a hard config error.
    #[serde(default)]
    pub keybindings: Option<std::collections::BTreeMap<String, String>>,
    /// Strand persistence policy ([history]).
    #[serde(default)]
    pub history: History,
    /// Model pins ([[model_pins]]): the first pin whose `path` glob
    /// matches the session cwd overwrites `model`.
    #[serde(default)]
    pub model_pins: Vec<ModelPin>,
    /// Additional instruction filenames conventions search per
    /// directory when it carries no `AGENTS.md` (after the built-in
    /// `CLAUDE.md` fallback), e.g. `["CONTEXT.md", ".cursorrules"]`.
    #[serde(default)]
    pub project_doc_fallback_filenames: Vec<String>,
    /// Opt-in OpenTelemetry `gen_ai` trace exporter (`[telemetry]`).
    #[serde(default)]
    pub telemetry: TelemetryConfig,
    /// Calibrated decision-model layer (`[classifier]`).
    #[serde(default)]
    pub classifier: ClassifierConfig,
    /// Local-only harness hit-counter settings (`[metrics]`).
    #[serde(default)]
    pub metrics: MetricsConfig,
    /// Opt-in external ACP coding agents (`[[external_agents]]`), exposed via
    /// the `external_agent` hand (strictly off in `--safe-mode`).
    #[serde(default)]
    pub external_agents: Vec<ExternalAgentConfig>,
}

impl Config {
    /// Parse one strict TOML layer. `origin` names the source in errors.
    pub fn parse_layer(text: &str, origin: &str) -> Result<Self, ConfigError> {
        let layer: Self = toml::from_str(text).map_err(|e| ConfigError::Parse {
            origin: origin.to_string(),
            message: e.to_string(),
        })?;
        layer.validate().map_err(|message| ConfigError::Parse {
            origin: origin.to_string(),
            message,
        })?;
        Ok(layer)
    }

    /// [`Self::parse_layer`] for a layer the user authored by hand —
    /// the user config layer, a profile, an explicit `--config` file:
    /// its `[[search]]` entries may point `base_url` at a private or
    /// loopback host ([`SearchProvider::local_base_ok`]). A project
    /// layer is repo content and goes through [`Self::parse_layer`].
    pub fn parse_user_layer(text: &str, origin: &str) -> Result<Self, ConfigError> {
        let mut layer = Self::parse_layer(text, origin)?;
        for provider in &mut layer.search {
            provider.local_base_ok = true;
        }
        Ok(layer)
    }

    /// Cross-field value validation for keys whose VALUES must be from
    /// a known set but whose shape is a plain list of strings
    /// (strict-TOML covers the keys; this covers the vocabulary).
    fn validate(&self) -> Result<(), String> {
        const STATUS_SEGMENTS: &[&str] = &[
            "model", "mode", "session", "effort", "context", "cost", "tokens", "cache", "toggles",
            "update", "diff",
        ];
        if let Some(segments) = &self.tui.status_line {
            for segment in segments {
                if !STATUS_SEGMENTS.contains(&segment.as_str()) {
                    return Err(format!(
                        "[tui] status_line: unknown segment {segment:?} (expected one of: {})",
                        STATUS_SEGMENTS.join(", ")
                    ));
                }
            }
        }
        const NOTIFY_EVENTS: &[&str] = &["turn_finished", "ask"];
        if let Some(events) = &self.tui.notify_on {
            for event in events {
                if !NOTIFY_EVENTS.contains(&event.as_str()) {
                    return Err(format!(
                        "[tui] notify_on: unknown event {event:?} (expected one of: {})",
                        NOTIFY_EVENTS.join(", ")
                    ));
                }
            }
        }
        // [permissions] profile graph: unknown extends names and
        // cycles are config errors (strict-TOML philosophy extends to
        // the profile graph, not just the keys), active or not; the
        // activation name itself must exist
        for (name, profile) in &self.permissions.profiles {
            if let Some(parent) = &profile.extends {
                if !self.permissions.profiles.contains_key(parent) {
                    return Err(format!(
                        "[permissions] profiles.{name}: extends unknown profile {parent:?}"
                    ));
                }
            }
        }
        for name in self.permissions.profiles.keys() {
            let mut visited = vec![name.clone()];
            let mut cursor = name.clone();
            while let Some(parent) = self
                .permissions
                .profiles
                .get(&cursor)
                .and_then(|p| p.extends.clone())
            {
                if visited.contains(&parent) {
                    return Err(format!(
                        "[permissions] profiles: extends cycle {} -> {parent}",
                        visited.join(" -> ")
                    ));
                }
                visited.push(parent.clone());
                cursor = parent;
            }
        }
        if let Some(active) = &self.permissions.profile {
            if !self.permissions.profiles.contains_key(active) {
                return Err(format!(
                    "[permissions] profile: unknown profile {active:?} (defined: {})",
                    self.permissions
                        .profiles
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        // [[hooks]] EXT-02: command/url are mutually exclusive (exactly
        // one handler per hook) and timeout_secs stays in 1..=600
        for hook in &self.hooks {
            let event = hook.event.wire_name();
            match (hook.command.trim().is_empty(), hook.url.is_some()) {
                (true, false) => {
                    return Err(format!(
                        "[[hooks]] {event}: one of command or url is required"
                    ));
                }
                (false, true) => {
                    return Err(format!(
                        "[[hooks]] {event}: set either command or url, not both"
                    ));
                }
                _ => {}
            }
            if let Some(secs) = hook.timeout_secs {
                if secs == 0 || secs > crate::config::MAX_HOOK_TIMEOUT_SECS {
                    return Err(format!(
                        "[[hooks]] {event}: timeout_secs {secs} is out of range \
                         (1-{})",
                        crate::config::MAX_HOOK_TIMEOUT_SECS
                    ));
                }
            }
        }
        // [code]: both limits must be positive — 0 ms aborts every
        // script instantly and 0 MB is QuickJS "unlimited" (fail-closed
        // config culture: the dangerous reading is the rejected one)
        if self.code.timeout_ms.is_some_and(|t| t == 0) {
            return Err("[code] timeout_ms must be >= 1 (0 would abort every \
                        script instantly)"
                .to_string());
        }
        if self.code.memory_mb.is_some_and(|m| m == 0) {
            return Err("[code] memory_mb must be >= 1 (0 means unlimited for \
                        the QuickJS heap)"
                .to_string());
        }
        // [virtual_models] EXT-11: each router needs at least one
        // member selector, and members must parse as selectors so a
        // typo fails at startup, not mid-turn
        for (name, router) in &self.virtual_models {
            if router.models.is_empty() {
                return Err(format!(
                    "[virtual_models.{name}]: at least one entry in models is required"
                ));
            }
            for selector in &router.models {
                if ka_dialect::parse_selector(selector).is_err() {
                    return Err(format!(
                        "[virtual_models.{name}]: models entry {selector:?} is not a \
                         model selector (vendor/model[@effort])"
                    ));
                }
            }
        }
        // [context] cache_warming (MODEL-05): the mode is a closed set
        // ("off" default | "idle") — a typo'd mode must not silently
        // disable warming
        if let Some(mode) = &self.context.cache_warming {
            if !crate::config::CACHE_WARMING_MODES.contains(&mode.as_str()) {
                return Err(format!(
                    "[context] cache_warming: unknown mode {mode:?} (expected one of: {})",
                    crate::config::CACHE_WARMING_MODES.join(", ")
                ));
            }
        }
        // [context] max_active_tokens: enforce >= 4096 when set (0 or
        // tiny ceilings prevent normal turns and compaction reserves).
        if let Some(cap) = self.context.max_active_tokens {
            if cap < MIN_ACTIVE_TOKENS {
                return Err(format!(
                    "[context] max_active_tokens must be >= {MIN_ACTIVE_TOKENS} (got {cap})"
                ));
            }
        }
        // [context] percent thresholds are window percentages: 1..=100.
        for (name, value) in [
            ("autocompact_pct", self.context.autocompact_pct),
            ("idle_compact_pct", self.context.idle_compact_pct),
        ] {
            if let Some(pct) = value {
                if !(1..=100).contains(&pct) {
                    return Err(format!(
                        "[context] {name} must be within 1..=100 (got {pct})"
                    ));
                }
            }
        }
        if let Some(pct) = self.guards.context_pct {
            if !(1..=100).contains(&pct) {
                return Err(format!(
                    "[guards] context_pct must be within 1..=100 (got {pct})"
                ));
            }
        }
        if let Some(spend) = self.guards.spend_usd {
            if !spend.is_finite() || spend < 0.0 {
                return Err(format!(
                    "[guards] spend_usd must be finite and >= 0.0 (got {spend})"
                ));
            }
        }
        // [routing.escalate]: validate trigger names and return_on strictly
        for trigger in &self.routing.escalate.on {
            let ok = trigger == "doom_loop"
                || trigger
                    .strip_prefix("verify_fail_streak:")
                    .and_then(|n| n.parse::<u32>().ok())
                    .is_some_and(|n| n >= 1);
            if !ok {
                return Err(format!(
                    "[routing.escalate] on: unknown trigger {trigger:?} \
                     (expected \"doom_loop\" or \"verify_fail_streak:<N>\" with N >= 1)"
                ));
            }
        }
        if let Some(ret) = &self.routing.escalate.return_on {
            if !ROUTING_RETURN_MODES.contains(&ret.as_str()) {
                return Err(format!(
                    "[routing.escalate] return_on: unknown value {ret:?} (expected one of: {})",
                    ROUTING_RETURN_MODES.join(", ")
                ));
            }
        }
        // [telemetry]: validate OTLP URL scheme and header syntax strictly
        if let Some(ep) = &self.telemetry.otlp_endpoint {
            let trimmed = ep.trim();
            if !trimmed.is_empty()
                && !trimmed.starts_with("http://")
                && !trimmed.starts_with("https://")
            {
                return Err(format!(
                    "[telemetry] otlp_endpoint: expected http:// or https:// URL, got {ep:?}"
                ));
            }
        }
        for (name, value) in &self.telemetry.otlp_headers {
            if name.trim().is_empty()
                || name.contains('\r')
                || name.contains('\n')
                || name.contains(':')
            {
                return Err(format!(
                    "[telemetry] otlp_headers: invalid header name {name:?}"
                ));
            }
            if value.contains('\r') || value.contains('\n') {
                return Err(format!(
                    "[telemetry] otlp_headers: header {name:?} value must not contain newlines"
                ));
            }
        }
        // [classifier]: validate calibrated thresholds, ordering, timeout, and domains strictly
        if let Some(soft) = self.classifier.soft_deny_threshold {
            if !soft.is_finite() || !(0.0..=1.0).contains(&soft) {
                return Err(format!(
                    "[classifier] soft_deny_threshold must be within 0.0..=1.0, got {soft}"
                ));
            }
        }
        if let Some(hard) = self.classifier.hard_deny_threshold {
            if !hard.is_finite() || !(0.0..=1.0).contains(&hard) {
                return Err(format!(
                    "[classifier] hard_deny_threshold must be within 0.0..=1.0, got {hard}"
                ));
            }
        }
        let eff_soft = self.classifier.effective_soft_deny_threshold();
        let eff_hard = self.classifier.effective_hard_deny_threshold();
        if eff_hard < eff_soft {
            return Err(format!(
                "[classifier] hard_deny_threshold ({eff_hard}) must be >= \
                 soft_deny_threshold ({eff_soft})"
            ));
        }
        if self.classifier.timeout_ms.is_some_and(|t| t == 0) {
            return Err("[classifier] timeout_ms must be >= 1".to_string());
        }
        for domain in &self.classifier.domains {
            if !CLASSIFIER_DOMAINS.contains(&domain.as_str()) {
                return Err(format!(
                    "[classifier] domains: unknown domain {domain:?} (expected one of: {})",
                    CLASSIFIER_DOMAINS.join(", ")
                ));
            }
        }
        // [[external_agents]]: require non-empty name & command, and bounded timeout
        for agent in &self.external_agents {
            if agent.name.trim().is_empty() {
                return Err("[[external_agents]]: name must not be empty".to_string());
            }
            if agent.command.trim().is_empty() {
                return Err(format!(
                    "[[external_agents]] {}: command must not be empty",
                    agent.name
                ));
            }
            if let Some(secs) = agent.timeout_secs {
                if secs == 0 || secs > MAX_EXTERNAL_AGENT_TIMEOUT_SECS {
                    return Err(format!(
                        "[[external_agents]] {}: timeout_secs {secs} is out of range (1-{MAX_EXTERNAL_AGENT_TIMEOUT_SECS})",
                        agent.name
                    ));
                }
            }
        }
        Ok(())
    }

    /// Apply `other` on top of `self`: set fields win, unset fields keep.
    pub fn overlay(&mut self, other: Config) {
        if other.model.is_some() {
            self.model = other.model;
        }
        if other.posture.is_some() {
            self.posture = other.posture;
        }
        if other.effort.is_some() {
            self.effort = other.effort;
        }
        if other.service_tier.is_some() {
            self.service_tier = other.service_tier;
        }
        if other.mode.is_some() {
            self.mode = other.mode;
        }
        if other.context.cache_warming.is_some() {
            self.context.cache_warming = other.context.cache_warming;
        }
        if other.context.cache_firewall.is_some() {
            self.context.cache_firewall = other.context.cache_firewall;
        }
        if other.routing.explore_effort.is_some() {
            self.routing.explore_effort = other.routing.explore_effort;
        }
        if other.routing.edit_effort.is_some() {
            self.routing.edit_effort = other.routing.edit_effort;
        }
        if other.routing.debug_effort.is_some() {
            self.routing.debug_effort = other.routing.debug_effort;
        }
        if other.routing.escalate.to.is_some() {
            self.routing.escalate.to = other.routing.escalate.to;
        }
        if !other.routing.escalate.on.is_empty() {
            self.routing.escalate.on = other.routing.escalate.on;
        }
        if other.routing.escalate.return_on.is_some() {
            self.routing.escalate.return_on = other.routing.escalate.return_on;
        }
        if other.routing.escalate.max_escalations.is_some() {
            self.routing.escalate.max_escalations = other.routing.escalate.max_escalations;
        }
        if other.roles.default.is_some() {
            self.roles.default = other.roles.default;
        }
        if other.roles.fast.is_some() {
            self.roles.fast = other.roles.fast;
        }
        if !other.roles.extra.is_empty() {
            // named roles merge by name; the upper layer wins
            for (name, selector) in other.roles.extra {
                self.roles.extra.insert(name, selector);
            }
        }
        if !other.virtual_models.is_empty() {
            // routers merge by name; the upper layer wins
            for (name, router) in other.virtual_models {
                self.virtual_models.insert(name, router);
            }
        }
        if other.max_steps.is_some() {
            self.max_steps = other.max_steps;
        }
        if other.cwd.is_some() {
            self.cwd = other.cwd;
        }
        if !other.rules.is_empty() {
            // arrays merge across layers (CFG-03): the more specific
            // layer's rules sort FIRST — ka evaluates first-match-wins,
            // so a project deny beats a user allow
            let mut merged = other.rules;
            merged.append(&mut self.rules);
            self.rules = merged;
        }
        if !other.permissions.allow.is_empty() {
            Self::merge_dedupe(&mut self.permissions.allow, &other.permissions.allow);
        }
        if other.permissions.profile.is_some() {
            self.permissions.profile = other.permissions.profile;
        }
        if !other.permissions.profiles.is_empty() {
            // union by name; the upper layer wins a name collision
            let mut merged = other.permissions.profiles;
            for (name, profile) in std::mem::take(&mut self.permissions.profiles) {
                merged.entry(name).or_insert(profile);
            }
            self.permissions.profiles = merged;
        }
        if other.permissions.prompt_policy.is_some() {
            self.permissions.prompt_policy = other.permissions.prompt_policy;
        }
        if other.guards.context_pct.is_some() {
            self.guards.context_pct = other.guards.context_pct;
        }
        if !other.mcp.is_empty() {
            // union by name; the upper layer wins a name collision
            let names: Vec<&str> = other.mcp.iter().map(|m| m.name.as_str()).collect();
            let lower = self
                .mcp
                .drain(..)
                .filter(|m| !names.contains(&m.name.as_str()))
                .collect::<Vec<_>>();
            let mut merged = other.mcp;
            merged.extend(lower);
            self.mcp = merged;
        }
        if other.tools.max_parallel.is_some() {
            self.tools.max_parallel = other.tools.max_parallel;
        }
        if other.tools.bash.background_after_ms.is_some() {
            self.tools.bash.background_after_ms = other.tools.bash.background_after_ms;
        }
        if other.tools.bash.output_filter.is_some() {
            self.tools.bash.output_filter = other.tools.bash.output_filter;
        }
        if other.tools.read.max_image_mb.is_some() {
            self.tools.read.max_image_mb = other.tools.read.max_image_mb;
        }
        if other.tools.read.line_hashes.is_some() {
            self.tools.read.line_hashes = other.tools.read.line_hashes;
        }
        if !other.fallback.models.is_empty() {
            // try-order is priority order: the more specific layer first
            let mut merged = other.fallback.models.clone();
            Self::merge_dedupe(&mut merged, &self.fallback.models);
            self.fallback.models = merged;
        }
        if other.update.repo.is_some() {
            self.update.repo = other.update.repo;
        }
        if other.update.check.is_some() {
            self.update.check = other.update.check;
        }
        if other.context.promote.is_some() {
            self.context.promote = other.context.promote;
        }
        if other.context.autocompact_pct.is_some() {
            self.context.autocompact_pct = other.context.autocompact_pct;
        }
        if other.context.idle_minutes.is_some() {
            self.context.idle_minutes = other.context.idle_minutes;
        }
        if other.context.recap_minutes.is_some() {
            self.context.recap_minutes = other.context.recap_minutes;
        }
        if other.context.idle_compact_pct.is_some() {
            self.context.idle_compact_pct = other.context.idle_compact_pct;
        }
        if other.context.prewalk.is_some() {
            self.context.prewalk = other.context.prewalk;
        }
        if other.context.model_meter.is_some() {
            self.context.model_meter = other.context.model_meter;
        }
        if other.context.model_edit.is_some() {
            self.context.model_edit = other.context.model_edit;
        }
        if other.context.max_active_tokens.is_some() {
            self.context.max_active_tokens = other.context.max_active_tokens;
        }
        if !other.hooks.is_empty() {
            self.hooks.extend(other.hooks);
        }
        if other.git.auto_commit.is_some() {
            self.git.auto_commit = other.git.auto_commit;
        }
        if other.git.commit_role.is_some() {
            self.git.commit_role = other.git.commit_role.clone();
        }
        if !other.git.trailers.is_empty() {
            self.git.trailers = other.git.trailers.clone();
        }
        if other.delegate.team_max.is_some() {
            self.delegate.team_max = other.delegate.team_max;
        }
        if other.code.timeout_ms.is_some() {
            self.code.timeout_ms = other.code.timeout_ms;
        }
        if other.code.memory_mb.is_some() {
            self.code.memory_mb = other.code.memory_mb;
        }
        if other.code.interactive_asks.is_some() {
            self.code.interactive_asks = other.code.interactive_asks;
        }
        if other.lsp.enable.is_some() {
            self.lsp.enable = other.lsp.enable;
        }
        if let Some(commands) = other.lsp.commands {
            if !commands.is_empty() {
                let base = self.lsp.commands.get_or_insert_with(Default::default);
                for (name, command) in commands {
                    base.insert(name, command);
                }
            }
        }
        if other.lsp.write_through.is_some() {
            self.lsp.write_through = other.lsp.write_through;
        }
        if other.debug.enable.is_some() {
            self.debug.enable = other.debug.enable;
        }
        if let Some(adapters) = other.debug.adapters {
            if !adapters.is_empty() {
                let base = self.debug.adapters.get_or_insert_with(Default::default);
                for (name, command) in adapters {
                    base.insert(name, command);
                }
            }
        }
        if other.sandbox.mode.is_some() {
            self.sandbox.mode = other.sandbox.mode;
        }
        if !other.sandbox.allow_write.is_empty() {
            Self::merge_dedupe(&mut self.sandbox.allow_write, &other.sandbox.allow_write);
        }
        if !other.sandbox.net_allow_domains.is_empty() {
            Self::merge_dedupe(
                &mut self.sandbox.net_allow_domains,
                &other.sandbox.net_allow_domains,
            );
        }
        if !other.sandbox.net_deny_domains.is_empty() {
            Self::merge_dedupe(
                &mut self.sandbox.net_deny_domains,
                &other.sandbox.net_deny_domains,
            );
        }
        if other.sandbox.protect_git_internals.is_some() {
            self.sandbox.protect_git_internals = other.sandbox.protect_git_internals;
        }
        if other.generate_image.provider.is_some() {
            self.generate_image.provider = other.generate_image.provider;
        }
        if other.generate_image.api_key_env.is_some() {
            self.generate_image.api_key_env = other.generate_image.api_key_env;
        }
        if other.generate_image.model.is_some() {
            self.generate_image.model = other.generate_image.model;
        }
        if other.generate_image.output_dir.is_some() {
            self.generate_image.output_dir = other.generate_image.output_dir;
        }
        if other.generate_image.base_url.is_some() {
            self.generate_image.base_url = other.generate_image.base_url;
        }
        if other.guards.auto_review.is_some() {
            self.guards.auto_review = other.guards.auto_review;
        }
        if other.guards.auto_review_tier.is_some() {
            self.guards.auto_review_tier = other.guards.auto_review_tier;
        }
        if other.guards.injection_check.is_some() {
            self.guards.injection_check = other.guards.injection_check;
        }
        if other.tui.bell.is_some() {
            self.tui.bell = other.tui.bell;
        }
        if other.tui.notify.is_some() {
            self.tui.notify = other.tui.notify;
        }
        if other.tui.mouse.is_some() {
            self.tui.mouse = other.tui.mouse;
        }
        if other.tui.herdr.is_some() {
            self.tui.herdr = other.tui.herdr;
        }
        if other.tools.mcp.discovery.is_some() {
            self.tools.mcp.discovery = other.tools.mcp.discovery;
        }
        if other.tools.ast.binary.is_some() {
            self.tools.ast.binary = other.tools.ast.binary;
        }
        if other.shell.env.is_some() {
            self.shell.env = other.shell.env;
        }
        if other.shell.persistent.is_some() {
            self.shell.persistent = other.shell.persistent;
        }
        if !other.workspace.extra_dirs.is_empty() {
            // specific-first, deduped: the active root set is additive
            let mut merged = other.workspace.extra_dirs;
            Self::merge_dedupe(&mut merged, &self.workspace.extra_dirs);
            self.workspace.extra_dirs = merged;
        }
        if other.worktree.base_ref.is_some() {
            self.worktree.base_ref = other.worktree.base_ref;
        }
        if !other.shell.env_keep.is_empty() {
            Self::merge_dedupe(&mut self.shell.env_keep, &other.shell.env_keep);
        }
        if !other.shell.env_set.is_empty() {
            let mut merged = other.shell.env_set;
            for (k, v) in std::mem::take(&mut self.shell.env_set) {
                merged.entry(k).or_insert(v);
            }
            self.shell.env_set = merged;
        }
        if other.verify.test.is_some() {
            self.verify.test = other.verify.test;
        }
        if other.verify.require_fresh_pass.is_some() {
            self.verify.require_fresh_pass = other.verify.require_fresh_pass;
        }
        if other.verify.max_honesty_retries.is_some() {
            self.verify.max_honesty_retries = other.verify.max_honesty_retries;
        }
        if other.pokes.max.is_some() {
            self.pokes.max = other.pokes.max;
        }
        if !other.verify.lints.is_empty() {
            self.verify.lints.extend(other.verify.lints);
        }
        if other.guards.spend_usd.is_some() {
            self.guards.spend_usd = other.guards.spend_usd;
        }
        if !other.search.is_empty() {
            // the first active provider wins: the more specific layer
            // sorts first
            let mut merged = other.search;
            merged.append(&mut self.search);
            self.search = merged;
        }
        if other.tools.web.allow_private_hosts.is_some() {
            self.tools.web.allow_private_hosts = other.tools.web.allow_private_hosts;
        }
        if other.tui.header_glyph.is_some() {
            self.tui.header_glyph = other.tui.header_glyph;
        }
        if other.tui.theme.is_some() {
            self.tui.theme = other.tui.theme;
        }
        if other.tui.title.is_some() {
            self.tui.title = other.tui.title;
        }
        if other.tui.osc_resume.is_some() {
            self.tui.osc_resume = other.tui.osc_resume;
        }
        if other
            .tui
            .status_line
            .as_ref()
            .is_some_and(|s| !s.is_empty())
        {
            self.tui.status_line = other.tui.status_line;
        }
        if other.tui.notify_on.as_ref().is_some_and(|s| !s.is_empty()) {
            self.tui.notify_on = other.tui.notify_on;
        }
        if other.tui.notify_unfocused.is_some() {
            self.tui.notify_unfocused = other.tui.notify_unfocused;
        }
        if other.tui.diff_dock.is_some() {
            self.tui.diff_dock = other.tui.diff_dock;
        }
        if other.tui.diff_budget_lines.is_some() {
            self.tui.diff_budget_lines = other.tui.diff_budget_lines;
        }
        if other.tui.image_preview.is_some() {
            self.tui.image_preview = other.tui.image_preview;
        }
        if other.keybindings.as_ref().is_some_and(|k| !k.is_empty()) {
            let mut merged = other.keybindings.clone().unwrap_or_default();
            if let Some(base) = &mut self.keybindings {
                for (k, v) in base.iter() {
                    merged.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            self.keybindings = Some(merged);
        }
        if !other.features.disable.is_empty() {
            Self::merge_dedupe(&mut self.features.disable, &other.features.disable);
        }
        if other.prompt.identity_file.is_some() {
            self.prompt.identity_file = other.prompt.identity_file;
        }
        if other.prompt.identity_inline.is_some() {
            self.prompt.identity_inline = other.prompt.identity_inline;
        }
        if other.history.persistence.is_some() {
            self.history.persistence = other.history.persistence;
        }
        if other.history.max_bytes.is_some() {
            self.history.max_bytes = other.history.max_bytes;
        }
        if !other.model_pins.is_empty() {
            // first-match priority: the more specific layer's pins first
            let mut merged = other.model_pins;
            merged.append(&mut self.model_pins);
            self.model_pins = merged;
        }
        if !other.project_doc_fallback_filenames.is_empty() {
            // fallback names are tried in order: the more specific layer
            // sorts first
            let mut merged = other.project_doc_fallback_filenames.clone();
            Self::merge_dedupe(&mut merged, &self.project_doc_fallback_filenames);
            self.project_doc_fallback_filenames = merged;
        }
        if !other.features.allow.is_empty() {
            Self::merge_dedupe(&mut self.features.allow, &other.features.allow);
        }
        if other.snapshots.mode.is_some() {
            self.snapshots.mode = other.snapshots.mode;
        }
        if other.telemetry.otlp_endpoint.is_some() {
            self.telemetry.otlp_endpoint = other.telemetry.otlp_endpoint;
        }
        if !other.telemetry.otlp_headers.is_empty() {
            for (name, value) in other.telemetry.otlp_headers {
                if let Some(slot) = self
                    .telemetry
                    .otlp_headers
                    .iter_mut()
                    .find(|(k, _)| k.eq_ignore_ascii_case(&name))
                {
                    slot.1 = value;
                } else {
                    self.telemetry.otlp_headers.push((name, value));
                }
            }
        }
        if other.telemetry.file.is_some() {
            self.telemetry.file = other.telemetry.file;
        }
        if other.telemetry.service_name.is_some() {
            self.telemetry.service_name = other.telemetry.service_name;
        }
        if other.telemetry.include_content.is_some() {
            self.telemetry.include_content = other.telemetry.include_content;
        }
        if other.spec.contract.is_some() {
            self.spec.contract = other.spec.contract;
        }
        if other.classifier.model.is_some() {
            self.classifier.model = other.classifier.model;
        }
        if other.classifier.soft_deny_threshold.is_some() {
            self.classifier.soft_deny_threshold = other.classifier.soft_deny_threshold;
        }
        if other.classifier.hard_deny_threshold.is_some() {
            self.classifier.hard_deny_threshold = other.classifier.hard_deny_threshold;
        }
        if !other.classifier.domains.is_empty() {
            Self::merge_dedupe(&mut self.classifier.domains, &other.classifier.domains);
        }
        if other.classifier.timeout_ms.is_some() {
            self.classifier.timeout_ms = other.classifier.timeout_ms;
        }
        if other.metrics.local_log.is_some() {
            self.metrics.local_log = other.metrics.local_log;
        }
        if !other.external_agents.is_empty() {
            // union by name; upper layer wins on collision (same as [[mcp]])
            let names: Vec<&str> = other
                .external_agents
                .iter()
                .map(|a| a.name.as_str())
                .collect();
            let lower = self
                .external_agents
                .drain(..)
                .filter(|a| !names.contains(&a.name.as_str()))
                .collect::<Vec<_>>();
            let mut merged = other.external_agents;
            merged.extend(lower);
            self.external_agents = merged;
        }
    }

    /// Apply `other` on top of `self`, then re-validate the merged
    /// configuration's cross-field invariants.
    ///
    /// [`Config::parse_layer`] validates each layer in isolation, so a
    /// *cross-layer* inversion (e.g. the user sets
    /// `soft_deny_threshold = 0.70` / `hard_deny_threshold = 0.85` and a
    /// project overlay lowers `hard_deny_threshold` to `0.60`) passes both
    /// per-layer checks while breaking the merged invariant — in
    /// `decide_from_score` the hard threshold is checked first, making
    /// `SoftDeny` unreachable. Layered loaders must use this instead of
    /// bare [`Config::overlay`] so merged-config violations fail loudly
    /// with the strict-config error style.
    pub fn overlay_checked(&mut self, other: Config) -> Result<(), ConfigError> {
        self.overlay(other);
        self.validate().map_err(|message| ConfigError::Parse {
            origin: "merged config".to_string(),
            message,
        })
    }

    /// Validate the cross-field invariants of an already-merged config
    /// (the `KA_*` env layer applies every key first and calls this once,
    /// so validation is order-independent).
    pub fn validate_merged(&self) -> Result<(), ConfigError> {
        self.validate().map_err(|message| ConfigError::Parse {
            origin: "merged config".to_string(),
            message,
        })
    }

    /// Merge-dedupe helper for the accumulate-style array keys
    /// (CFG-03): upper-layer entries append in order, exact duplicates
    /// stay single.
    fn merge_dedupe<T: PartialEq + Clone>(base: &mut Vec<T>, upper: &[T]) {
        for item in upper {
            if !base.contains(item) {
                base.push(item.clone());
            }
        }
    }
    /// Effective step cap (default 20).
    pub fn effective_max_steps(&self) -> u32 {
        self.max_steps.unwrap_or(20)
    }

    /// The effective agent-teams cap (`[delegate] team_max`; default 8,
    /// `0` = teams disabled). EXT-12.
    pub fn effective_team_max(&self) -> u32 {
        self.delegate.effective_team_max()
    }

    /// Effective bash auto-background threshold (default 30000, 0 = off).
    pub fn effective_bash_background_after_ms(&self) -> u64 {
        self.tools
            .bash
            .background_after_ms
            .unwrap_or(DEFAULT_BACKGROUND_AFTER_MS)
    }

    /// Whether verbose output of passing bash commands is compacted via
    /// embedded `output_filters.toml` profiles (`[tools.bash] output_filter`;
    /// default true).
    pub fn effective_bash_output_filter(&self) -> bool {
        self.tools.bash.output_filter.unwrap_or(true)
    }

    /// The resolved code-mode limits ([code]): config values or the
    /// code-side defaults.
    pub fn effective_code(&self) -> Code {
        Code {
            timeout_ms: Some(self.code.effective_timeout_ms()),
            memory_mb: Some(self.code.effective_memory_mb()),
            interactive_asks: self.code.interactive_asks,
        }
    }

    /// The title glyph (default ◆).
    pub fn effective_header_glyph(&self) -> String {
        self.tui
            .header_glyph
            .clone()
            .unwrap_or_else(|| "\u{25c6}".to_string())
    }

    /// Whether the bell rings on turn completion and asks (default true).
    pub fn effective_bell(&self) -> bool {
        self.tui.bell.unwrap_or(true)
    }

    /// Whether the TUI starts with the mouse captured. Default is
    /// capture (unset or `"capture"`): clickable tool cards, jump
    /// arrows and strip buttons, wheel scroll at line granularity,
    /// ↑/↓ recall history, and plain left-drag over the transcript
    /// selects rows and copies them to the clipboard (OSC 52, toast
    /// confirms); ⇧drag still selects natively on every major
    /// terminal. `[tui] mouse = "native"` opts out entirely (plain
    /// drag select/paste, wheel via alternate-scroll, keyboard-only
    /// affordances — though overlay clicks still work: tracking turns
    /// on while a popup or modal is open).
    pub fn effective_mouse_capture(&self) -> bool {
        self.tui.mouse.unwrap_or_default() == MouseMode::Capture
    }

    /// The image-preview mode the TUI runs in: the configured
    /// `[tui] image_preview`, else `auto` (detect the terminal).
    pub fn effective_image_preview(&self) -> ImagePreviewMode {
        self.tui.image_preview.unwrap_or_default()
    }

    /// Whether wide terminals (`>= 120` cols) auto-dock the live diff pane
    /// beside the transcript when the session has changed files (default false).
    pub fn effective_diff_dock(&self) -> bool {
        self.tui.diff_dock.unwrap_or(false)
    }

    /// Optional soft diff-churn warning threshold (`added + removed` lines).
    pub fn effective_diff_budget_lines(&self) -> Option<usize> {
        self.tui.diff_budget_lines
    }

    /// Whether web fetches may target private hosts (default false).
    pub fn effective_web_allow_private(&self) -> bool {
        self.tools.web.allow_private_hosts.unwrap_or(false)
    }

    /// The search provider fallback chain (every `[[search]]` entry, in
    /// layer order — most specific first). Empty = the web_search hand
    /// stays unregistered.
    pub fn effective_search(&self) -> Vec<SearchProvider> {
        self.search.clone()
    }

    /// The resolved image-generation config, `None` while the hand must
    /// stay unregistered: no provider named, an unsupported provider
    /// string, or no API key resolvable for it.
    pub fn effective_generate_image(
        &self,
        cwd: &std::path::Path,
    ) -> Option<crate::hands::generate_image::ResolvedImageGen> {
        crate::hands::generate_image::resolve(
            self.generate_image.provider.as_deref(),
            self.generate_image.api_key_env.as_deref(),
            self.generate_image.model.clone(),
            self.generate_image.output_dir.clone(),
            self.generate_image.base_url.clone(),
            ka_dialect::auth::resolve_token,
            cwd,
        )
    }

    /// Effective undo snapshot backend (`files` unless set to `git`).
    pub fn effective_snapshot_mode(&self) -> SnapshotMode {
        self.snapshots.mode.unwrap_or_default()
    }

    /// Effective harness posture (`standard` unless set to `minimal` or `local`).
    pub fn effective_posture(&self) -> Posture {
        self.posture.unwrap_or_default()
    }

    /// Whether overflow promotion is enabled (default true).
    pub fn effective_context_promote(&self) -> bool {
        self.context.promote.unwrap_or(true)
    }

    /// Whether the model-facing resource meter is enabled (`true` in
    /// `minimal` and `local` postures, `false` in `standard`, unless overridden).
    pub fn effective_model_meter(&self) -> bool {
        self.context.model_meter.unwrap_or(matches!(
            self.effective_posture(),
            Posture::Minimal | Posture::Local
        ))
    }

    /// Whether the model-facing `context` hand is enabled (`true` in
    /// `minimal` posture, `false` in `standard` and `local`, unless overridden).
    pub fn effective_model_edit(&self) -> bool {
        self.context
            .model_edit
            .unwrap_or(self.effective_posture() == Posture::Minimal)
    }

    /// Whether preemptive threshold auto-compaction is skipped so
    /// compaction runs only on actual provider overflow (`true` in
    /// `minimal` posture when `autocompact_pct` is unset). An explicit
    /// `[context] max_active_tokens` always opts back into capped
    /// compaction, even under `minimal`.
    pub fn effective_autocompact_overflow_only(&self) -> bool {
        self.effective_posture() == Posture::Minimal
            && self.context.autocompact_pct.is_none()
            && self.context.max_active_tokens.is_none()
    }

    /// Effective auto-compact percentage threshold (`[context] autocompact_pct`).
    /// An explicit config value always wins; otherwise `local` posture defaults
    /// to `Some(75)` (small local models degrade rapidly near window fill),
    /// while `standard` and `minimal` return `None`.
    pub fn effective_autocompact_pct(&self) -> Option<u64> {
        self.context
            .autocompact_pct
            .or(match self.effective_posture() {
                Posture::Local => Some(LOCAL_AUTOCOMPACT_PCT),
                Posture::Standard | Posture::Minimal => None,
            })
    }

    /// Whether the ultra-compact system prompt (<800 tokens) is active
    /// (`true` in `local` posture, `false` in `standard`/`minimal`).
    pub fn effective_compact_prompt(&self) -> bool {
        self.effective_posture() == Posture::Local
    }

    /// Effective max concurrent tool executions per turn step (`None` =
    /// unbounded, `Some(1)` = serial). Defaults to `Some(1)` in `local`
    /// posture and `None` in `standard`/`minimal`. Setting `[tools]
    /// max_parallel = 0` explicitly selects unbounded under any posture.
    pub fn effective_max_parallel_tools(&self) -> Option<usize> {
        match self.tools.max_parallel {
            Some(0) => None,
            Some(n) => Some(n),
            None => match self.effective_posture() {
                Posture::Local => Some(1),
                Posture::Standard | Posture::Minimal => None,
            },
        }
    }

    /// The hand allowlist `posture = "minimal"` derives when
    /// `[features] allow` is empty: the core hands, plus `mcp` when
    /// discovery is explicitly `eager`/`lazy` — those spawn servers
    /// whose hands must then be visible (`cli` needs no hand).
    pub fn minimal_core_allow(mcp_hands: bool) -> Vec<String> {
        MINIMAL_CORE_HANDS
            .iter()
            .map(|s| (*s).to_string())
            .chain(mcp_hands.then(|| "mcp".to_string()))
            .collect()
    }

    /// The hand allowlist `posture = "local"` derives when
    /// `[features] allow` is empty: the ultra-lean core hands, plus
    /// `mcp` when discovery is explicitly `eager`/`lazy`.
    pub fn local_core_allow(mcp_hands: bool) -> Vec<String> {
        LOCAL_CORE_HANDS
            .iter()
            .map(|s| (*s).to_string())
            .chain(mcp_hands.then(|| "mcp".to_string()))
            .collect()
    }

    /// Effective positive hand allowlist: an explicit `[features] allow`
    /// wins and REPLACES the posture's core list (it is not additive; an
    /// empty list counts as unset); otherwise `minimal` narrows to
    /// [`Config::minimal_core_allow`], `local` narrows to
    /// [`Config::local_core_allow`], and `standard` keeps all registered
    /// hands.
    pub fn effective_features_allow(&self) -> Vec<String> {
        let mut allow = if !self.features.allow.is_empty() {
            self.features.allow.clone()
        } else {
            let mcp_hands = matches!(
                self.tools.mcp.discovery,
                Some(McpDiscovery::Eager | McpDiscovery::Lazy)
            );
            match self.effective_posture() {
                Posture::Standard => return Vec::new(),
                Posture::Minimal => Self::minimal_core_allow(mcp_hands),
                Posture::Local => Self::local_core_allow(mcp_hands),
            }
        };
        // `[[external_agents]]` configured rows always admit the
        // `external_agent` hand, even under a posture's narrow core list.
        if !self.external_agents.is_empty() && !allow.iter().any(|a| a == "external_agent") {
            allow.push("external_agent".to_string());
        }
        allow
    }

    /// MODEL-05: the cache-warming mode, "off" unless set to "idle"
    /// (validated parse-side; unknown modes never parse).
    pub fn effective_cache_warming(&self) -> &str {
        self.context.cache_warming.as_deref().unwrap_or("off")
    }

    /// Whether the prompt-cache firewall is active (`[context] cache_firewall`;
    /// default true).
    pub fn effective_cache_firewall(&self) -> bool {
        self.context.cache_firewall.unwrap_or(true)
    }

    /// Effective context window ceiling (tokens), honoring
    /// `[context] max_active_tokens`.
    pub fn effective_context_ceiling(&self, model_window: u32) -> u32 {
        self.context.effective_context_ceiling(model_window)
    }

    /// Effective read-hand image cap in MB (default 5, 0 = unlimited).
    pub fn effective_max_image_mb(&self) -> u32 {
        self.tools.read.max_image_mb.unwrap_or(DEFAULT_MAX_IMAGE_MB)
    }

    /// Whether the `read` hand emits `line:hash\t` prefixes by default
    /// (`[tools.read] line_hashes`; default true).
    pub fn effective_read_line_hashes(&self) -> bool {
        self.tools.read.line_hashes.unwrap_or(true)
    }

    /// Effective MCP tool discovery mode (`[tools.mcp] discovery`):
    /// defaults to `eager` in `standard` posture and `cli` in `minimal`/`local`.
    pub fn effective_mcp_discovery(&self) -> McpDiscovery {
        self.tools
            .mcp
            .discovery
            .unwrap_or(match self.effective_posture() {
                Posture::Standard => McpDiscovery::Eager,
                Posture::Minimal | Posture::Local => McpDiscovery::Cli,
            })
    }

    /// Whether MCP tool discovery is lazy (`[tools.mcp] discovery = "lazy"`).
    pub fn effective_mcp_lazy(&self) -> bool {
        self.effective_mcp_discovery() == McpDiscovery::Lazy
    }

    /// Whether MCP tool discovery uses zero-schema CLI mode
    /// (`[tools.mcp] discovery = "cli"` or default under `posture = "minimal"`).
    pub fn effective_mcp_cli(&self) -> bool {
        self.effective_mcp_discovery() == McpDiscovery::Cli
    }

    /// The effective permission mode (free unless set in a layer).
    pub fn effective_mode(&self) -> Mode {
        self.mode.unwrap_or(Mode::Allow)
    }

    /// Effective ask-vs-deny policy for reviewable asks (default ask).
    pub fn effective_prompt_policy(&self) -> PromptPolicy {
        self.permissions.prompt_policy.unwrap_or_default()
    }

    /// The gate-order rule list: the active profile's rules (resolved
    /// through its `extends` chain, own rules first) followed by the
    /// global `[[rules]]`. Profiles are more specific than global
    /// rules, so they sort ahead (first-match-wins). Callers without a
    /// parsed-and-validated config (the engine always validates) get a
    /// cycle-safe best effort: a cycle simply stops inheritance.
    pub fn effective_rules(&self) -> Vec<Rule> {
        let mut rules = Vec::new();
        if let Some(active) = &self.permissions.profile {
            let mut visited = vec![active.clone()];
            let mut cursor = active.clone();
            while let Some(profile) = self.permissions.profiles.get(&cursor) {
                rules.extend(profile.rules.iter().cloned());
                let Some(parent) = profile.extends.clone() else {
                    break;
                };
                if visited.contains(&parent) {
                    break;
                }
                visited.push(parent.clone());
                cursor = parent;
            }
        }
        rules.extend(self.rules.iter().cloned());
        rules
    }

    /// Effective [shell] environment policy (default: inherit all).
    pub fn effective_shell_env(&self) -> ShellEnvPolicy {
        ShellEnvPolicy {
            mode: self.shell.env.unwrap_or_default(),
            keep: self.shell.env_keep.clone(),
            set: self.shell.env_set.clone(),
            persistent: self.shell.persistent.unwrap_or(false),
        }
    }

    /// Resolved `[workspace] extra_dirs` entries: `~` expanded, relative
    /// entries anchored at `cwd`, canonicalized when the directory exists,
    /// deduped in order.
    pub fn effective_workspace_extra_dirs(&self, cwd: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        for raw in &self.workspace.extra_dirs {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let expanded = if let Some(rest) = trimmed.strip_prefix("~/") {
                std::env::var("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(rest))
                    .unwrap_or_else(|_| std::path::PathBuf::from(trimmed))
            } else if trimmed == "~" {
                std::env::var("HOME")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|_| std::path::PathBuf::from(trimmed))
            } else {
                std::path::PathBuf::from(trimmed)
            };
            let abs = if expanded.is_absolute() {
                expanded
            } else {
                cwd.join(expanded)
            };
            let resolved = crate::canonicalize(&abs)
                .unwrap_or_else(|_| crate::hands::protected::normalize(&abs));
            if !out.contains(&resolved) {
                out.push(resolved);
            }
        }
        out
    }

    /// Effective `[worktree] base_ref` (default: current HEAD).
    pub fn effective_worktree_base_ref(&self) -> WorktreeBaseRef {
        self.worktree.base_ref.unwrap_or_default()
    }

    /// Effective auto-poke rounds per user prompt (default 3; 0
    /// disables — the documented opt-out must survive layering).
    pub fn effective_pokes_max(&self) -> u32 {
        self.pokes.max.unwrap_or(match self.effective_posture() {
            Posture::Standard => 3,
            Posture::Minimal | Posture::Local => 0,
        })
    }

    /// Effective strand persistence (`[history] persistence`; default
    /// all).
    pub fn effective_history_persistence(&self) -> HistoryPersistence {
        self.history.persistence.unwrap_or_default()
    }

    /// Effective strand byte ceiling (`[history] max_bytes`; None =
    /// unlimited).
    pub fn effective_history_max_bytes(&self) -> Option<u64> {
        self.history.max_bytes
    }

    /// The pinned model for `cwd` ([[model_pins]]): the FIRST pin
    /// whose `path` glob matches wins; `None` = no pin matches (the
    /// configured `model` stands). Engine bootstrap applies this over
    /// `model` before any consumer reads it.
    pub fn effective_model_for(&self, cwd: &std::path::Path) -> Option<String> {
        self.model_pins
            .iter()
            .find(|pin| pin_path_matches(&pin.path, cwd))
            .map(|pin| pin.model.clone())
    }

    /// JSON schema for editor integration (`ka config schema`).
    pub fn schema_json() -> Result<String, serde_json::Error> {
        let schema = schemars::schema_for!(Config);
        serde_json::to_string_pretty(&schema)
    }
}

/// First matching rule for a call (same semantics as [`evaluate_rules`]),
/// returning a reference to the matched [`Rule`] so callers can inspect its
/// verdict and ratchet metadata.
pub fn find_matching_rule<'a>(rules: &'a [Rule], tool: &str, arg: &str) -> Option<&'a Rule> {
    rules.iter().find(|r| {
        r.tool == tool
            && match &r.pattern {
                None => true,
                Some(pat) => crate::voice::rule_pattern_matches(pat, tool, arg),
            }
    })
}

/// First matching rule's verdict for a call: iterates through `rules`
/// and returns the verdict of the FIRST rule whose `tool` matches AND
/// whose `pattern` matches `arg` (a pattern-less rule always matches).
/// Web tools match the URL host with domain semantics. Public so
/// `ka rules check <command>` can pre-flight a call against the same
/// list the engine will evaluate.
pub fn evaluate_rules(rules: &[Rule], tool: &str, arg: &str) -> Option<Verdict> {
    find_matching_rule(rules, tool, arg).map(|r| r.verdict)
}

/// Does a [[model_pins]] glob match the session cwd? Full-path match,
/// or any `/`-boundary suffix of the path (`projects/ka/*` matches
/// `/home/me/projects/ka/sub`). Globs reuse the engine's `*`/`?`
/// matcher, where `*` spans path separators.
fn pin_path_matches(glob: &str, cwd: &std::path::Path) -> bool {
    let path = cwd.to_string_lossy().replace('\\', "/");
    if crate::voice::glob_match(glob, &path) {
        return true;
    }
    path.match_indices('/')
        .skip(1)
        .any(|(i, _)| crate::voice::glob_match(glob, &path[i + 1..]))
}

/// The project layer as a writer needs it: `Some(default)` when the
/// file does not exist yet, `None` when it exists but fails strict
/// parse (a writer must never silently default from — and then
/// overwrite — a file whose settings it could not read).
fn read_project_layer(path: &std::path::Path) -> Option<Config> {
    match std::fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(Config::default()),
        Err(_) => None,
        Ok(text) => Config::parse_layer(&text, "project").ok(),
    }
}

/// Append `tool` to `[permissions] allow` in the PROJECT config layer
/// (`<project root>/.ka/ka.toml` — the nearest `.git` ancestor of
/// `cwd`, else `cwd` itself), preserving all other keys. Already-listed
/// tools are a no-op (`None`). Best-effort: parse or write failures
/// return `None` rather than clobbering a file we could not read.
pub fn save_project_permission(cwd: &std::path::Path, tool: &str) -> Option<std::path::PathBuf> {
    let path = crate::project_root(cwd).join(".ka/ka.toml");
    let mut layer = read_project_layer(&path)?;
    if layer.permissions.allow.iter().any(|t| t == tool) {
        return None;
    }
    layer.permissions.allow.push(tool.to_string());
    write_project_layer(
        cwd,
        &path,
        &layer,
        "# ka project config — extended by an \"always\" permission\n\n",
    )
}

/// Serialize `layer` under `header` into the project config layer at
/// `path` (creating `.ka/`). `.ka/ka.toml` is a pinned trust artifact: a
/// project that is trusted before ka's own write is re-pinned right
/// after it, so extending the layer (an "always" answer) never reads as
/// drift on the next start. An untrusted or drifted project is left as
/// it was — ka's write never approves anything.
fn write_project_layer(
    cwd: &std::path::Path,
    path: &std::path::Path,
    layer: &Config,
    header: &str,
) -> Option<std::path::PathBuf> {
    let mut text = String::from(header);
    text.push_str(&toml::to_string_pretty(layer).ok()?);
    let repin = crate::trust::project_trusted(cwd);
    std::fs::create_dir_all(path.parent()?).ok()?;
    std::fs::write(path, text).ok()?;
    if repin {
        crate::trust::approve(cwd);
    }
    Some(path.to_path_buf())
}

/// Append sandbox write grants to `[sandbox] allow_write` in the PROJECT
/// config layer, preserving all other keys (the "always" answer on a
/// sandbox-expansion ask). Already-listed paths are a no-op (`None`).
/// Best-effort like [`save_project_permission`]: failures return `None`
/// rather than clobbering a file we could not read — in particular an
/// existing layer that fails strict parse is left untouched (defaulting
/// from it would silently destroy the user's settings).
pub fn save_project_sandbox_grants(
    cwd: &std::path::Path,
    write_paths: &[std::path::PathBuf],
) -> Option<std::path::PathBuf> {
    let path = crate::project_root(cwd).join(".ka/ka.toml");
    let mut layer = read_project_layer(&path)?;
    let mut added = false;
    for p in write_paths {
        let text = p.display().to_string();
        if !layer.sandbox.allow_write.contains(&text) {
            layer.sandbox.allow_write.push(text);
            added = true;
        }
    }
    if !added {
        return None;
    }
    write_project_layer(
        cwd,
        &path,
        &layer,
        "# ka project config — extended by a sandbox \"always\" grant\n\n",
    )
}

thread_local! {
    /// Where the user-layer *writers* land for this thread: `None` is
    /// the real layer, `Some(dir)` the redirect [`set_user_config_override`]
    /// installed.
    static USER_CONFIG_WRITE_DIR: std::cell::RefCell<Option<std::path::PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// Redirect the user-layer writers — [`save_user_settings`] and
/// [`save_api_key`] — to `dir` for this thread; `None` restores the
/// real location. The `--ephemeral` and `--ignore-user-config` harness
/// paths install it: a session told to leave no trace (or to skip the
/// user layer) must never rewrite the real `~/.config/ka/ka.toml`,
/// `ka.schema.json` or `.env` from a `/settings` save or an api-key
/// prompt. Readers are deliberately untouched — [`user_config_path`]
/// keeps resolving the real layer, so an ephemeral run still starts
/// with the user's model, theme and keys. Same thread-local shape as
/// `ka_strand::set_data_dir_override` (the current-thread runtime runs
/// every task, the engine's command loop included, on the calling
/// thread).
pub fn set_user_config_override(dir: Option<std::path::PathBuf>) {
    USER_CONFIG_WRITE_DIR.with(|o| *o.borrow_mut() = dir);
}

/// The user config layer path (`~/.config/ka/ka.toml`, XDG-aware) —
/// what the config chain READS.
pub fn user_config_path() -> std::path::PathBuf {
    user_config_dir().join("ka.toml")
}

/// The directory holding the user layer (`~/.config/ka`): the parent
/// of [`user_config_path`], where `--profile` files and themes live.
pub fn user_config_dir() -> std::path::PathBuf {
    std::env::var("XDG_CONFIG_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| std::path::PathBuf::from(h).join(".config")))
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("ka")
}

/// Where the user-layer WRITERS land: `ka.toml` under the redirect dir
/// when [`set_user_config_override`] is active (its `.env` and
/// `ka.schema.json` siblings follow), else the real layer.
pub fn user_config_write_path() -> std::path::PathBuf {
    match USER_CONFIG_WRITE_DIR.with(|o| o.borrow().clone()) {
        Some(dir) => dir.join("ka.toml"),
        None => user_config_path(),
    }
}

/// Upsert an API key into the user layer's `.env` (`~/.config/ka/.env`,
/// created 0600 — or the [`set_user_config_override`] redirect) and the
/// live dotenv layer, so the key works immediately without a restart.
pub fn save_api_key(env_var: &str, value: &str) -> std::io::Result<std::path::PathBuf> {
    let path = user_config_write_path().with_file_name(".env");
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut lines: Vec<String> = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect();
    let pattern = format!("{env_var}=");
    match lines
        .iter_mut()
        .find(|l| l.trim_start().starts_with(&pattern))
    {
        Some(slot) => *slot = format!("{env_var}={value}"),
        None => lines.push(format!("{env_var}={value}")),
    }
    let mut text = lines.join("\n");
    text.push('\n');
    std::fs::write(&path, text)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    ka_dialect::auth::set_dotenv_key(env_var, value);
    Ok(path)
}

/// Persist default settings to the user layer, preserving unrelated keys
/// (rules, hooks, roles) from an existing file. Returns the path written
/// — the real layer, or the [`set_user_config_override`] redirect.
pub fn save_user_settings(
    model: Option<&str>,
    effort: Option<Effort>,
    mode: Option<Mode>,
    mouse: Option<&str>,
    features: Option<&[String]>,
) -> Result<std::path::PathBuf, String> {
    save_settings_to(
        &user_config_write_path(),
        model,
        effort,
        mode,
        mouse,
        features,
    )
}

/// [`save_user_settings`] against an explicit path (tests, layers).
pub fn save_settings_to(
    path: &std::path::Path,
    model: Option<&str>,
    effort: Option<Effort>,
    mode: Option<Mode>,
    mouse: Option<&str>,
    features: Option<&[String]>,
) -> Result<std::path::PathBuf, String> {
    let mut layer = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| Config::parse_layer(&text, "user").ok())
        .unwrap_or_default();
    if model.is_some() {
        layer.model = model.map(str::to_string);
    }
    if effort.is_some() {
        layer.effort = effort;
    }
    if mode.is_some() {
        layer.mode = mode;
    }
    if let Some(mouse) = mouse {
        // strict-TOML philosophy at the writer too: only the two
        // documented values ever land in the layer (an unknown value
        // would parse back as capture silently)
        let mode = match mouse {
            "capture" => MouseMode::Capture,
            "native" => MouseMode::Native,
            other => {
                return Err(format!(
                    "invalid [tui] mouse {other:?} — expected \"capture\" or \"native\""
                ));
            }
        };
        layer.tui.mouse = Some(mode);
    }
    if let Some(features) = features {
        layer.features.disable = features.to_vec();
    }
    // editor support: the JSON schema lands next to the toml (sibling
    // `<stem>.schema.json`) and a `#:schema` directive — already a TOML
    // comment — is prepended as the first line so editors pick the
    // sidecar up. Regenerated from scratch on every write, so the
    // directive never duplicates across saves.
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("ka");
    let schema_name = format!("{stem}.schema.json");
    let schema = Config::schema_json().map_err(|e| format!("schema: {e}"))?;
    let mut text = format!("#:schema {schema_name}\n");
    text.push_str("# ka user config — written by /settings\n\n");
    text.push_str(&toml::to_string_pretty(&layer).map_err(|e| e.to_string())?);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    let schema_path = path.with_file_name(schema_name);
    std::fs::write(&schema_path, schema)
        .map_err(|e| format!("write {}: {e}", schema_path.display()))?;
    Ok(path.to_path_buf())
}

/// Configuration failure.
#[derive(Debug)]
pub enum ConfigError {
    /// A layer failed strict parsing.
    Parse {
        /// Which layer (path or description).
        origin: String,
        /// Parser detail, including TOML position.
        message: String,
    },
    /// A layer file could not be read.
    Io {
        /// Which layer.
        origin: String,
        /// I/O detail.
        message: String,
    },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Parse { origin, message } => write!(f, "{origin}: {message}"),
            ConfigError::Io { origin, message } => write!(f, "{origin}: {message}"),
        }
    }
}
impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    #[test]
    fn context_keys_parse_and_overlay() {
        let base = Config::parse_layer(
            "[context]\nautocompact_pct = 80\nidle_minutes = 10\nidle_compact_pct = 90\n",
            "user",
        )
        .unwrap();
        assert_eq!(base.context.autocompact_pct, Some(80));
        assert_eq!(base.context.idle_minutes, Some(10));
        assert_eq!(base.context.idle_compact_pct, Some(90));
        // recap_minutes absent → None (inherits idle_minutes at runtime)
        assert_eq!(base.context.recap_minutes, None);

        // a more specific layer overrides only what it sets
        let mut merged = base.clone();
        merged.overlay(
            Config::parse_layer(
                "[context]\nautocompact_pct = 65\nrecap_minutes = 3\n",
                "project",
            )
            .unwrap(),
        );
        assert_eq!(merged.context.autocompact_pct, Some(65));
        assert_eq!(merged.context.recap_minutes, Some(3));
        assert_eq!(
            merged.context.idle_minutes,
            Some(10),
            "unset keys keep the lower layer"
        );

        // defaults: everything off
        let defaults = Config::default();
        assert_eq!(defaults.context.autocompact_pct, None);
        assert_eq!(defaults.context.idle_minutes, None);
        assert_eq!(defaults.context.recap_minutes, None);
        assert_eq!(defaults.context.idle_compact_pct, None);
        // MODEL-05/03: warming off by default, service tier unset
        assert_eq!(defaults.context.cache_warming, None);
        assert_eq!(
            defaults.effective_cache_warming(),
            "off",
            "warming default is off"
        );
        assert_eq!(defaults.service_tier, None);

        // out-of-band keys stay a parse error (deny_unknown_fields)
        assert!(Config::parse_layer("[context]\nnonsense = 1\n", "x").is_err());
    }

    #[test]
    fn max_active_tokens_parses_validates_overlays_and_caps_window() {
        let cfg = Config::parse_layer("[context]\nmax_active_tokens = 180000\n", "user").unwrap();
        assert_eq!(cfg.context.max_active_tokens, Some(180_000));
        assert_eq!(cfg.context.effective_context_ceiling(1_000_000), 180_000);
        assert_eq!(cfg.effective_context_ceiling(1_000_000), 180_000);
        assert_eq!(cfg.context.effective_context_ceiling(128_000), 128_000);
        assert_eq!(cfg.context.effective_context_ceiling(0), 180_000);

        // Unset keeps the model window unchanged
        let uncapped = Config::default();
        assert_eq!(uncapped.context.max_active_tokens, None);
        assert_eq!(uncapped.effective_context_ceiling(1_000_000), 1_000_000);
        assert_eq!(uncapped.effective_context_ceiling(0), 0);

        // Minimum valid boundary (4096) passes
        let min_ok = Config::parse_layer("[context]\nmax_active_tokens = 4096\n", "u").unwrap();
        assert_eq!(min_ok.context.max_active_tokens, Some(4096));

        // 0 and below-floor values fail validation with a clear error
        let err_zero = Config::parse_layer("[context]\nmax_active_tokens = 0\n", "u")
            .unwrap_err()
            .to_string();
        assert!(
            err_zero.contains("max_active_tokens") && err_zero.contains("4096"),
            "unexpected error for 0: {err_zero}"
        );
        let err_small = Config::parse_layer("[context]\nmax_active_tokens = 500\n", "u")
            .unwrap_err()
            .to_string();
        assert!(
            err_small.contains("max_active_tokens") && err_small.contains("500"),
            "unexpected error for 500: {err_small}"
        );

        // Overlay overrides when set and preserves when unset
        let mut merged = cfg.clone();
        merged.overlay(Config::parse_layer("[context]\nmodel_meter = true\n", "p1").unwrap());
        assert_eq!(merged.context.max_active_tokens, Some(180_000));
        merged
            .overlay(Config::parse_layer("[context]\nmax_active_tokens = 96000\n", "p2").unwrap());
        assert_eq!(merged.context.max_active_tokens, Some(96_000));
    }

    /// MODEL-05: `[context] cache_warming` is a closed mode set, and
    /// the overlay layers compose.
    #[test]
    fn cache_warming_modes_parse_overlay_and_validate() {
        let cfg = Config::parse_layer(
            "[context]\nidle_minutes = 5\ncache_warming = \"idle\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(cfg.effective_cache_warming(), "idle");
        // "off" parses explicitly
        let off = Config::parse_layer("[context]\ncache_warming = \"off\"\n", "u").unwrap();
        assert_eq!(off.effective_cache_warming(), "off");
        // layered overlay: a later layer turns it back off
        let mut merged = cfg;
        merged.overlay(
            Config::parse_layer("[context]\ncache_warming = \"off\"\n", "project").unwrap(),
        );
        assert_eq!(merged.effective_cache_warming(), "off");
        // an unknown mode is a hard config error naming the value
        let err = Config::parse_layer("[context]\ncache_warming = \"eager\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("eager"), "error names the bad mode: {err}");
    }

    /// MODEL-03: top-level `service_tier` parses, overlays and stays a
    /// literal pass-through (ka fixes no values).
    #[test]
    fn service_tier_parses_and_overlays() {
        let base = Config::parse_layer("service_tier = \"flex\"\n", "user").unwrap();
        assert_eq!(base.service_tier.as_deref(), Some("flex"));
        // an arbitrary provider-specific value passes through unchanged
        let base = Config::parse_layer("service_tier = \"priority\"\n", "user").unwrap();
        assert_eq!(base.service_tier.as_deref(), Some("priority"));
        // layered: a later layer overrides, an unset layer keeps
        let mut merged = base;
        merged.overlay(Config::parse_layer("service_tier = \"standard\"\n", "p").unwrap());
        assert_eq!(merged.service_tier.as_deref(), Some("standard"));
        merged.overlay(Config::parse_layer("model = \"x/y\"\n", "p2").unwrap());
        assert_eq!(
            merged.service_tier.as_deref(),
            Some("standard"),
            "unset upper layer keeps the lower value"
        );
    }

    #[test]
    fn schema_carries_lote11_keys() {
        let schema = Config::schema_json().unwrap();
        assert!(schema.contains("service_tier"), "got: {schema}");
        assert!(schema.contains("cache_warming"), "got: {schema}");
    }

    /// GIT-03: `[git] commit_role` + `trailers` parse strictly, overlay
    /// layer-by-layer, and default to the pre-GIT-03 shape.
    #[test]
    fn git_commit_role_and_trailers_parse_and_overlay() {
        let cfg = Config::parse_layer(
            "[git]\nauto_commit = true\ncommit_role = \"fast\"\ntrailers = [\"Assisted-by: ka\"]\n",
            "user",
        )
        .unwrap();
        assert_eq!(cfg.git.auto_commit, Some(true));
        assert_eq!(cfg.git.commit_role.as_deref(), Some("fast"));
        assert_eq!(cfg.git.trailers, vec!["Assisted-by: ka".to_string()]);

        // defaults: unset keys keep today's behavior (prompt-line
        // subject, no body)
        let defaults = Config::default();
        assert_eq!(defaults.git.commit_role, None);
        assert!(defaults.git.trailers.is_empty());

        // a later layer overrides only what it sets: an empty trailer
        // list keeps the lower layer's trailers
        let mut merged = cfg;
        merged
            .overlay(Config::parse_layer("[git]\ncommit_role = \"@review\"\n", "project").unwrap());
        assert_eq!(merged.git.commit_role.as_deref(), Some("@review"));
        assert_eq!(merged.git.auto_commit, Some(true));
        assert_eq!(merged.git.trailers, vec!["Assisted-by: ka".to_string()]);

        // strict parse: unknown [git] keys stay a hard error
        let err = Config::parse_layer("[git]\ncommit_rol = \"fast\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field"), "got: {err}");
    }

    /// TOOL-04: `[code]` limits parse, overlay layer-by-layer, keep the
    /// code-side defaults when unset, and refuse the dangerous zeroes.
    #[test]
    fn code_limits_parse_overlay_and_default() {
        let cfg =
            Config::parse_layer("[code]\ntimeout_ms = 2500\nmemory_mb = 8\n", "user").unwrap();
        assert_eq!(cfg.code.timeout_ms, Some(2500));
        assert_eq!(cfg.code.memory_mb, Some(8));
        assert_eq!(cfg.effective_code().effective_timeout_ms(), 2500);
        assert_eq!(cfg.effective_code().effective_memory_mb(), 8);

        // defaults: unset keys resolve to the code-side constants
        let defaults = Config::default();
        assert_eq!(defaults.code.timeout_ms, None);
        assert_eq!(defaults.code.memory_mb, None);
        assert_eq!(
            defaults.code.effective_timeout_ms(),
            DEFAULT_CODE_TIMEOUT_MS
        );
        assert_eq!(defaults.code.effective_memory_mb(), DEFAULT_CODE_MEMORY_MB);

        // a later layer overrides only what it sets
        let mut merged = cfg;
        merged.overlay(Config::parse_layer("[code]\nmemory_mb = 32\n", "project").unwrap());
        assert_eq!(merged.code.timeout_ms, Some(2500), "lower layer kept");
        assert_eq!(merged.code.memory_mb, Some(32), "upper layer wins");

        // strict parse: unknown [code] keys stay a hard error
        let err = Config::parse_layer("[code]\ntimeout = 1\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field"), "got: {err}");

        // the zero values are refused with an instructive message
        let err = Config::parse_layer("[code]\ntimeout_ms = 0\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("timeout_ms"), "got: {err}");
        let err = Config::parse_layer("[code]\nmemory_mb = 0\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("memory_mb"), "got: {err}");
    }

    /// EXT-12: `[delegate] team_max` parses, overlays layer-by-layer,
    /// defaults to 8, keeps 0 legal (= teams disabled), and stays a
    /// strict table.
    #[test]
    fn delegate_team_max_parses_overlays_and_defaults() {
        let cfg = Config::parse_layer("[delegate]\nteam_max = 3\n", "user").unwrap();
        assert_eq!(cfg.delegate.team_max, Some(3));
        assert_eq!(cfg.effective_team_max(), 3);

        // defaults: unset → 8
        let defaults = Config::default();
        assert_eq!(defaults.delegate.team_max, None);
        assert_eq!(defaults.delegate.effective_team_max(), 8);

        // a later layer overrides only what it sets
        let mut merged = cfg;
        merged.overlay(Config::parse_layer("[delegate]\nteam_max = 5\n", "project").unwrap());
        assert_eq!(merged.delegate.team_max, Some(5), "upper layer wins");
        // and a layer without the key leaves the lower value alone
        merged.overlay(Config::parse_layer("[git]\ntrailers = [\"x\"]\n", "user").unwrap());
        assert_eq!(merged.delegate.team_max, Some(5));

        // 0 is a legal, meaningful value (teams disabled), not an error
        let cfg = Config::parse_layer("[delegate]\nteam_max = 0\n", "user").unwrap();
        assert_eq!(cfg.effective_team_max(), 0);

        // strict parse: unknown [delegate] keys stay a hard error
        let err = Config::parse_layer("[delegate]\nteam_cap = 3\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field"), "got: {err}");
    }

    #[test]
    fn project_layer_parse_failure_is_never_overwritten() {
        let dir = std::env::temp_dir().join(format!("ka-cfg-sbx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".ka")).unwrap();
        let path = dir.join(".ka/ka.toml");
        let broken = "model = \"a/x\"\nunknown_key = true\n";
        std::fs::write(&path, broken).unwrap();
        // strict parse fails: both writers must refuse (None) and the
        // user's file must survive byte-for-byte
        assert!(
            save_project_sandbox_grants(&dir, &[std::path::PathBuf::from("/opt/data")]).is_none()
        );
        assert!(save_project_permission(&dir, "bash").is_none());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), broken);
        // a missing layer starts from defaults and saves fine
        std::fs::remove_file(&path).unwrap();
        let saved = save_project_sandbox_grants(&dir, &[std::path::PathBuf::from("/opt/data")]);
        let path = saved.expect("missing layer saves");
        let layer = Config::parse_layer(&std::fs::read_to_string(&path).unwrap(), "check").unwrap();
        assert_eq!(layer.sandbox.allow_write, vec!["/opt/data".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `.ka/ka.toml` is a pinned trust artifact: a project that is
    /// trusted before ka itself extends the layer stays trusted after
    /// (an "always" answer is never drift), and the write never approves
    /// an untrusted project.
    #[test]
    fn project_layer_writers_repin_a_trusted_project_and_never_approve_an_untrusted_one() {
        let dir = std::env::temp_dir().join(format!("ka-cfg-repin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (_file, _guard) = crate::trust::test_support::trust_guard();

        // untrusted: the write lands but approves nothing
        save_project_permission(&dir, "bash").expect("layer written");
        assert!(!crate::trust::project_trusted(&dir));

        // approved, then ka extends the layer twice: still trusted
        crate::trust::approve(&dir);
        save_project_permission(&dir, "write").expect("second entry written");
        assert!(
            crate::trust::project_trusted(&dir),
            "ka's own write is not drift"
        );
        save_project_sandbox_grants(&dir, &[std::path::PathBuf::from("/opt/data")])
            .expect("grant written");
        assert_eq!(
            crate::trust::trust_status(&dir),
            crate::trust::TrustStatus::Trusted
        );

        // a hand edit after that is still drift
        let path = dir.join(".ka/ka.toml");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{text}# edited by hand\n")).unwrap();
        assert!(matches!(
            crate::trust::trust_status(&dir),
            crate::trust::TrustStatus::Drift { .. }
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_settings_preserves_unrelated_keys() {
        let dir = std::env::temp_dir().join(format!("ka-cfg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ka.toml");
        std::fs::write(&path, "model = \"old/model\"\nmax_steps = 7\n").unwrap();
        save_settings_to(
            &path,
            Some("groq/llama-3.3-70b"),
            Some(Effort::High),
            Some(Mode::Allow),
            None,
            None,
        )
        .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let layer = Config::parse_layer(&text, "saved").unwrap();
        assert_eq!(layer.model.as_deref(), Some("groq/llama-3.3-70b"));
        assert_eq!(layer.effort, Some(Effort::High));
        assert_eq!(layer.mode, Some(Mode::Allow));
        assert_eq!(layer.max_steps, Some(7), "unrelated keys preserved");
        assert_eq!(layer.tui.mouse, None, "mouse left alone when None");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn update_check_parses_strictly_and_defaults_on() {
        // default: the startup availability check is on
        let layer = Config::parse_layer("", "t").unwrap();
        assert_eq!(layer.update.effective_check(), UpdateCheck::Startup);
        assert_eq!(layer.update.check, None);
        // off parses; the effective policy follows
        let layer = Config::parse_layer("[update]\ncheck = \"off\"\n", "t").unwrap();
        assert_eq!(layer.update.check, Some(UpdateCheck::Off));
        assert_eq!(layer.update.effective_check(), UpdateCheck::Off);
        // explicit startup + repo ride along
        let layer =
            Config::parse_layer("[update]\ncheck = \"startup\"\nrepo = \"a/b\"\n", "t").unwrap();
        assert_eq!(layer.update.effective_check(), UpdateCheck::Startup);
        assert_eq!(layer.update.repo.as_deref(), Some("a/b"));
        // an overlay without `check` keeps the base policy
        let mut base = Config::parse_layer("[update]\ncheck = \"off\"\n", "t").unwrap();
        let over = Config::parse_layer("[update]\nrepo = \"x/y\"\n", "t").unwrap();
        base.overlay(over);
        assert_eq!(base.update.effective_check(), UpdateCheck::Off);
        // a typo'd value is a hard error (strict TOML, like every key)
        assert!(Config::parse_layer("[update]\ncheck = \"of\"\n", "t").is_err());
        // unknown keys in [update] stay hard errors
        assert!(Config::parse_layer("[update]\nchek = \"off\"\n", "t").is_err());
    }

    /// The `--ephemeral` / `--ignore-user-config` redirect: both session
    /// writers follow it, the schema sidecar follows the layer, and the
    /// read path never moves.
    #[test]
    fn user_config_writers_follow_the_override() {
        let dir = std::env::temp_dir().join(format!("ka-cfg-override-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let real = user_config_path();
        assert_eq!(
            user_config_write_path(),
            real,
            "no redirect: writers hit the real layer"
        );
        let throwaway = dir.join("config");
        set_user_config_override(Some(throwaway.clone()));
        // the read path is untouched: an ephemeral run still reads the user's layer
        assert_eq!(user_config_path(), real);
        assert_eq!(user_config_write_path(), throwaway.join("ka.toml"));
        let saved = save_user_settings(Some("a/x"), None, None, Some("native"), None).unwrap();
        assert_eq!(saved, throwaway.join("ka.toml"));
        let text = std::fs::read_to_string(&saved).unwrap();
        let layer = Config::parse_layer(&text, "redirect").unwrap();
        assert_eq!(layer.model.as_deref(), Some("a/x"));
        assert_eq!(layer.tui.mouse, Some(MouseMode::Native));
        assert!(
            throwaway.join("ka.schema.json").is_file(),
            "the schema sidecar follows the layer into the redirect"
        );
        let key = save_api_key("KA_OVERRIDE_TEST_KEY", "v").unwrap();
        assert_eq!(key, throwaway.join(".env"));
        assert!(
            std::fs::read_to_string(&key)
                .unwrap()
                .contains("KA_OVERRIDE_TEST_KEY=v")
        );
        set_user_config_override(None);
        assert_eq!(
            user_config_write_path(),
            real,
            "cleared: back to the real layer"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_settings_persists_mouse_mode() {
        let dir = std::env::temp_dir().join(format!("ka-cfg-mouse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ka.toml");
        std::fs::write(&path, "model = \"a/x\"\n[tui]\nbell = false\n").unwrap();
        // /settings mouse toggle to native: the key lands under [tui],
        // the unrelated bell setting survives
        save_settings_to(&path, None, None, None, Some("native"), None).unwrap();
        let layer = Config::parse_layer(&std::fs::read_to_string(&path).unwrap(), "saved").unwrap();
        assert_eq!(layer.tui.mouse, Some(MouseMode::Native));
        assert_eq!(layer.tui.bell, Some(false), "unrelated [tui] keys survive");
        assert_eq!(layer.model.as_deref(), Some("a/x"));
        assert!(
            !layer.effective_mouse_capture(),
            "native parses back as uncaptured"
        );
        // toggling back rewrites the value (no [tui] duplication)
        save_settings_to(&path, None, None, None, Some("capture"), None).unwrap();
        let layer = Config::parse_layer(&std::fs::read_to_string(&path).unwrap(), "saved").unwrap();
        assert_eq!(layer.tui.mouse, Some(MouseMode::Capture));
        assert!(layer.effective_mouse_capture());
        // mouse=None is the model/mode-picker path: an existing mouse
        // choice (here "capture") must survive untouched
        save_settings_to(&path, Some("b/y"), None, None, None, None).unwrap();
        let layer = Config::parse_layer(&std::fs::read_to_string(&path).unwrap(), "saved").unwrap();
        assert_eq!(layer.tui.mouse, Some(MouseMode::Capture));
        assert_eq!(layer.model.as_deref(), Some("b/y"));
        // non-canonical values are rejected at the writer
        let err = save_settings_to(&path, None, None, None, Some("bogus"), None).unwrap_err();
        assert!(err.contains("invalid [tui] mouse"), "{err}");
        assert!(
            Config::parse_layer(&std::fs::read_to_string(&path).unwrap(), "check")
                .unwrap()
                .tui
                .mouse
                == Some(MouseMode::Capture),
            "failed save leaves the layer untouched"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    use super::*;

    #[test]
    fn defaults_are_empty() {
        let c = Config::default();
        assert_eq!(c.effective_mode(), Mode::Allow);
        assert!(c.model.is_none());
        assert!(c.effective_mouse_capture(), "capture is the default mode");
    }

    #[test]
    fn mode_defaults_to_allow_but_explicit_still_wins() {
        assert_eq!(Config::default().effective_mode(), Mode::Allow);
        let ask = Config::parse_layer("mode = \"ask\"\n", "user").unwrap();
        assert_eq!(ask.effective_mode(), Mode::Ask);
        // pre-v0.5 spelling keeps parsing (old configs, old strands)
        let legacy = Config::parse_layer("mode = \"guarded\"\n", "user").unwrap();
        assert_eq!(legacy.effective_mode(), Mode::Ask);
    }

    #[test]
    fn layer_overlay_set_fields_win() {
        let mut base = Config::parse_layer("model = \"a/x\"\nmode = \"ask\"\n", "base").unwrap();
        let over = Config::parse_layer("mode = \"allow\"\n", "over").unwrap();
        base.overlay(over);
        assert_eq!(base.model.as_deref(), Some("a/x"));
        assert_eq!(base.effective_mode(), Mode::Allow);
    }

    /// CFG-03: arrays merge across layers. Priority-ordered keys
    /// (rules, model_pins, search, fallbacks, fallback filenames) put
    /// the more specific layer's entries FIRST; accumulate keys
    /// (hooks, allow lists, allow_write, lints, features) append with
    /// dedupe; mcp unions by name with the upper layer winning.
    #[test]
    fn arrays_merge_across_layers_with_priority_order() {
        let user = Config::parse_layer(
            "[[rules]]\ntool = \"bash\"\nverdict = \"allow\"\n\n[[search]]\nprovider = \"brave\"\napi_key_env = \"B\"\n\n[permissions]\nallow = [\"read\", \"bash\"]\n\n[features]\ndisable = [\"skills\"]\n\n[[mcp]]\nname = \"github\"\ncommand = \"old\"\n\n[[mcp]]\nname = \"local\"\ncommand = \"keep\"\n",
            "user",
        )
        .unwrap();
        let project = Config::parse_layer(
            "[[rules]]\ntool = \"bash\"\npattern = \"cargo *\"\nverdict = \"deny\"\n\n[[search]]\nprovider = \"tavily\"\napi_key_env = \"T\"\n\n[permissions]\nallow = [\"bash\"]\n\n[features]\ndisable = [\"agents\"]\n\n[[mcp]]\nname = \"github\"\ncommand = \"new\"\n",
            "project",
        )
        .unwrap();
        let mut cfg = user;
        cfg.overlay(project);
        // rules: the project (more specific) layer sorts first, so its
        // deny is evaluated before the user's blanket allow
        assert_eq!(cfg.rules.len(), 2);
        assert_eq!(cfg.rules[0].verdict, Verdict::Deny);
        assert_eq!(cfg.rules[1].verdict, Verdict::Allow);
        // search: project tavily wins the first-active slot
        assert_eq!(cfg.search[0].provider, "tavily");
        assert_eq!(cfg.search.len(), 2);
        // allow lists: union with dedupe
        assert_eq!(
            cfg.permissions.allow,
            vec!["read".to_string(), "bash".to_string()]
        );
        // features.disable: union with dedupe
        assert_eq!(
            cfg.features.disable,
            vec!["skills".to_string(), "agents".to_string()]
        );
        // mcp: union by name — the project's github definition wins,
        // the user's local server survives
        assert_eq!(cfg.mcp.len(), 2);
        assert_eq!(cfg.mcp[0].name, "github");
        assert_eq!(cfg.mcp[0].command.as_deref(), Some("new"));
        assert_eq!(cfg.mcp[1].name, "local");
    }

    #[test]
    fn unknown_key_rejected() {
        let err = Config::parse_layer("modle = \"a/x\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("user:"), "got: {err}");
        assert!(
            err.contains("unknown field") || err.contains("modle"),
            "got: {err}"
        );
    }

    /// Lote 8 (TOOL-14): keyless backends need no api_key_env, and
    /// `[[search.sites]]` rides inside its `[[search]]` entry. Strict
    /// TOML still rejects unknown keys at every level, including the
    /// new sites table.
    #[test]
    fn keyless_search_and_sites_parse_strictly() {
        let layer = Config::parse_layer(
            "[[search]]\nprovider = \"duckduckgo\"\n\n[[search.sites]]\nsite = \"docs.rs\"\n\n[[search]]\nprovider = \"searxng\"\nbase_url = \"https://searx.example.org\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(layer.search.len(), 2);
        let ddg = &layer.search[0];
        assert_eq!(ddg.provider, "duckduckgo");
        assert!(ddg.api_key_env.is_none(), "keyless backends omit the key");
        assert_eq!(ddg.sites.len(), 1);
        assert_eq!(ddg.sites[0].site, "docs.rs");
        assert_eq!(ddg.sites[0].handler, None, "handler defaults to auto");
        assert_eq!(
            layer.search[1].base_url.as_deref(),
            Some("https://searx.example.org")
        );
        // sites entries are strict too
        let err = Config::parse_layer(
            "[[search]]\nprovider = \"duckduckgo\"\n[[search.sites]]\nsite = \"docs.rs\"\nscraper = true\n",
            "user",
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unknown field") || err.contains("scraper"),
            "{err}"
        );
        // and so are providers
        let err = Config::parse_layer("[[search]]\nprovider = \"ddg\"\nkay = \"X\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unknown field") || err.contains("kay"),
            "{err}"
        );
    }

    /// A private `[[search]] base_url` is a user-authored setting: the
    /// provenance flag is set by `parse_user_layer` alone — a project
    /// layer keeps it off, TOML cannot set it, it never serializes, and
    /// it does not take part in equality (layer merges, config
    /// comparisons).
    #[test]
    fn search_base_url_provenance_rides_only_user_authored_layers() {
        const LAYER: &str =
            "[[search]]\nprovider = \"searxng\"\nbase_url = \"http://127.0.0.1:8888\"\n";
        let user = Config::parse_user_layer(LAYER, "user").unwrap();
        assert!(user.search[0].local_base_ok, "user layer: loopback allowed");
        let project = Config::parse_layer(LAYER, "project").unwrap();
        assert!(!project.search[0].local_base_ok, "project layer: refused");

        // the flag is not a config key: strict TOML rejects it
        let err = Config::parse_layer(
            "[[search]]\nprovider = \"searxng\"\nbase_url = \"http://127.0.0.1:8888\"\nlocal_base_ok = true\n",
            "user",
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unknown field") || err.contains("local_base_ok"),
            "{err}"
        );

        // never serialized: a layer written back out carries no trace
        let text = toml::to_string_pretty(&user).unwrap();
        assert!(!text.contains("local_base_ok"), "{text}");
        let back = Config::parse_layer(&text, "user").unwrap();
        assert!(!back.search[0].local_base_ok, "a round trip drops the flag");
        assert_eq!(back, user, "equality ignores the flag");
        assert_eq!(back.search[0], project.search[0]);

        // an overlay keeps each entry's provenance — the project layer
        // on top sorts first, the user's loopback entry stays allowed
        let mut merged = user;
        merged
            .overlay_checked(
                Config::parse_layer(
                    "[[search]]\nprovider = \"searxng\"\nbase_url = \"http://10.0.0.5:8888\"\n",
                    "project",
                )
                .unwrap(),
            )
            .unwrap();
        assert_eq!(merged.search.len(), 2);
        assert!(!merged.search[0].local_base_ok, "{:?}", merged.search);
        assert!(merged.search[1].local_base_ok, "{:?}", merged.search);
    }

    #[test]
    fn unknown_nested_key_rejected() {
        let err = Config::parse_layer("[roles]\ndefualt = \"a/x\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("defualt"), "got: {err}");
    }
    #[test]
    fn roles_parse_overlay_and_land_in_schema() {
        // both role selectors parse
        let c = Config::parse_layer("[roles]\ndefault = \"a/x\"\nfast = \"b/y@low\"\n", "user")
            .unwrap();
        assert_eq!(c.roles.default.as_deref(), Some("a/x"));
        assert_eq!(c.roles.fast.as_deref(), Some("b/y@low"));
        // empty table is valid: roles default to None
        let empty = Config::parse_layer("[roles]\n", "user").unwrap();
        assert_eq!(empty.roles, Roles::default());
        // layered overlay: set fields win, unset fields keep
        let mut base =
            Config::parse_layer("[roles]\ndefault = \"a/x\"\nfast = \"b/y\"\n", "base").unwrap();
        let over = Config::parse_layer("[roles]\nfast = \"c/z\"\n", "over").unwrap();
        base.overlay(over);
        assert_eq!(base.roles.default.as_deref(), Some("a/x"));
        assert_eq!(base.roles.fast.as_deref(), Some("c/z"));
        // unknown keys under [roles] hard-error (typo safety)
        let err = Config::parse_layer("[roles]\nfassst = \"b/y\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("fassst"), "got: {err}");
        // the editor schema exposes the roles table with both keys
        let schema = Config::schema_json().unwrap();
        assert!(schema.contains("\"Roles\""), "got: {schema}");
        let roles_part = schema.split("\"Roles\"").nth(1).expect("Roles definition");
        assert!(roles_part.contains("default"), "got: {roles_part}");
        assert!(roles_part.contains("fast"), "got: {roles_part}");
    }

    /// EXT-11: named roles via `[roles.extra.<name>]`, `@role`
    /// resolution, old-config compatibility, and router parsing.
    #[test]
    fn roles_extra_and_virtual_models_parse_overlay_and_resolve() {
        // existing configs keep parsing byte-identically
        let c =
            Config::parse_layer("[roles]\ndefault = \"a/x\"\nfast = \"b/y\"\n", "user").unwrap();
        assert!(c.roles.extra.is_empty());
        // named roles: [roles.extra.<name>] = "selector"
        let c = Config::parse_layer(
            "[roles]\ndefault = \"a/x\"\nfast = \"b/y@low\"\n\n[roles.extra]\nreview = \"r/r\"\n\"deep.name\" = \"c/z\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.roles.extra.get("review").map(String::as_str), Some("r/r"));
        assert_eq!(
            c.roles.extra.get("deep.name").map(String::as_str),
            Some("c/z")
        );
        // resolution: @default/@fast read the built-ins, others read extra
        assert_eq!(c.roles.resolve("@default"), Some("a/x"));
        assert_eq!(c.roles.resolve("@fast"), Some("b/y@low"));
        assert_eq!(c.roles.resolve("@review"), Some("r/r"));
        assert_eq!(c.roles.resolve("@deep.name"), Some("c/z"));
        // unknown @names and bare selectors stay literal (None)
        assert_eq!(c.roles.resolve("@nope"), None);
        assert_eq!(c.roles.resolve("a/x"), None);
        assert_eq!(c.roles.resolve("@"), None);
        // overlay merges extra by name, upper layer wins
        let mut base =
            Config::parse_layer("[roles.extra]\nreview = \"b/y\"\nother = \"d/w\"\n", "base")
                .unwrap();
        let over = Config::parse_layer("[roles.extra]\nreview = \"c/z\"\n", "over").unwrap();
        base.overlay(over);
        assert_eq!(
            base.roles.extra.get("review").map(String::as_str),
            Some("c/z")
        );
        assert_eq!(
            base.roles.extra.get("other").map(String::as_str),
            Some("d/w")
        );
        // a typo directly under [roles] is STILL a hard error (the
        // explicit extra table keeps deny_unknown_fields useful)
        let err = Config::parse_layer("[roles]\nrevew = \"b/y\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("revew"), "got: {err}");
        // virtual routers: table + strategy (default round_robin)
        let c = Config::parse_layer(
            "[virtual_models.fleet]\nmodels = [\"a/x\", \"b/y@low\"]\n\n[virtual_models.backup]\nmodels = [\"c/z\"]\nstrategy = \"failover\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(
            c.virtual_models["fleet"].effective_strategy(),
            RouterStrategy::RoundRobin
        );
        assert_eq!(c.virtual_models["fleet"].models, ["a/x", "b/y@low"]);
        assert_eq!(
            c.virtual_models["backup"].effective_strategy(),
            RouterStrategy::Failover
        );
        // routers merge by name across layers
        let mut base =
            Config::parse_layer("[virtual_models.a]\nmodels = [\"a/x\"]\n", "base").unwrap();
        let over = Config::parse_layer(
            "[virtual_models.a]\nmodels = [\"b/y\"]\n\n[virtual_models.b]\nmodels = [\"c/z\"]\n",
            "over",
        )
        .unwrap();
        base.overlay(over);
        assert_eq!(base.virtual_models["a"].models, ["b/y"]);
        assert_eq!(base.virtual_models["b"].models, ["c/z"]);
        // validation: empty router and non-selector members are startup errors
        let err = Config::parse_layer("[virtual_models.a]\nmodels = []\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("at least one entry"), "got: {err}");
        let err = Config::parse_layer("[virtual_models.a]\nmodels = [\"noslash\"]\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("not a model selector"), "got: {err}");
        // the schema exposes the new surfaces
        let schema = Config::schema_json().unwrap();
        for key in [
            "extra",
            "virtual_models",
            "strategy",
            "round_robin",
            "failover",
        ] {
            assert!(schema.contains(&format!("\"{key}\"")), "schema lost {key}");
        }
    }

    #[test]
    fn env_shaped_layer_parses() {
        // what the CLI builds from KA_MODEL/KA_MODE before overlaying
        let c =
            Config::parse_layer("model = \"openai/gpt-5.1\"\nmode = \"allow\"\n", "env").unwrap();
        assert_eq!(c.model.as_deref(), Some("openai/gpt-5.1"));
        assert_eq!(c.effective_mode(), Mode::Allow);
    }

    #[test]
    fn rules_parse_and_match_shape() {
        let c = Config::parse_layer(
            "[[rules]]\ntool = \"bash\"\npattern = \"cargo *\"\nverdict = \"allow\"\n\n[[rules]]\ntool = \"write\"\nverdict = \"deny\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.rules.len(), 2);
        assert_eq!(c.rules[0].verdict, Verdict::Allow);
        assert_eq!(c.rules[1].pattern, None);
        assert_eq!(c.rules[1].verdict, Verdict::Deny);
        // unknown verdict rejected
        let bad = Config::parse_layer("[[rules]]\ntool = \"bash\"\nverdict = \"maybe\"\n", "user");
        assert!(bad.is_err());
    }

    #[test]
    fn hooks_parse() {
        let c = Config::parse_layer(
            "[[hooks]]\nevent = \"pre_tool_use\"\ntool = \"bash\"\ncommand = \"guard.sh\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.hooks.len(), 1);
        assert_eq!(c.hooks[0].event, HookEvent::PreToolUse);
        assert_eq!(c.hooks[0].tool.as_deref(), Some("bash"));
        let stop = Config::parse_layer(
            "[[hooks]]\nevent = \"stop\"\ncommand = \"notify.sh\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(stop.hooks[0].event, HookEvent::Stop);
        assert!(stop.hooks[0].tool.is_none());
        let bad = Config::parse_layer("[[hooks]]\nevent = \"whenever\"\ncommand = \"x\"\n", "u");
        assert!(bad.is_err());
    }

    #[test]
    fn lsp_parses_and_overlays() {
        let c = Config::parse_layer(
            "[lsp]\nenable = true\n[lsp.commands]\nrust = \"rust-analyzer\"\npython = \"pyright-langserver --stdio\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.lsp.enable, Some(true));
        let commands = c.lsp.commands.as_ref().expect("commands");
        assert_eq!(commands.len(), 2);
        assert_eq!(commands["rust"], "rust-analyzer");
        // empty upper layer keeps the lower layer's table; set wins
        let mut base = c.clone();
        base.overlay(Config::parse_layer("[lsp]\nenable = false\n", "over").unwrap());
        assert_eq!(base.lsp.enable, Some(false));
        assert_eq!(base.lsp.commands.as_ref().expect("kept").len(), 2);
        base.overlay(Config::parse_layer("[lsp.commands]\nrust = \"ra\"\n", "over2").unwrap());
        assert_eq!(base.lsp.commands.as_ref().expect("replaced")["rust"], "ra");
        // unknown keys hard-error
        let err = Config::parse_layer("[lsp]\nenabled = true\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("enabled"), "got: {err}");
    }

    #[test]
    fn sandbox_mode_overlays() {
        let mut base = Config::default();
        base.overlay(Config::parse_layer("[sandbox]\nmode = \"fs\"\n", "project").unwrap());
        assert_eq!(
            base.sandbox.to_policy_config().mode.as_deref(),
            Some("fs"),
            "project [sandbox] must survive the overlay merge"
        );
    }

    #[test]
    fn sandbox_net_domains_overlay_and_reach_policy() {
        // PERM-03: the domain lists parse, merge (deduped) across layers,
        // and land in the resolved fs policy's NetDomains
        let mut base = Config::default();
        base.overlay(
            Config::parse_layer(
                "[sandbox]\nmode = \"fs\"\nnet_allow_domains = [\"api.github.com\", \"*.corp.example\"]\nnet_deny_domains = [\"evil.example\"]\n",
                "user",
            )
            .unwrap(),
        );
        base.overlay(
            Config::parse_layer(
                "[sandbox]\nnet_allow_domains = [\"api.github.com\", \"raw.githubusercontent.com\"]\n",
                "project",
            )
            .unwrap(),
        );
        assert_eq!(
            base.sandbox.net_allow_domains,
            vec![
                "api.github.com".to_string(),
                "*.corp.example".to_string(),
                "raw.githubusercontent.com".to_string(),
            ],
            "user + project lists merge deduped"
        );
        assert_eq!(
            base.sandbox.net_deny_domains,
            vec!["evil.example".to_string()],
            "deny list survives the overlay"
        );
        let policy_cfg = base.sandbox.to_policy_config();
        assert_eq!(policy_cfg.net_allow_domains.len(), 3);
        assert_eq!(policy_cfg.net_deny_domains.len(), 1);
        // the resolved policy carries both lists through to the proxy
        let dir = std::env::temp_dir().join(format!("ka-cfg-domains-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let policy = ka_sandbox::policy_from_config(&policy_cfg, &dir).unwrap();
        let net = policy.net_domains().expect("fs policy carries domains");
        assert_eq!(net.allow.len(), 3);
        assert_eq!(net.deny, vec!["evil.example"]);
        assert!(net.is_restricted());
        // an fs policy WITHOUT lists stays unrestricted (proxy inert)
        let plain = ka_sandbox::SandboxConfig {
            mode: Some("fs".into()),
            ..Default::default()
        };
        let policy = ka_sandbox::policy_from_config(&plain, &dir).unwrap();
        assert!(!policy.net_domains().unwrap().is_restricted());
        assert!(
            matches!(
                policy,
                ka_sandbox::Policy::Fs {
                    protect_git_internals: true,
                    ..
                }
            ),
            "protect_git_internals defaults to true"
        );
        // explicit protect_git_internals = false survives TOML parse + overlay
        let mut git_cfg = Config::default();
        git_cfg.overlay(
            Config::parse_layer(
                "[sandbox]\nmode = \"fs\"\nprotect_git_internals = false\n",
                "project",
            )
            .unwrap(),
        );
        assert_eq!(git_cfg.sandbox.protect_git_internals, Some(false));
        let git_policy =
            ka_sandbox::policy_from_config(&git_cfg.sandbox.to_policy_config(), &dir).unwrap();
        assert!(
            matches!(
                git_policy,
                ka_sandbox::Policy::Fs {
                    protect_git_internals: false,
                    ..
                }
            ),
            "protect_git_internals = false propagates through to Policy::Fs"
        );
        // strict TOML still rejects unknown keys under [sandbox]
        assert!(
            Config::parse_layer("[sandbox]\nunknown_git_key = true\n", "project").is_err(),
            "unknown [sandbox] keys must fail strict TOML"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_documented_setting_survives_the_overlay() {
        // regression for the overlay-drop class of bug (sandbox,
        // spend_usd, [[search]], tools.web, and [tui] were each silently
        // dropped at some point): parse one layer carrying every
        // previously-dropped knob and assert it reaches the merged cfg
        let mut cfg = Config::default();
        cfg.overlay(
            Config::parse_layer(
                "project_doc_fallback_filenames = [\"CONTEXT.md\"]\n\n[guards]\nspend_usd = 2.5\ncontext_pct = 80\n\n[[search]]\nprovider = \"tavily\"\napi_key_env = \"TAVILY_KEY\"\n\n[tools.bash]\noutput_filter = false\n\n[tools.read]\nline_hashes = false\n\n[tools.web]\nallow_private_hosts = true\n\n[tools.mcp]\ndiscovery = \"lazy\"\n\n[context]\ncache_firewall = false\n\n[code]\ninteractive_asks = true\n\n[routing]\nexplore_effort = \"low\"\nedit_effort = \"medium\"\ndebug_effort = \"high\"\n\n[routing.escalate]\nto = \"openai/gpt-5.1@high\"\non = [\"doom_loop\", \"verify_fail_streak:2\"]\nreturn_on = \"verify_pass\"\nmax_escalations = 2\n\n[tui]\nheader_glyph = \"*\"\nbell = false\nnotify = \"notify-send ka done\"\nherdr = true\n\n[verify]\ntest = \"cargo test\"\nrequire_fresh_pass = true\nmax_honesty_retries = 2\n\n[[verify.lints]]\npattern = \"*.rs\"\ncommand = \"rustfmt --check {file}\"\n\n[features]\ndisable = [\"agents\", \"mcp:github\"]\nallow = [\"read\", \"grep\"]\n\n[prompt]\nidentity_file = \"/tmp/IDENTITY.md\"\nidentity_inline = \"You are Ka, personal agent.\"\n\n[lsp]\nwrite_through = true\n\n[debug]\nenable = true\n\n[debug.adapters]\ncodelldb = \"/opt/codelldb/adapter\"\n\n[history]\npersistence = \"none\"\nmax_bytes = 65536\n\n[[model_pins]]\npath = \"projects/ka/*\"\nmodel = \"openai/gpt-5.1@high\"\n",
                "project",
            )
                .unwrap(),
        );
        assert_eq!(cfg.guards.spend_usd, Some(2.5), "spend guard is live");
        assert_eq!(cfg.guards.context_pct, Some(80));
        assert_eq!(cfg.search.len(), 1, "[[search]] provider survives");
        assert_eq!(
            cfg.tools.web.allow_private_hosts,
            Some(true),
            "web private-host policy survives"
        );
        assert_eq!(cfg.tui.header_glyph.as_deref(), Some("*"));
        // the newer knob classes survive the same way
        assert!(cfg.effective_mcp_lazy(), "[tools.mcp] discovery survives");
        assert!(!cfg.effective_bell(), "[tui] bell survives");
        assert_eq!(
            cfg.tui.notify.as_deref(),
            Some("notify-send ka done"),
            "[tui] notify survives"
        );
        assert_eq!(cfg.tui.herdr, Some(true), "[tui] herdr survives");
        assert_eq!(
            cfg.prompt.identity_file.as_deref(),
            Some("/tmp/IDENTITY.md"),
            "[prompt] identity_file survives"
        );
        assert_eq!(
            cfg.verify.test.as_deref(),
            Some("cargo test"),
            "[verify] test survives"
        );
        assert_eq!(
            cfg.verify.require_fresh_pass,
            Some(true),
            "[verify] require_fresh_pass survives"
        );
        assert_eq!(
            cfg.verify.max_honesty_retries,
            Some(2),
            "[verify] max_honesty_retries survives"
        );
        assert_eq!(cfg.verify.lints.len(), 1, "[[verify.lints]] survive");
        assert_eq!(
            cfg.features.disable,
            vec!["agents".to_string(), "mcp:github".to_string()],
            "[features] disable survives the overlay"
        );
        assert_eq!(
            cfg.lsp.write_through,
            Some(true),
            "[lsp] write_through survives the overlay"
        );
        assert_eq!(
            cfg.debug.enable,
            Some(true),
            "[debug] enable survives the overlay"
        );
        assert_eq!(
            cfg.debug
                .adapters
                .as_ref()
                .and_then(|a| a.get("codelldb"))
                .map(String::as_str),
            Some("/opt/codelldb/adapter"),
            "[debug] adapters survive the overlay"
        );
        assert_eq!(
            cfg.prompt.identity_inline.as_deref(),
            Some("You are Ka, personal agent."),
            "[prompt] identity_inline survives the overlay"
        );
        assert_eq!(
            cfg.effective_history_persistence(),
            HistoryPersistence::None,
            "[history] persistence survives the overlay"
        );
        assert!(
            !cfg.effective_bash_output_filter(),
            "[tools.bash] output_filter survives the overlay"
        );
        assert!(
            !cfg.effective_read_line_hashes(),
            "[tools.read] line_hashes survives the overlay"
        );
        assert!(
            !cfg.effective_cache_firewall(),
            "[context] cache_firewall survives the overlay"
        );
        assert_eq!(
            cfg.code.interactive_asks,
            Some(true),
            "[code] interactive_asks survives the overlay"
        );
        assert_eq!(
            cfg.routing.explore_effort,
            Some(Effort::Low),
            "[routing] explore_effort survives the overlay"
        );
        assert_eq!(
            cfg.routing.escalate.to.as_deref(),
            Some("openai/gpt-5.1@high"),
            "[routing.escalate] to survives the overlay"
        );
        assert_eq!(
            cfg.routing.verify_fail_threshold(),
            Some(2),
            "[routing.escalate] on survives the overlay"
        );
        assert_eq!(
            cfg.effective_history_max_bytes(),
            Some(65536),
            "[history] max_bytes survives the overlay"
        );
        assert_eq!(
            cfg.effective_model_for(std::path::Path::new("/home/me/projects/ka/sub")),
            Some("openai/gpt-5.1@high".to_string()),
            "[[model_pins]] survive the overlay and match"
        );
        assert_eq!(
            cfg.features.allow,
            vec!["read".to_string(), "grep".to_string()],
            "[features] allow survives the overlay"
        );
        assert_eq!(
            cfg.project_doc_fallback_filenames,
            vec!["CONTEXT.md".to_string()],
            "project_doc_fallback_filenames survive the overlay"
        );
    }

    #[test]
    fn schema_emits() {
        let schema = Config::schema_json().unwrap();
        assert!(schema.contains("\"Config\""), "got: {schema}");
    }

    #[test]
    fn bash_background_threshold_defaults_overlays_and_rejects_unknown() {
        // default 30000 when absent everywhere
        assert_eq!(
            Config::default().effective_bash_background_after_ms(),
            DEFAULT_BACKGROUND_AFTER_MS
        );
        // set + layered overlay (set fields win)
        let mut base =
            Config::parse_layer("[tools.bash]\nbackground_after_ms = 1000\n", "base").unwrap();
        assert_eq!(base.effective_bash_background_after_ms(), 1000);
        let over =
            Config::parse_layer("[tools.bash]\nbackground_after_ms = 250\n", "over").unwrap();
        base.overlay(over);
        assert_eq!(base.effective_bash_background_after_ms(), 250);
        // unset upper layer keeps the lower layer's value
        let lower =
            Config::parse_layer("[tools.bash]\nbackground_after_ms = 1000\n", "lower").unwrap();
        let mut merged = Config::default();
        merged.overlay(lower);
        assert_eq!(merged.effective_bash_background_after_ms(), 1000);
        // unknown keys still hard-error
        let err = Config::parse_layer("[tools.bash]\nbackground_after_sec = 1\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("background_after_sec"), "got: {err}");
        let err = Config::parse_layer("[tools]\nbashh = {}\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("bashh"), "got: {err}");
    }

    #[test]
    fn schema_contains_background_after_ms() {
        let schema = Config::schema_json().unwrap();
        assert!(schema.contains("background_after_ms"), "got: {schema}");
        assert!(schema.contains("output_filter"), "got: {schema}");
    }

    #[test]
    fn bash_output_filter_defaults_overlays_posture_and_rejects_unknown() {
        // default true in both standard and minimal postures
        assert!(Config::default().effective_bash_output_filter());
        let min = Config::parse_layer("posture = \"minimal\"\n", "user").unwrap();
        assert!(min.effective_bash_output_filter());

        // explicit override survives overlay; unset upper keeps lower
        let mut base =
            Config::parse_layer("[tools.bash]\noutput_filter = false\n", "base").unwrap();
        assert!(!base.effective_bash_output_filter());
        base.overlay(
            Config::parse_layer("[tools.bash]\nbackground_after_ms = 500\n", "over").unwrap(),
        );
        assert!(!base.effective_bash_output_filter());
        base.overlay(Config::parse_layer("[tools.bash]\noutput_filter = true\n", "top").unwrap());
        assert!(base.effective_bash_output_filter());

        // strict TOML rejects typos under [tools.bash]
        let err = Config::parse_layer("[tools.bash]\noutput_filters = true\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("output_filters"), "got: {err}");
    }

    #[test]
    fn verify_parses_and_overlays() {
        let c = Config::parse_layer(
            "[verify]\ntest = \"cargo test\"\n\n[[verify.lints]]\npattern = \"*.rs\"\ncommand = \"rustfmt --check {file}\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.verify.test.as_deref(), Some("cargo test"));
        assert_eq!(c.verify.lints.len(), 1);
        assert_eq!(c.verify.lints[0].pattern, "*.rs");
        // set-field overlay: test replaced, empty lints keep lower layer
        let mut base = c;
        base.overlay(Config::parse_layer("[verify]\ntest = \"npm test\"\n", "over").unwrap());
        assert_eq!(base.verify.test.as_deref(), Some("npm test"));
        assert_eq!(base.verify.lints.len(), 1, "lints survive an unset layer");
        base.overlay(
            Config::parse_layer(
                "[[verify.lints]]\npattern = \"*.ts\"\ncommand = \"tsc --noEmit\"\n",
                "over2",
            )
            .unwrap(),
        );
        // CFG-03: lints accumulate — both rules run, upper layer last
        assert_eq!(base.verify.lints.len(), 2, "lints merge across layers");
        assert_eq!(base.verify.lints[0].pattern, "*.rs");
        assert_eq!(base.verify.lints[1].pattern, "*.ts");
        // defaults for honesty guard knobs
        assert!(!Config::default().verify.effective_require_fresh_pass());
        assert_eq!(
            Config::default().verify.effective_max_honesty_retries(),
            DEFAULT_VERIFY_MAX_HONESTY_RETRIES
        );
        // strict TOML parse + overlay for require_fresh_pass & max_honesty_retries
        let strict = Config::parse_layer(
            "[verify]\ntest = \"cargo test\"\nrequire_fresh_pass = true\nmax_honesty_retries = 2\n",
            "project",
        )
        .unwrap();
        assert!(strict.verify.effective_require_fresh_pass());
        assert_eq!(strict.verify.effective_max_honesty_retries(), 2);
        base.overlay(strict);
        assert!(base.verify.effective_require_fresh_pass());
        assert_eq!(base.verify.effective_max_honesty_retries(), 2);
        // unset upper layer preserves lower honesty settings
        base.overlay(Config::parse_layer("[verify]\ntest = \"pytest\"\n", "top").unwrap());
        assert_eq!(base.verify.test.as_deref(), Some("pytest"));
        assert!(base.verify.effective_require_fresh_pass());
        assert_eq!(base.verify.effective_max_honesty_retries(), 2);
        // unknown keys hard-error
        let err = Config::parse_layer("[verify]\ntests = \"x\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("tests"), "got: {err}");
        let err = Config::parse_layer("[verify]\nrequire_fresh = true\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("require_fresh"), "got: {err}");
        let err = Config::parse_layer("[[verify.lints]]\npattern = \"*.rs\"\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("command"), "got: {err}");
    }

    #[test]
    fn pokes_default_parse_overlay_schema() {
        // default: 3 rounds per user prompt
        assert_eq!(Config::default().effective_pokes_max(), 3);
        let c = Config::parse_layer("[pokes]\nmax = 0\n", "user").unwrap();
        assert_eq!(c.pokes.max, Some(0));
        // a bare [pokes] header parses (serde default on the table)
        assert_eq!(
            Config::parse_layer("[pokes]\n", "user").unwrap().pokes.max,
            None
        );
        // layering: an upper layer that sets max wins; an unset layer
        // keeps the lower value (the disable must survive layering)
        let mut base = c;
        base.overlay(Config::default());
        assert_eq!(
            base.effective_pokes_max(),
            0,
            "explicit 0 survives an unset layer"
        );
        base.overlay(Config::parse_layer("[pokes]\nmax = 1\n", "proj").unwrap());
        assert_eq!(base.effective_pokes_max(), 1, "upper layer wins");
        // unknown keys hard-error
        let err = Config::parse_layer("[pokes]\nmaximum = 1\n", "user")
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("unknown field") && err.contains("maximum"),
            "{err}"
        );
        // strict [pokes] lands in the JSON schema
        let schema = Config::schema_json().unwrap();
        assert!(schema.contains("pokes"), "got: {schema}");
    }

    #[test]
    fn model_pins_parse_first_match_suffix_and_overlay() {
        // no pins: no pin model anywhere
        assert_eq!(
            Config::default().effective_model_for(std::path::Path::new("/")),
            None
        );
        let c = Config::parse_layer(
            "[[model_pins]]\npath = \"projects/ka/*\"\nmodel = \"openai/gpt-5.1@high\"\n\n[[model_pins]]\npath = \"/home/me/work/*\"\nmodel = \"anthropic/claude-opus-4\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.model_pins.len(), 2);
        // first match wins: `/home/me/work/x` matches the second pin —
        // and would match a suffix view of the first? no: `projects/ka/*`
        // can never suffix-match `work/x`
        assert_eq!(
            c.effective_model_for(std::path::Path::new("/home/me/work/x")),
            Some("anthropic/claude-opus-4".to_string())
        );
        // suffix match: `projects/ka/*` matches a subdirectory path
        assert_eq!(
            c.effective_model_for(std::path::Path::new("/home/me/projects/ka/sub/dir")),
            Some("openai/gpt-5.1@high".to_string())
        );
        // listed order decides when both globs match
        let both = Config::parse_layer(
            "[[model_pins]]\npath = \"*ka*\"\nmodel = \"a/first\"\n\n[[model_pins]]\npath = \"projects/*\"\nmodel = \"b/second\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(
            both.effective_model_for(std::path::Path::new("/home/me/projects/ka")),
            Some("a/first".to_string()),
            "the FIRST matching pin wins"
        );
        // nothing matches → None (the configured model stands)
        assert_eq!(
            c.effective_model_for(std::path::Path::new("/opt/other")),
            None
        );
        // a pin row missing either key is a strict error
        assert!(Config::parse_layer("[[model_pins]]\npath = \"x\"\n", "u").is_err());
        assert!(Config::parse_layer("[[model_pins]]\nmodel = \"a/x\"\n", "u").is_err());
        // unknown keys hard-error
        let err = Config::parse_layer(
            "[[model_pins]]\npath = \"x\"\nmodel = \"a/x\"\nglob = \"y\"\n",
            "u",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("glob"), "{err}");
        // overlay (CFG-03): arrays merge — an empty layer keeps the
        // lower pins; an upper layer's pins sort FIRST (first-match
        // priority) and both survive
        let mut base = c;
        base.overlay(Config::default());
        assert_eq!(base.model_pins.len(), 2, "empty layer keeps pins");
        base.overlay(
            Config::parse_layer(
                "[[model_pins]]\npath = \"sandbox/*\"\nmodel = \"c/third\"\n",
                "o",
            )
            .unwrap(),
        );
        assert_eq!(base.model_pins.len(), 3, "upper pins merge in");
        assert_eq!(
            base.model_pins[0].path, "sandbox/*",
            "upper-layer pins sort first"
        );
        assert_eq!(
            base.effective_model_for(std::path::Path::new("sandbox/deep")),
            Some("c/third".to_string())
        );
        assert_eq!(
            base.effective_model_for(std::path::Path::new("/home/me/work/x")),
            Some("anthropic/claude-opus-4".to_string()),
            "lower-layer pins still match after the merge"
        );
        // the schema documents the table
        let schema = Config::schema_json().unwrap();
        assert!(
            schema.contains("ModelPin") && schema.contains("model_pins"),
            "{schema}"
        );
    }

    #[test]
    fn history_table_parses_strictly_and_overlays() {
        // defaults: persist everything, no byte ceiling
        assert_eq!(
            Config::default().effective_history_persistence(),
            HistoryPersistence::All
        );
        assert_eq!(Config::default().effective_history_max_bytes(), None);
        // both spellings parse
        let c = Config::parse_layer(
            "[history]\npersistence = \"none\"\nmax_bytes = 1048576\n",
            "u",
        )
        .unwrap();
        assert_eq!(c.effective_history_persistence(), HistoryPersistence::None);
        assert_eq!(c.effective_history_max_bytes(), Some(1048576));
        assert_eq!(
            Config::parse_layer("[history]\npersistence = \"all\"\n", "u")
                .unwrap()
                .effective_history_persistence(),
            HistoryPersistence::All
        );
        // a bare [history] header is valid (serde default on the table)
        let empty = Config::parse_layer("[history]\n", "u").unwrap();
        assert_eq!(empty.history, History::default());
        // typo'd value and unknown keys are hard errors (strict TOML)
        assert!(Config::parse_layer("[history]\npersistence = \"off\"\n", "u").is_err());
        let err = Config::parse_layer("[history]\npersist = \"none\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("persist"), "{err}");
        // layering: explicit values survive an unset layer, upper layers win
        let mut base = c;
        base.overlay(Config::default());
        assert_eq!(
            base.effective_history_persistence(),
            HistoryPersistence::None,
            "explicit none survives an unset layer"
        );
        base.overlay(Config::parse_layer("[history]\nmax_bytes = 10\n", "proj").unwrap());
        assert_eq!(
            base.effective_history_persistence(),
            HistoryPersistence::None,
            "unset upper field keeps the lower value"
        );
        assert_eq!(
            base.effective_history_max_bytes(),
            Some(10),
            "upper layer wins"
        );
        // documented in the schema
        let schema = Config::schema_json().unwrap();
        assert!(
            schema.contains("HistoryPersistence") && schema.contains("max_bytes"),
            "{schema}"
        );
    }

    #[test]
    fn fallback_filenames_parse_overlay_and_schema() {
        // default empty
        assert!(Config::default().project_doc_fallback_filenames.is_empty());
        let c = Config::parse_layer(
            "project_doc_fallback_filenames = [\"CONTEXT.md\", \".cursorrules\"]\n",
            "u",
        )
        .unwrap();
        assert_eq!(
            c.project_doc_fallback_filenames,
            vec!["CONTEXT.md".to_string(), ".cursorrules".to_string()]
        );
        // overlay (CFG-03): merge — upper names sort first, lower names
        // survive (dedupe keeps single occurrences)
        let mut base = c;
        base.overlay(Config::default());
        assert_eq!(base.project_doc_fallback_filenames.len(), 2);
        base.overlay(
            Config::parse_layer(
                "project_doc_fallback_filenames = [\"NOTES.md\", \"CONTEXT.md\"]\n",
                "p",
            )
            .unwrap(),
        );
        assert_eq!(
            base.project_doc_fallback_filenames,
            vec![
                "NOTES.md".to_string(),
                "CONTEXT.md".to_string(),
                ".cursorrules".to_string()
            ],
            "upper first, dedupe keeps CONTEXT.md once"
        );
        // wrong type is a hard error
        assert!(
            Config::parse_layer("project_doc_fallback_filenames = \"CONTEXT.md\"\n", "u").is_err()
        );
        // documented in the schema
        let schema = Config::schema_json().unwrap();
        assert!(
            schema.contains("project_doc_fallback_filenames"),
            "got: {schema}"
        );
    }

    #[test]
    fn identity_inline_parses_and_overlays() {
        // set + layered overlay (set fields win)
        let c = Config::parse_layer("[prompt]\nidentity_inline = \"You are Ka.\"\n", "u").unwrap();
        assert_eq!(c.prompt.identity_inline.as_deref(), Some("You are Ka."));
        let mut base = c;
        base.overlay(Config::parse_layer("[prompt]\nidentity_inline = \"Other.\"\n", "o").unwrap());
        assert_eq!(base.prompt.identity_inline.as_deref(), Some("Other."));
        // unset upper layer keeps the lower value
        base.overlay(
            Config::parse_layer("[prompt]\nidentity_file = \"/tmp/ID.md\"\n", "o2").unwrap(),
        );
        assert_eq!(base.prompt.identity_inline.as_deref(), Some("Other."));
        // unknown keys under [prompt] hard-error
        let err = Config::parse_layer("[prompt]\nidentity_text = \"x\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("identity_text"), "{err}");
        // documented in the schema
        assert!(Config::schema_json().unwrap().contains("identity_inline"));
    }

    #[test]
    fn save_settings_writes_schema_sidecar_and_directive() {
        let dir = std::env::temp_dir().join(format!("ka-cfg-schema-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ka.toml");
        save_settings_to(&path, Some("a/x"), None, None, None, None).unwrap();
        // the directive is the first line and the sidecar exists
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(
            text.starts_with("#:schema ka.schema.json\n"),
            "directive prepended as line one: {text:?}"
        );
        let schema_path = dir.join("ka.schema.json");
        let schema = std::fs::read_to_string(&schema_path).unwrap();
        serde_json::from_str::<serde_json::Value>(&schema)
            .expect("the sidecar is valid JSON schema");
        // the directive is a plain TOML comment: strict parse round-trips
        let layer = Config::parse_layer(&text, "roundtrip").unwrap();
        assert_eq!(layer.model.as_deref(), Some("a/x"));
        // a second save rewrites from scratch: still exactly one directive
        save_settings_to(&path, Some("b/y"), None, None, None, None).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text.matches("#:schema").count(),
            1,
            "no directive duplication across saves: {text:?}"
        );
        let layer = Config::parse_layer(&text, "roundtrip2").unwrap();
        assert_eq!(layer.model.as_deref(), Some("b/y"));
        // a differently-named toml gets its own stem in the directive
        let other = dir.join("custom.toml");
        save_settings_to(&other, None, None, None, None, None).unwrap();
        let text = std::fs::read_to_string(&other).unwrap();
        assert!(
            text.starts_with("#:schema custom.schema.json\n"),
            "{text:?}"
        );
        assert!(dir.join("custom.schema.json").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------------ Lote 9: permissions

    /// PERM-01: `[permissions.profiles.<name>]` parse, `extends`
    /// resolution (own rules first), activation error surface, and the
    /// exact `effective_rules` gate order (profile ahead of [[rules]]).
    #[test]
    fn permission_profiles_parse_extend_activate_and_order() {
        let c = Config::parse_layer(
            r#"
[[rules]]
tool = "bash"
pattern = "cargo *"
verdict = "allow"

[permissions]
profile = "strict"

[permissions.profiles.strict]
extends = "base"
rules = [
  { tool = "bash", pattern = "rm -rf *", verdict = "deny" },
]

[permissions.profiles.base]
rules = [
  { tool = "bash", pattern = "git *", verdict = "ask" },
]
"#,
            "user",
        )
        .unwrap();
        assert_eq!(c.permissions.profile.as_deref(), Some("strict"));
        // gate order: strict's own rules, then base's (extends, one
        // chain), then the global [[rules]]
        let rules = c.effective_rules();
        assert_eq!(rules.len(), 3, "{rules:?}");
        assert_eq!(rules[0].pattern.as_deref(), Some("rm -rf *"));
        assert_eq!(rules[1].pattern.as_deref(), Some("git *"));
        assert_eq!(rules[2].pattern.as_deref(), Some("cargo *"));
        // the same matching the gate uses, driven through the pub fn
        // (shipped semantics: the first rule naming the tool decides)
        assert_eq!(
            evaluate_rules(&rules, "bash", "rm -rf /tmp/x"),
            Some(Verdict::Deny),
            "profile rules outrank the global [[rules]]"
        );
        assert_eq!(evaluate_rules(&rules, "bash", "make all"), None);
        assert_eq!(
            evaluate_rules(&rules[1..], "bash", "git status"),
            Some(Verdict::Ask),
            "the inherited parent rule applies when first"
        );

        // no profile: exactly the global rules
        let plain =
            Config::parse_layer("[[rules]]\ntool = \"write\"\nverdict = \"deny\"\n", "u").unwrap();
        assert_eq!(plain.effective_rules().len(), 1);

        // unknown activation name is a config error naming the profile
        let err = Config::parse_layer("[permissions]\nprofile = \"ghost\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("ghost"), "{err}");

        // unknown extends is a config error naming the parent
        let err = Config::parse_layer(
            "[permissions]\nprofile = \"a\"\n\n[permissions.profiles.a]\nextends = \"ghost\"\n",
            "u",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("ghost"), "{err}");

        // a cycle is a config error
        let err = Config::parse_layer(
            "[permissions]\nprofile = \"a\"\n\n[permissions.profiles.a]\nextends = \"b\"\n\n[permissions.profiles.b]\nextends = \"a\"\n",
            "u",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("cycle"), "{err}");

        // unknown keys under a profile hard-error (strict shape)
        let err = Config::parse_layer("[permissions.profiles.a]\npattern = \"x\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("pattern") || err.contains("unknown"), "{err}");

        // profiles merge across layers (union by name, upper wins)
        let mut merged = c;
        merged.overlay(
            Config::parse_layer(
                "[permissions.profiles.strict]\nrules = [{ tool = \"write\", verdict = \"ask\" }]\n\n[permissions.profiles.extra]\nrules = [{ tool = \"read\", verdict = \"deny\" }]\n",
                "project",
            )
            .unwrap(),
        );
        assert_eq!(merged.permissions.profiles.len(), 3, "union by name");
        assert_eq!(
            merged.permissions.profiles["strict"].rules.len(),
            1,
            "upper layer replaces the profile wholesale"
        );
        assert_eq!(
            merged.effective_rules().first().map(|r| r.tool.clone()),
            Some("write".into()),
            "activated profile picks up the upper layer's rules"
        );
    }

    /// PERM-06: `evaluate_rules` is the gate's matcher — first matching
    /// rule wins (both tool and pattern must match; a pattern-less rule
    /// always matches). Web tools use host semantics.
    #[test]
    fn evaluate_rules_matches_first_and_web_hosts() {
        let rules = vec![
            Rule {
                tool: "web_fetch".into(),
                pattern: Some("evil.example".into()),
                verdict: Verdict::Deny,
                incident: None,
                expires_after_model: None,
            },
            Rule {
                tool: "web_fetch".into(),
                pattern: None,
                verdict: Verdict::Ask,
                incident: None,
                expires_after_model: None,
            },
        ];
        assert_eq!(
            evaluate_rules(&rules, "web_fetch", "https://sub.evil.example/x"),
            Some(Verdict::Deny),
            "first match wins, subdomain covered"
        );
        // first-matching-rule-wins: when the first web_fetch rule's
        // pattern doesn't match, evaluation continues to the catch-all
        // second rule
        assert_eq!(
            evaluate_rules(&rules, "web_fetch", "https://docs.rs/x"),
            Some(Verdict::Ask)
        );
        assert_eq!(evaluate_rules(&rules, "bash", "git status"), None);

        // pattern-less rules match every call of their tool
        let catch_all = vec![Rule {
            tool: "bash".into(),
            pattern: None,
            verdict: Verdict::Ask,
            incident: None,
            expires_after_model: None,
        }];
        assert_eq!(
            evaluate_rules(&catch_all, "bash", "cargo test"),
            Some(Verdict::Ask)
        );
    }

    /// PERM-05: [shell] env policy parses strictly, defaults to
    /// inherit-all, overlays across layers, resolves to a policy.
    #[test]
    fn shell_env_policy_parses_overlays_and_resolves() {
        let defaults = Config::default();
        let policy = defaults.effective_shell_env();
        assert_eq!(policy.mode, ShellEnvMode::All);
        assert!(policy.keep.is_empty() && policy.set.is_empty());

        let c = Config::parse_layer(
            "[shell]\nenv = \"none\"\nenv_keep = [\"CI\"]\nenv_set = { KA_A = \"1\" }\n",
            "user",
        )
        .unwrap();
        let policy = c.effective_shell_env();
        assert_eq!(policy.mode, ShellEnvMode::None);
        assert_eq!(policy.keep, vec!["CI".to_string()]);
        assert_eq!(policy.set.get("KA_A").map(String::as_str), Some("1"));

        // core mode + upper layer narrows mode, adds keep + set keys
        let mut merged = c;
        merged.overlay(
            Config::parse_layer(
                "[shell]\nenv = \"core\"\nenv_keep = [\"NO_COLOR\"]\nenv_set = { KA_B = \"2\" }\n",
                "project",
            )
            .unwrap(),
        );
        let policy = merged.effective_shell_env();
        assert_eq!(policy.mode, ShellEnvMode::Core);
        assert_eq!(policy.keep, vec!["CI".to_string(), "NO_COLOR".to_string()]);
        assert_eq!(policy.set.len(), 2, "set keys merge across layers");

        // unknown vocabulary stays a hard error
        assert!(Config::parse_layer("[shell]\nenv = \"some\"\n", "u").is_err());
        assert!(Config::parse_layer("[shell]\nnonsense = 1\n", "u").is_err());
    }

    /// WP-12: `[shell] persistent`, `[tools.ast] binary`,
    /// `[worktree] base_ref` parse strictly, overlay, resolve, and appear
    /// in the schema; unknown/misspelled keys fail hard.
    #[test]
    fn shell_persistent_ast_binary_and_worktree_base_ref() {
        assert!(!Config::default().effective_shell_env().persistent);
        assert_eq!(
            Config::default().effective_worktree_base_ref(),
            WorktreeBaseRef::Head
        );

        let cfg = Config::parse_layer(
            "[shell]\npersistent = true\n\n\
             [tools.ast]\nbinary = \"/opt/ast-grep/sg\"\n\n\
             [worktree]\nbase_ref = \"fresh\"\n",
            "user",
        )
        .unwrap();
        assert!(cfg.effective_shell_env().persistent);
        assert_eq!(cfg.tools.ast.binary.as_deref(), Some("/opt/ast-grep/sg"));
        assert_eq!(cfg.effective_worktree_base_ref(), WorktreeBaseRef::Fresh);

        // Upper layer sets persistent=false and overrides binary/base_ref.
        let mut merged = cfg;
        merged.overlay(
            Config::parse_layer(
                "[shell]\npersistent = false\n\n\
                 [tools.ast]\nbinary = \"sg\"\n\n\
                 [worktree]\nbase_ref = \"head\"\n",
                "project",
            )
            .unwrap(),
        );
        assert!(!merged.effective_shell_env().persistent);
        assert_eq!(merged.tools.ast.binary.as_deref(), Some("sg"));
        assert_eq!(merged.effective_worktree_base_ref(), WorktreeBaseRef::Head);

        // Unknown keys and invalid enum values are hard errors.
        for bad in [
            "[shell]\npersist = true\n",
            "[tools.ast]\npath = \"sg\"\n",
            "[tools.ast]\nbinary = 12\n",
            "[worktree]\nbase_ref = \"origin/main\"\n",
            "[worktree]\nref = \"head\"\n",
        ] {
            assert!(
                Config::parse_layer(bad, "u").is_err(),
                "must reject {bad:?}"
            );
        }
        let schema = Config::schema_json().unwrap();
        for key in [
            "\"persistent\"",
            "\"ast\"",
            "\"binary\"",
            "\"worktree\"",
            "\"base_ref\"",
            "\"fresh\"",
        ] {
            assert!(schema.contains(key), "schema missing {key}");
        }
    }

    /// `[snapshots] mode` is pinned by contract: `"git"` selects the git
    /// store, the default is per-file, and a misspelled key names itself
    /// instead of silently falling back.
    #[test]
    fn snapshots_mode_parses_and_rejects_unknown_keys() {
        let git = Config::parse_layer("[snapshots]\nmode = \"git\"\n", "user").unwrap();
        assert_eq!(git.effective_snapshot_mode(), SnapshotMode::Git);
        let err = Config::parse_layer("[snapshots]\nmodes = \"git\"\n", "user").unwrap_err();
        assert!(err.to_string().contains("modes"), "{err}");
        assert_eq!(
            Config::default().effective_snapshot_mode(),
            SnapshotMode::Files
        );
    }

    /// PERM-02/07/08: guard + permission vocabulary parses; unknown
    /// values hard-error through the typed enums.
    #[test]
    fn guard_tier_prompt_policy_and_injection_parse() {
        let c = Config::parse_layer(
            "[guards]\nauto_review = true\nauto_review_tier = \"exec+write\"\ninjection_check = true\n\n[permissions]\nprompt_policy = \"deny\"\n",
            "u",
        )
        .unwrap();
        assert_eq!(c.guards.auto_review_tier, Some(AutoReviewTier::ExecWrite));
        assert_eq!(c.guards.injection_check, Some(true));
        assert_eq!(
            c.effective_prompt_policy(),
            PromptPolicy::Deny,
            "deny covers serve/CI without --dangerously"
        );
        // defaults: exec tier, ask policy, classifier off
        let d = Config::default();
        assert_eq!(
            d.guards.auto_review_tier.unwrap_or_default(),
            AutoReviewTier::Exec
        );
        assert_eq!(d.effective_prompt_policy(), PromptPolicy::Ask);
        assert_eq!(d.guards.injection_check, None);
        // upper layer overrides the tier and the policy
        let mut m = c;
        m.overlay(
            Config::parse_layer(
                "[guards]\nauto_review_tier = \"exec\"\n\n[permissions]\nprompt_policy = \"ask\"\n",
                "p",
            )
            .unwrap(),
        );
        assert_eq!(m.guards.auto_review_tier, Some(AutoReviewTier::Exec));
        assert_eq!(m.effective_prompt_policy(), PromptPolicy::Ask);
        // unknown values are parse errors (strict vocabulary)
        assert!(Config::parse_layer("[guards]\nauto_review_tier = \"everything\"\n", "u").is_err());
        assert!(Config::parse_layer("[permissions]\nprompt_policy = \"silent\"\n", "u").is_err());
    }
}

#[cfg(test)]
mod tui_config_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn tui_image_preview_and_auto_theme_parse_and_overlay() {
        let bare = Config::default();
        assert_eq!(bare.tui.image_preview, None);
        assert_eq!(bare.effective_image_preview(), ImagePreviewMode::Auto);

        let layer = Config::parse_layer(
            "[tui]\ntheme = \"auto\"\nimage_preview = \"sixel\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(layer.tui.theme.as_deref(), Some("auto"));
        assert_eq!(layer.tui.image_preview, Some(ImagePreviewMode::Sixel));
        assert_eq!(layer.effective_image_preview(), ImagePreviewMode::Sixel);

        // strict vocabulary: an unknown preview mode is a parse error
        let err = Config::parse_layer("[tui]\nimage_preview = \"ascii\"\n", "bad")
            .unwrap_err()
            .to_string();
        assert!(err.contains("ascii"), "{err}");

        // upper layer overrides; unset keeps the base
        let mut merged = layer;
        merged
            .overlay(Config::parse_layer("[tui]\nimage_preview = \"kitty\"\n", "project").unwrap());
        assert_eq!(merged.tui.image_preview, Some(ImagePreviewMode::Kitty));
        assert_eq!(merged.tui.theme.as_deref(), Some("auto"));
    }

    /// Batch 5: [tui] theme/status_line/title/notify vocabulary is
    /// strict; [keybindings] merges across layers (upper wins).
    #[test]
    fn tui_keys_parse_validate_and_merge() {
        let c = Config::parse_layer(
            "[tui]\ntheme = \"solarized\"\ntitle = false\nstatus_line = [\"model\", \"context\", \"cost\"]\nnotify_on = [\"ask\"]\nnotify_unfocused = true\n\n[keybindings]\n\"session.new\" = \"ctrl+n\"\n\"theme.next\" = \"f4\"\n",
            "user",
        )
        .unwrap();
        assert_eq!(c.tui.theme.as_deref(), Some("solarized"));
        assert_eq!(c.tui.title, Some(false));
        assert_eq!(
            c.tui.status_line,
            Some(vec!["model".into(), "context".into(), "cost".into()])
        );
        assert_eq!(c.tui.notify_on, Some(vec!["ask".into()]));
        assert_eq!(c.tui.notify_unfocused, Some(true));
        assert_eq!(
            c.keybindings.as_ref().map(|k| k.get("session.new")),
            Some(Some(&"ctrl+n".to_string()))
        );
        // unknown vocabulary is a hard error naming the value
        let err = Config::parse_layer("[tui]\nstatus_line = [\"model\", \"vibes\"]\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("vibes"), "{err}");
        let err = Config::parse_layer("[tui]\nnotify_on = [\"turn_started\"]\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("turn_started"), "{err}");
        // merge: an upper [keybindings] adds/remaps, keeps lower keys
        let mut base = c;
        base.overlay(
            Config::parse_layer(
                "[keybindings]\n\"session.new\" = \"ctrl+alt+n\"\n\"composer.abort\" = \"f8\"\n",
                "o",
            )
            .unwrap(),
        );
        let kb = base.keybindings.as_ref().unwrap();
        assert_eq!(
            kb.get("session.new").map(String::as_str),
            Some("ctrl+alt+n"),
            "upper remaps"
        );
        assert_eq!(
            kb.get("composer.abort").map(String::as_str),
            Some("f8"),
            "upper adds"
        );
        assert_eq!(
            kb.get("theme.next").map(String::as_str),
            Some("f4"),
            "lower keys survive"
        );
    }

    #[test]
    fn tui_diff_dock_and_budget_strict_toml_parse_and_overlay() {
        let mut base = Config::parse_layer(
            "[tui]\ndiff_dock = true\ndiff_budget_lines = 300\nstatus_line = [\"model\", \"diff\", \"cost\"]\n",
            "user",
        )
        .unwrap();
        assert_eq!(base.tui.diff_dock, Some(true));
        assert_eq!(base.tui.diff_budget_lines, Some(300));
        assert!(base.effective_diff_dock());
        assert_eq!(base.effective_diff_budget_lines(), Some(300));
        assert_eq!(
            base.tui.status_line,
            Some(vec!["model".into(), "diff".into(), "cost".into()])
        );

        // defaults when unset
        let def = Config::default();
        assert!(!def.effective_diff_dock());
        assert_eq!(def.effective_diff_budget_lines(), None);

        // overlay: upper layer overrides while unset keys inherit
        base.overlay(Config::parse_layer("[tui]\ndiff_budget_lines = 500\n", "project").unwrap());
        assert!(base.effective_diff_dock(), "lower diff_dock survives");
        assert_eq!(base.effective_diff_budget_lines(), Some(500));

        // strict TOML rejects typos under [tui]
        let err = Config::parse_layer("[tui]\ndiff_budget_linez = 300\n", "user")
            .unwrap_err()
            .to_string();
        assert!(err.contains("diff_budget_linez"), "{err}");
    }

    #[test]
    fn posture_minimal_sets_lean_defaults_and_allows_overrides() {
        let std_cfg = Config::default();
        assert_eq!(std_cfg.effective_posture(), Posture::Standard);
        assert!(!std_cfg.effective_model_meter());
        assert!(!std_cfg.effective_model_edit());
        assert!(!std_cfg.effective_autocompact_overflow_only());
        assert_eq!(std_cfg.effective_pokes_max(), 3);
        assert!(std_cfg.effective_features_allow().is_empty());

        let min = Config::parse_layer("posture = \"minimal\"\n", "user").unwrap();
        assert_eq!(min.effective_posture(), Posture::Minimal);
        assert!(min.effective_model_meter());
        assert!(min.effective_model_edit());
        assert!(min.effective_autocompact_overflow_only());
        assert_eq!(min.effective_pokes_max(), 0);
        assert!(min.effective_mcp_cli());
        assert!(!min.effective_mcp_lazy());
        assert_eq!(
            min.effective_features_allow(),
            Config::minimal_core_allow(false)
        );
        // an explicit eager/lazy discovery spawns servers: their hands
        // must be visible under minimal too (cli needs none)
        for (discovery, mcp_hands) in [("eager", true), ("lazy", true), ("cli", false)] {
            let cfg = Config::parse_layer(
                &format!("posture = \"minimal\"\n[tools.mcp]\ndiscovery = \"{discovery}\"\n"),
                "user",
            )
            .unwrap();
            assert_eq!(
                cfg.effective_features_allow(),
                Config::minimal_core_allow(mcp_hands),
                "discovery = {discovery}"
            );
        }

        // Explicit field overrides win over posture defaults
        let mut custom = min;
        custom.overlay(
            Config::parse_layer(
                "[context]\nmodel_meter = false\nautocompact_pct = 85\n[pokes]\nmax = 2\n[features]\nallow = [\"bash\", \"context\"]\n",
                "proj",
            )
            .unwrap(),
        );
        assert!(!custom.effective_model_meter());
        assert!(custom.effective_model_edit());
        assert!(!custom.effective_autocompact_overflow_only());
        assert_eq!(custom.effective_pokes_max(), 2);
        assert_eq!(
            custom.effective_features_allow(),
            vec!["bash".to_string(), "context".to_string()]
        );

        // Unknown posture is a hard TOML error
        assert!(Config::parse_layer("posture = \"vibes\"\n", "u").is_err());
    }

    #[test]
    fn posture_local_sets_small_context_defaults_and_allows_overrides() {
        let std_cfg = Config::default();
        assert!(!std_cfg.effective_compact_prompt());
        assert_eq!(std_cfg.effective_max_parallel_tools(), None);
        assert_eq!(std_cfg.effective_autocompact_pct(), None);

        let local = Config::parse_layer("posture = \"local\"\n", "user").unwrap();
        assert_eq!(local.effective_posture(), Posture::Local);
        assert!(local.effective_compact_prompt());
        assert!(local.effective_bash_output_filter());
        assert!(local.effective_cache_firewall());
        assert_eq!(local.effective_max_parallel_tools(), Some(1));
        assert_eq!(
            local.effective_autocompact_pct(),
            Some(LOCAL_AUTOCOMPACT_PCT)
        );
        assert!(!local.effective_autocompact_overflow_only());
        assert!(local.effective_model_meter());
        assert!(!local.effective_model_edit());
        assert_eq!(local.effective_pokes_max(), 0);
        assert!(local.effective_mcp_cli());
        assert_eq!(
            local.effective_features_allow(),
            Config::local_core_allow(false)
        );
        assert_eq!(
            LOCAL_CORE_HANDS,
            [
                "read", "edit", "write", "bash", "glob", "grep", "jobs", "code_map"
            ]
        );
        for hand in LOCAL_CORE_HANDS {
            assert!(
                MINIMAL_CORE_HANDS.contains(&hand),
                "LOCAL_CORE_HANDS ({hand}) must be a strict subset of MINIMAL_CORE_HANDS"
            );
        }
        assert!(LOCAL_CORE_HANDS.len() < MINIMAL_CORE_HANDS.len());

        // Explicit MCP eager/lazy discovery includes mcp hands; cli does not
        for (discovery, mcp_hands) in [("eager", true), ("lazy", true), ("cli", false)] {
            let cfg = Config::parse_layer(
                &format!("posture = \"local\"\n[tools.mcp]\ndiscovery = \"{discovery}\"\n"),
                "user",
            )
            .unwrap();
            assert_eq!(
                cfg.effective_features_allow(),
                Config::local_core_allow(mcp_hands),
                "discovery = {discovery}"
            );
        }

        // Explicit config keys override Posture::Local defaults cleanly
        let mut custom = local;
        custom.overlay(
            Config::parse_layer(
                r#"
[features]
allow = ["read", "bash"]

[context]
autocompact_pct = 85
model_meter = false
cache_firewall = false

[tools]
max_parallel = 4

[tools.bash]
output_filter = false

[pokes]
max = 2
"#,
                "proj",
            )
            .unwrap(),
        );
        assert_eq!(
            custom.effective_features_allow(),
            vec!["read".to_string(), "bash".to_string()]
        );
        assert_eq!(custom.effective_autocompact_pct(), Some(85));
        assert!(!custom.effective_model_meter());
        assert!(!custom.effective_cache_firewall());
        assert_eq!(custom.effective_max_parallel_tools(), Some(4));
        assert!(!custom.effective_bash_output_filter());
        assert_eq!(custom.effective_pokes_max(), 2);

        // max_parallel = 0 explicitly restores unbounded parallelism under local
        let mut unbounded = Config::parse_layer("posture = \"local\"\n", "user").unwrap();
        unbounded.overlay(Config::parse_layer("[tools]\nmax_parallel = 0\n", "proj").unwrap());
        assert_eq!(unbounded.effective_max_parallel_tools(), None);

        // Unknown posture errors cleanly
        assert!(Config::parse_layer("posture = \"tiny\"\n", "u").is_err());
    }

    #[test]
    fn routing_and_new_knobs_parse_validate_and_overlay() {
        let mut cfg = Config::default();
        assert!(cfg.effective_read_line_hashes());
        assert!(cfg.effective_cache_firewall());

        let layer = Config::parse_layer(
            r#"
[tools.read]
line_hashes = false

[context]
cache_firewall = false

[routing]
explore_effort = "low"
edit_effort = "medium"
debug_effort = "high"

[routing.escalate]
to = "anthropic/claude-sonnet@high"
on = ["doom_loop", "verify_fail_streak:2"]
return_on = "verify_pass"
max_escalations = 4
"#,
            "project",
        )
        .unwrap();
        cfg.overlay(layer);
        assert!(!cfg.effective_read_line_hashes());
        assert!(!cfg.effective_cache_firewall());
        assert_eq!(cfg.routing.explore_effort, Some(Effort::Low));
        assert_eq!(cfg.routing.edit_effort, Some(Effort::Medium));
        assert_eq!(cfg.routing.debug_effort, Some(Effort::High));
        assert!(cfg.routing.doom_loop_enabled());
        assert_eq!(cfg.routing.verify_fail_threshold(), Some(2));
        assert_eq!(cfg.routing.effective_return_on(), "verify_pass");
        assert_eq!(cfg.routing.effective_max_escalations(), 4);

        // Unknown trigger or return_on is a hard config error
        assert!(Config::parse_layer("[routing.escalate]\non = [\"magic\"]\n", "u").is_err());
        assert!(
            Config::parse_layer("[routing.escalate]\non = [\"verify_fail_streak:0\"]\n", "u")
                .is_err()
        );
        assert!(Config::parse_layer("[routing.escalate]\nreturn_on = \"later\"\n", "u").is_err());
    }

    #[test]
    fn telemetry_config_parses_strictly_validates_and_overlays() {
        let def = Config::default();
        assert_eq!(def.telemetry.otlp_endpoint, None);
        assert!(def.telemetry.otlp_headers.is_empty());
        assert_eq!(def.telemetry.file, None);
        assert_eq!(def.telemetry.effective_service_name(), "ka-harness");
        assert!(!def.telemetry.effective_include_content());

        let user = Config::parse_layer(
            r#"
[telemetry]
otlp_endpoint = "http://127.0.0.1:4318/v1/traces"
otlp_headers = [["Authorization", "Bearer !env:OTEL_TOKEN"], ["X-Tenant", "alpha"]]
file = "/tmp/ka-traces.jsonl"
service_name = "ka-ci"
include_content = false
"#,
            "user",
        )
        .unwrap();
        assert_eq!(
            user.telemetry.otlp_endpoint.as_deref(),
            Some("http://127.0.0.1:4318/v1/traces")
        );
        assert_eq!(user.telemetry.otlp_headers.len(), 2);
        assert_eq!(
            user.telemetry.file.as_deref(),
            Some(std::path::Path::new("/tmp/ka-traces.jsonl"))
        );
        assert_eq!(user.telemetry.effective_service_name(), "ka-ci");
        assert!(!user.telemetry.effective_include_content());

        // Upper layer overrides matching header (case-insensitively) and adds new ones
        let mut merged = user;
        merged.overlay(
            Config::parse_layer(
                r#"
[telemetry]
otlp_headers = [["x-tenant", "beta"], ["X-Env", "prod"]]
include_content = true
"#,
                "project",
            )
            .unwrap(),
        );
        assert_eq!(
            merged.telemetry.otlp_endpoint.as_deref(),
            Some("http://127.0.0.1:4318/v1/traces"),
            "unset upper fields keep lower values"
        );
        assert!(merged.telemetry.effective_include_content());
        assert_eq!(
            merged.telemetry.otlp_headers,
            vec![
                (
                    "Authorization".to_string(),
                    "Bearer !env:OTEL_TOKEN".to_string()
                ),
                ("X-Tenant".to_string(), "beta".to_string()),
                ("X-Env".to_string(), "prod".to_string()),
            ]
        );

        // Strict TOML rejects unknown keys under [telemetry]
        let err = Config::parse_layer("[telemetry]\nendpoint = \"http://127.0.0.1:4318\"\n", "u")
            .unwrap_err()
            .to_string();
        assert!(err.contains("endpoint"), "{err}");

        // Invalid URL scheme and malformed headers fail validation
        assert!(
            Config::parse_layer("[telemetry]\notlp_endpoint = \"ftp://example.com\"\n", "u")
                .is_err()
        );
        assert!(Config::parse_layer("[telemetry]\notlp_headers = [[\"\", \"v\"]]\n", "u").is_err());
        assert!(
            Config::parse_layer(
                "[telemetry]\notlp_headers = [[\"X-Bad\", \"a\\nb\"]]\n",
                "u"
            )
            .is_err()
        );
    }

    #[test]
    fn spec_contract_config_parses_overlays_and_rejects_unknown_keys() {
        let mut base =
            Config::parse_layer("[spec]\ncontract = \"specs/base.toml\"\n", "user").unwrap();
        assert_eq!(base.spec.contract.as_deref(), Some("specs/base.toml"));

        let project =
            Config::parse_layer("[spec]\ncontract = \".ka/task.md\"\n", "project").unwrap();
        base.overlay(project);
        assert_eq!(base.spec.contract.as_deref(), Some(".ka/task.md"));

        assert!(
            Config::parse_layer("[spec]\nunknown_key = true\n", "bad").is_err(),
            "strict TOML must reject unknown keys under [spec]"
        );
    }

    #[test]
    fn classifier_config_parses_validates_overlays_and_appears_in_schema() {
        let empty = Config::parse_layer("", "empty").unwrap();
        assert_eq!(empty.classifier.model, None);
        assert!(
            (empty.classifier.effective_soft_deny_threshold()
                - DEFAULT_CLASSIFIER_SOFT_DENY_THRESHOLD)
                .abs()
                < 1e-9
        );
        assert!(
            (empty.classifier.effective_hard_deny_threshold()
                - DEFAULT_CLASSIFIER_HARD_DENY_THRESHOLD)
                .abs()
                < 1e-9
        );
        assert_eq!(
            empty.classifier.effective_timeout_ms(),
            DEFAULT_CLASSIFIER_TIMEOUT_MS
        );
        assert!(empty.classifier.domains.is_empty());

        let user = Config::parse_layer(
            r#"
[classifier]
model = "@fast"
soft_deny_threshold = 0.40
hard_deny_threshold = 0.80
domains = ["clearance", "injection"]
timeout_ms = 3000
"#,
            "user",
        )
        .unwrap();
        assert_eq!(user.classifier.model.as_deref(), Some("@fast"));
        assert!((user.classifier.effective_soft_deny_threshold() - 0.40).abs() < 1e-9);
        assert!((user.classifier.effective_hard_deny_threshold() - 0.80).abs() < 1e-9);
        assert_eq!(user.classifier.effective_timeout_ms(), 3000);
        assert!(user.classifier.domain_enabled("clearance"));
        assert!(user.classifier.domain_enabled("injection"));
        assert!(!user.classifier.domain_enabled("skill_route"));

        // Equal thresholds and 0.0 / 1.0 boundaries are valid
        let boundary = Config::parse_layer(
            "[classifier]\nsoft_deny_threshold = 0.5\nhard_deny_threshold = 0.5\n",
            "b",
        )
        .unwrap();
        assert!((boundary.classifier.effective_soft_deny_threshold() - 0.5).abs() < 1e-9);
        assert!(
            Config::parse_layer(
                "[classifier]\nsoft_deny_threshold = 0.0\nhard_deny_threshold = 1.0\n",
                "b2"
            )
            .is_ok()
        );

        // Overlay merges fields and deduplicates domains
        let mut merged = user;
        merged.overlay(
            Config::parse_layer(
                r#"
[classifier]
model = "ollama/llama3.2"
domains = ["injection", "skill_route"]
timeout_ms = 2500
"#,
                "project",
            )
            .unwrap(),
        );
        assert_eq!(merged.classifier.model.as_deref(), Some("ollama/llama3.2"));
        assert!((merged.classifier.effective_soft_deny_threshold() - 0.40).abs() < 1e-9);
        assert!((merged.classifier.effective_hard_deny_threshold() - 0.80).abs() < 1e-9);
        assert_eq!(merged.classifier.effective_timeout_ms(), 2500);
        assert_eq!(
            merged.classifier.domains,
            vec!["clearance", "injection", "skill_route"]
        );

        // Rejects hard_deny_threshold < soft_deny_threshold (explicit & implicit default)
        let err = Config::parse_layer(
            "[classifier]\nsoft_deny_threshold = 0.8\nhard_deny_threshold = 0.5\n",
            "u",
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("hard_deny_threshold"), "{err}");
        assert!(
            Config::parse_layer("[classifier]\nsoft_deny_threshold = 0.9\n", "u").is_err(),
            "soft > default hard (0.85) must be rejected"
        );
        assert!(
            Config::parse_layer("[classifier]\nhard_deny_threshold = 0.3\n", "u").is_err(),
            "hard < default soft (0.45) must be rejected"
        );

        // Rejects out-of-range thresholds, non-finite values, zero timeout, unknown domains, unknown keys
        assert!(Config::parse_layer("[classifier]\nsoft_deny_threshold = 1.1\n", "u").is_err());
        assert!(Config::parse_layer("[classifier]\nsoft_deny_threshold = -0.1\n", "u").is_err());
        assert!(Config::parse_layer("[classifier]\nhard_deny_threshold = 1.01\n", "u").is_err());
        assert!(Config::parse_layer("[classifier]\nhard_deny_threshold = -0.5\n", "u").is_err());
        assert!(Config::parse_layer("[classifier]\nsoft_deny_threshold = nan\n", "u").is_err());
        assert!(Config::parse_layer("[classifier]\nhard_deny_threshold = inf\n", "u").is_err());
        assert!(Config::parse_layer("[classifier]\ntimeout_ms = 0\n", "u").is_err());

        let dom_err =
            Config::parse_layer("[classifier]\ndomains = [\"clearance\", \"bogus\"]\n", "u")
                .unwrap_err()
                .to_string();
        assert!(dom_err.contains("bogus"), "{dom_err}");

        let key_err = Config::parse_layer("[classifier]\nthreshold = 0.5\n", "u")
            .unwrap_err()
            .to_string();
        assert!(key_err.contains("threshold"), "{key_err}");

        // Schema carries [classifier] and all its fields
        let schema = Config::schema_json().unwrap();
        for key in [
            "classifier",
            "soft_deny_threshold",
            "hard_deny_threshold",
            "domains",
            "timeout_ms",
        ] {
            assert!(
                schema.contains(&format!("\"{key}\"")),
                "config schema missing {key:?}"
            );
        }
    }

    #[test]
    fn overlay_checked_rejects_cross_layer_threshold_inversion() {
        let mut base = Config::parse_layer(
            "[classifier]\nsoft_deny_threshold = 0.70\nhard_deny_threshold = 0.85\n",
            "user",
        )
        .unwrap();

        // A project overlay lowering `hard_deny_threshold` below the user's
        // `soft_deny_threshold` inverts the merged invariant: per-layer
        // validation cannot see it, so `overlay_checked` must re-validate
        // and fail loudly.
        let overlay =
            Config::parse_layer("[classifier]\nhard_deny_threshold = 0.60\n", "project").unwrap();
        let err = base
            .overlay_checked(overlay)
            .expect_err("inverted merged thresholds must fail loudly");
        assert!(
            err.to_string().contains("hard_deny_threshold"),
            "error must name the inverted key: {err}"
        );

        // A compatible overlay merges cleanly.
        let mut base = Config::parse_layer(
            "[classifier]\nsoft_deny_threshold = 0.70\nhard_deny_threshold = 0.85\n",
            "user",
        )
        .unwrap();
        let compatible =
            Config::parse_layer("[classifier]\nhard_deny_threshold = 0.90\n", "project").unwrap();
        base.overlay_checked(compatible)
            .expect("compatible overlay must validate");
        assert!((base.classifier.effective_hard_deny_threshold() - 0.90).abs() < 1e-9);
    }

    #[test]
    fn ratchet_metadata_and_metrics_config_parse_strictly_and_overlay() {
        let def = Config::default();
        assert!(def.metrics.effective_local_log());

        let parsed = Config::parse_layer(
            r#"
[metrics]
local_log = false

[[rules]]
tool = "bash"
pattern = "git push --force*"
verdict = "deny"
incident = "2026-11-04: model ran git push --force during rebase"
expires_after_model = "anthropic/claude-sonnet-5"

[[hooks]]
event = "pre_tool_use"
tool = "bash"
command = "scripts/guard.sh"
incident = "2026-11-09: block unformatted migrations"
expires_after_model = "openai/gpt-5.4"
"#,
            "project",
        )
        .unwrap();

        assert!(!parsed.metrics.effective_local_log());
        assert_eq!(parsed.rules.len(), 1);
        assert_eq!(
            parsed.rules[0].incident.as_deref(),
            Some("2026-11-04: model ran git push --force during rebase")
        );
        assert_eq!(
            parsed.rules[0].expires_after_model.as_deref(),
            Some("anthropic/claude-sonnet-5")
        );
        assert_eq!(parsed.rules[0].metric_name(), "bash:git push --force*");

        assert_eq!(parsed.hooks.len(), 1);
        assert_eq!(
            parsed.hooks[0].incident.as_deref(),
            Some("2026-11-09: block unformatted migrations")
        );
        assert_eq!(
            parsed.hooks[0].expires_after_model.as_deref(),
            Some("openai/gpt-5.4")
        );
        assert_eq!(
            parsed.hooks[0].metric_name(),
            "pre_tool_use:bash:scripts/guard.sh"
        );

        // Overlay preserves unset fields and overrides set ones
        let mut merged = Config::default();
        merged.overlay(parsed);
        assert!(!merged.metrics.effective_local_log());
        merged.overlay(Config::parse_layer("[metrics]\nlocal_log = true\n", "cli").unwrap());
        assert!(merged.metrics.effective_local_log());

        // Strict TOML rejects unknown keys under [[rules]], [[hooks]], and [metrics]
        assert!(
            Config::parse_layer(
                "[[rules]]\ntool = \"bash\"\nverdict = \"deny\"\nexpires_after = \"x\"\n",
                "bad"
            )
            .is_err()
        );
        assert!(
            Config::parse_layer(
                "[[hooks]]\nevent = \"stop\"\ncommand = \"true\"\nextra_flag = 1\n",
                "bad"
            )
            .is_err()
        );
        assert!(Config::parse_layer("[metrics]\nremote_url = \"https://x\"\n", "bad").is_err());
    }

    #[test]
    fn external_agents_strict_toml_validation_and_overlay() {
        let mut base = Config::parse_layer(
            r#"
[[external_agents]]
name = "codex"
command = "codex"
args = ["acp"]
timeout_secs = 90
description = "OpenAI Codex reviewer"
"#,
            "user",
        )
        .unwrap();
        assert_eq!(base.external_agents.len(), 1);
        assert_eq!(base.external_agents[0].name, "codex");
        assert_eq!(base.external_agents[0].args, ["acp"]);
        assert_eq!(
            base.external_agents[0].effective_timeout(),
            std::time::Duration::from_secs(90)
        );
        assert!(!base.external_agents[0].permissions_allowed());

        // Upper layer overrides matching name and preserves distinct agents
        let upper = Config::parse_layer(
            r#"
[[external_agents]]
name = "codex"
command = "/usr/local/bin/codex"
timeout_secs = 180

[[external_agents]]
name = "claude"
command = "claude"
args = ["--acp"]
"#,
            "project",
        )
        .unwrap();
        base.overlay(upper);
        assert_eq!(base.external_agents.len(), 2);
        let codex = base
            .external_agents
            .iter()
            .find(|a| a.name == "codex")
            .unwrap();
        assert_eq!(codex.command, "/usr/local/bin/codex");
        assert_eq!(codex.timeout_secs, Some(180));

        // Strict TOML rejects unknown fields
        let bad_key = Config::parse_layer(
            r#"
[[external_agents]]
name = "pi"
command = "pi"
bogus_key = true
"#,
            "u",
        );
        assert!(bad_key.is_err(), "unknown key must fail strict TOML parse");

        // Validation rejects empty name, empty command, and out-of-range timeout
        assert!(
            Config::parse_layer("[[external_agents]]\nname = \"\"\ncommand = \"x\"\n", "u")
                .is_err()
        );
        assert!(
            Config::parse_layer("[[external_agents]]\nname = \"a\"\ncommand = \"\"\n", "u")
                .is_err()
        );
        assert!(
            Config::parse_layer(
                "[[external_agents]]\nname = \"a\"\ncommand = \"x\"\ntimeout_secs = 0\n",
                "u"
            )
            .is_err()
        );

        let schema = Config::schema_json().unwrap();
        assert!(
            schema.contains("\"external_agents\""),
            "schema missing external_agents"
        );
    }
}

#[cfg(test)]
mod wp04b_config_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// `[generate_image]` survives an overlay (all five fields copied
    /// from the upper layer) and passes `overlay_checked`.
    #[test]
    fn generate_image_overlay_checked_keeps_all_fields() {
        let mut base = Config::parse_layer(
            "[generate_image]\nprovider = \"openai\"\napi_key_env = \"OLD_KEY\"\nmodel = \"old-model\"\noutput_dir = \"old/dir\"\nbase_url = \"http://old\"\n",
            "user",
        )
        .unwrap();
        let over = Config::parse_layer(
            "[generate_image]\nprovider = \"gemini\"\napi_key_env = \"NEW_KEY\"\nmodel = \"new-model\"\noutput_dir = \"new/dir\"\nbase_url = \"http://new\"\n",
            "project",
        )
        .unwrap();
        base.overlay_checked(over).unwrap();
        assert_eq!(base.generate_image.provider.as_deref(), Some("gemini"));
        assert_eq!(base.generate_image.api_key_env.as_deref(), Some("NEW_KEY"));
        assert_eq!(base.generate_image.model.as_deref(), Some("new-model"));
        assert_eq!(base.generate_image.output_dir.as_deref(), Some("new/dir"));
        assert_eq!(base.generate_image.base_url.as_deref(), Some("http://new"));

        // A partial overlay leaves the unset fields from the lower layer alone.
        let mut base = Config::parse_layer(
            "[generate_image]\nprovider = \"grok\"\nmodel = \"grok-image\"\n",
            "user",
        )
        .unwrap();
        let over = Config::parse_layer("[generate_image]\noutput_dir = \"generated\"\n", "project")
            .unwrap();
        base.overlay_checked(over).unwrap();
        assert_eq!(base.generate_image.provider.as_deref(), Some("grok"));
        assert_eq!(base.generate_image.model.as_deref(), Some("grok-image"));
        assert_eq!(base.generate_image.output_dir.as_deref(), Some("generated"));
    }

    /// `lsp.commands` and `debug.adapters` merge per key (upper wins on
    /// collision) instead of replacing the whole map.
    #[test]
    fn lsp_commands_and_debug_adapters_merge_per_key() {
        let mut base = Config::parse_layer(
            "[lsp.commands]\nrust = \"rust-analyzer\"\npython = \"pyright\"\n\n[debug.adapters]\ncodelldb = \"/old/codelldb\"\ngdb = \"/usr/bin/gdb\"\n",
            "user",
        )
        .unwrap();
        let over = Config::parse_layer(
            "[lsp.commands]\nrust = \"custom-ra\"\ntypescript = \"ts-ls\"\n\n[debug.adapters]\ncodelldb = \"/new/codelldb\"\n",
            "project",
        )
        .unwrap();
        base.overlay_checked(over).unwrap();
        let lsp = base.lsp.commands.as_ref().unwrap();
        assert_eq!(lsp.get("rust").map(String::as_str), Some("custom-ra"));
        assert_eq!(lsp.get("python").map(String::as_str), Some("pyright"));
        assert_eq!(lsp.get("typescript").map(String::as_str), Some("ts-ls"));
        let dap = base.debug.adapters.as_ref().unwrap();
        assert_eq!(
            dap.get("codelldb").map(String::as_str),
            Some("/new/codelldb")
        );
        assert_eq!(dap.get("gdb").map(String::as_str), Some("/usr/bin/gdb"));
    }

    /// Percent thresholds and spend guards are bounded at parse/validate.
    #[test]
    fn context_and_guard_bounds_validate() {
        for layer in [
            "[context]\nautocompact_pct = 0\n",
            "[context]\nautocompact_pct = 101\n",
            "[context]\nidle_compact_pct = 0\n",
            "[context]\nidle_compact_pct = 120\n",
            "[guards]\ncontext_pct = 0\n",
            "[guards]\ncontext_pct = 101\n",
            "[guards]\nspend_usd = -0.01\n",
            "[guards]\nspend_usd = nan\n",
            "[guards]\nspend_usd = inf\n",
        ] {
            assert!(
                Config::parse_layer(layer, "test").is_err(),
                "expected validation error for {layer:?}"
            );
        }
        for layer in [
            "[context]\nautocompact_pct = 1\nidle_compact_pct = 100\n",
            "[guards]\ncontext_pct = 100\nspend_usd = 0.0\n",
            "[guards]\nspend_usd = 12.5\n",
        ] {
            assert!(
                Config::parse_layer(layer, "test").is_ok(),
                "expected valid layer {layer:?}"
            );
        }
    }
}

#[cfg(test)]
mod wp04b_posture_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn local_and_minimal_core_hands_include_jobs_and_code_map() {
        assert!(LOCAL_CORE_HANDS.contains(&"jobs"));
        assert!(LOCAL_CORE_HANDS.contains(&"code_map"));
        assert!(MINIMAL_CORE_HANDS.contains(&"code_map"));
        assert!(MINIMAL_CORE_HANDS.contains(&"jobs"));
        let local = Config::parse_layer("posture = \"local\"\n", "user").unwrap();
        let allow = local.effective_features_allow();
        assert!(allow.contains(&"jobs".to_string()), "{allow:?}");
        assert!(allow.contains(&"code_map".to_string()), "{allow:?}");
        let minimal = Config::parse_layer("posture = \"minimal\"\n", "user").unwrap();
        let allow = minimal.effective_features_allow();
        assert!(allow.contains(&"code_map".to_string()), "{allow:?}");
        assert!(allow.contains(&"jobs".to_string()), "{allow:?}");
    }

    #[test]
    fn explicit_max_active_tokens_wins_over_minimal_overflow_only() {
        let minimal = Config::parse_layer("posture = \"minimal\"\n", "user").unwrap();
        assert!(minimal.effective_autocompact_overflow_only());
        let capped = Config::parse_layer(
            "posture = \"minimal\"\n[context]\nmax_active_tokens = 12000\n",
            "user",
        )
        .unwrap();
        assert!(
            !capped.effective_autocompact_overflow_only(),
            "explicit max_active_tokens must re-enable capped compaction under minimal"
        );
        assert_eq!(capped.context.effective_context_ceiling(1_000_000), 12_000);
    }

    #[test]
    fn configured_external_agents_auto_allow_external_agent_hand() {
        for posture in ["local", "minimal"] {
            let cfg = Config::parse_layer(
                &format!(
                    "posture = \"{posture}\"\n[[external_agents]]\nname = \"codex\"\ncommand = \"codex\"\n"
                ),
                "user",
            )
            .unwrap();
            let allow = cfg.effective_features_allow();
            assert!(
                allow.iter().any(|a| a == "external_agent"),
                "{posture}: {allow:?}"
            );
        }
        // Explicit narrow allowlists get external_agent auto-admitted too.
        let cfg = Config::parse_layer(
            "[features]\nallow = [\"read\", \"bash\"]\n\n[[external_agents]]\nname = \"codex\"\ncommand = \"codex\"\n",
            "user",
        )
        .unwrap();
        let allow = cfg.effective_features_allow();
        assert_eq!(allow, vec!["read", "bash", "external_agent"]);
        // Without external agents the utility is not injected anywhere.
        let plain = Config::parse_layer("posture = \"local\"\n", "user").unwrap();
        assert!(
            !plain
                .effective_features_allow()
                .iter()
                .any(|a| a == "external_agent")
        );
        // Standard posture with no explicit allowlist still means "all".
        let std_cfg = Config::parse_layer(
            "[[external_agents]]\nname = \"codex\"\ncommand = \"codex\"\n",
            "user",
        )
        .unwrap();
        assert!(std_cfg.effective_features_allow().is_empty());
    }
}
