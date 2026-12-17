//! The bash hand: guarded shell execution with timeout, process-tree kill,
//! and capped output with spill parking. Analysis/gating happens in the
//! engine (see `bashp`); this hand only executes what was approved.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::process::Command;

use super::{Hand, HandContext, HandDef, ToolOutput};

/// Default timeout (ms).
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;
/// Maximum timeout (ms).
pub const MAX_TIMEOUT_MS: u64 = 3_600_000;
/// Output cap: bytes kept in the tail shown to the model.
pub const TAIL_CAP: usize = 32_768;
/// Output cap: bytes kept from the head.
pub const HEAD_CAP: usize = 8_192;
/// Per-line character cap.
pub const LINE_CAP: usize = 768;

/// Live-preview cadence: partial output is emitted at most every 300ms.
pub const PREVIEW_TICK_MS: u64 = 300;
/// Live-preview cap: at most the last 8 lines per excerpt.
pub const PREVIEW_LINES: usize = 8;
/// Live-preview cap: at most ~600 bytes per excerpt.
pub const PREVIEW_BYTES: usize = 600;

/// The bash tool.
pub struct BashHand {
    /// The session's child-env policy (admitted MCP servers + config
    /// layers), carried into the shell prelude so it survives
    /// env-clearing sandbox backends.
    session_env: crate::mcp::SessionSlot,
}

impl BashHand {
    /// Hand over the voice's session slot.
    pub fn new(session_env: crate::mcp::SessionSlot) -> Self {
        Self { session_env }
    }
}

/// Persistent shell state carried across consecutive `bash` calls when
/// `[shell] persistent = true`: the last working directory (bounded
/// inside the workspace roots) and the last exported environment.
#[derive(Debug, Default, Clone)]
pub struct ShellState {
    /// Final `pwd` of the last completed command (validated in-workspace).
    pub cwd: Option<PathBuf>,
    /// Full exported environment captured after the last command.
    pub env: BTreeMap<String, String>,
    /// Baseline variables the last command unset (restored as `unset`).
    pub unset: BTreeSet<String>,
}

fn noise_env_key(key: &str) -> bool {
    matches!(
        key,
        "PWD" | "OLDPWD" | "SHLVL" | "_" | "KA_STATE_PWD" | "KA_STATE_ENV"
    )
}

fn valid_env_key(key: &str) -> bool {
    let mut chars = key.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Baseline variable names the child shell receives under `[shell] env`.
fn baseline_env_keys(ctx: &HandContext) -> BTreeSet<String> {
    use crate::config::ShellEnvMode;
    let mut keys = BTreeSet::new();
    let push_parent = |keys: &mut BTreeSet<String>, name: &str| {
        if std::env::var_os(name).is_some() {
            keys.insert(name.to_string());
        }
    };
    match ctx.shell_env.mode {
        ShellEnvMode::All => {
            for (k, _) in std::env::vars() {
                if !noise_env_key(&k) {
                    keys.insert(k);
                }
            }
        }
        ShellEnvMode::Core => {
            for name in crate::config::CORE_ENV_VARS {
                push_parent(&mut keys, name);
            }
        }
        ShellEnvMode::None => {}
    }
    if ctx.shell_env.mode != ShellEnvMode::All {
        for name in &ctx.shell_env.keep {
            if valid_env_key(name) {
                push_parent(&mut keys, name);
            }
        }
    }
    for key in ctx.shell_env.set.keys() {
        if valid_env_key(key) && !noise_env_key(key) {
            keys.insert(key.clone());
        }
    }
    keys
}

/// Whether an existing directory is the session cwd or below it, with
/// Windows' short (`RUNNER~1`) and long spellings of one directory read
/// as equal: the shell may report either.
fn persisted_cwd_in_workspace(ctx: &HandContext, path: &Path) -> bool {
    let Some(resolved) = crate::canonicalize(path).ok().filter(|_| path.is_dir()) else {
        return false;
    };
    ctx.workspace_roots()
        .iter()
        .any(|root| crate::canonicalize(root).is_ok_and(|canon| resolved.starts_with(canon)))
}

fn marker_path(base: &Path, suffix: &str) -> PathBuf {
    let mut os = base.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

fn script_on_path() -> bool {
    let Some(path_var) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path_var).any(|dir| dir.join("script").is_file())
}

/// Parse `env` output (`KEY=VALUE` per line), dropping shell-internal
/// noise keys.
fn parse_env_output(text: &str) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if !valid_env_key(key) || noise_env_key(key) {
            continue;
        }
        env.insert(key.to_string(), value.to_string());
    }
    env
}

/// Read the pwd/env marker files written by the persistent wrapper and
/// update the shared [`ShellState`]. Cwd updates outside the workspace
/// roots are ignored (bounded state).
fn capture_shell_state(ctx: &HandContext, pwd_marker: &Path, env_marker: &Path) {
    let state_slot = ctx.spill.shell_state.clone();
    let pwd = std::fs::read_to_string(pwd_marker)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let env = std::fs::read_to_string(env_marker)
        .ok()
        .map(|s| parse_env_output(&s));
    let baseline = baseline_env_keys(ctx);
    let mut state = state_slot.lock();
    if let Some(pwd) = pwd {
        let resolved = super::protected::canonicalize_deepest(&pwd);
        if resolved.is_dir() && persisted_cwd_in_workspace(ctx, &resolved) {
            state.cwd = Some(crate::canonicalize(&resolved).unwrap_or(resolved));
        }
    }
    if let Some(env) = env {
        // Windows spells a variable name either way (`Path`/`PATH`)
        let unset: BTreeSet<String> = baseline
            .iter()
            .filter(|k| {
                !env.keys().any(|seen| {
                    seen.as_str() == k.as_str() || cfg!(windows) && seen.eq_ignore_ascii_case(k)
                })
            })
            .cloned()
            .collect();
        state.unset = unset;
        state.env = env;
    }
}

/// Write the persistent shell state source file sourced before the next
/// user command (exported env + baseline `unset`s). `strip_secrets` drops
/// credential-bearing names from the replay: under the fs sandbox a state
/// captured under another policy must not re-inject what an env-clearing
/// backend just stripped (with the sandbox off the child inherits the
/// parent environment anyway, so in-session exports replay as they are).
fn write_state_source(state: &ShellState, path: &Path, strip_secrets: bool) -> std::io::Result<()> {
    let mut out = String::new();
    for key in &state.unset {
        if valid_env_key(key) && !noise_env_key(key) {
            out.push_str(&format!("unset {key}\n"));
        }
    }
    for (key, value) in &state.env {
        if valid_env_key(key)
            && !noise_env_key(key)
            && !(strip_secrets && ka_sandbox::is_secret_env_name(key))
        {
            out.push_str(&format!("export {key}={}\n", sh_quote(value)));
        }
    }
    std::fs::write(path, out)?;
    restrict_spill_perms(path);
    Ok(())
}

impl Default for BashHand {
    fn default() -> Self {
        Self::new(Default::default())
    }
}

impl Hand for BashHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "bash".to_string(),
            description: "Run a shell command and return combined output. Verbose output from \
                passing commands may be compacted with full raw output parked in a spill file \
                (pass raw=true to bypass). Output is capped (tail kept, full output parked in \
                a spill file); ANSI escapes and carriage-return progress overwrites are stripped \
                unless raw=true. Pass background=true to start a long-running command detached \
                immediately. timeout_ms default 120000, max 3600000."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command line" },
                    "description": { "type": "string", "description": "Short plain-language summary of what the command does (optional)" },
                    "timeout_ms": { "type": "integer", "description": "Timeout in milliseconds" },
                    "cwd": { "type": "string", "description": "Working directory (default: session cwd)" },
                    "raw": { "type": "boolean", "description": "Bypass output compaction/sanitization and return raw output (optional, default false)" },
                    "background": { "type": "boolean", "description": "Start detached as a background job immediately instead of waiting for bash_background_ms (optional, default false)" },
                    "pty": { "type": "boolean", "description": "Run the command under a pseudo-terminal via the Unix `script` CLI (optional, default false)" }
                },
                "required": ["command"]
            }),
            clearance: super::Clearance::Exec,
            read_only: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let noop = |_: String| {};
            self.execute_streaming(args, ctx, &noop).await
        })
    }
}

impl BashHand {
    /// Execute with live progress: while the child runs, output produced
    /// since the last emission is handed to `progress` at most every
    /// [`PREVIEW_TICK_MS`] (ANSI-stripped, capped, one final drain at exit).
    /// The returned [`ToolOutput`] and all caps/spill/kill behavior are
    /// identical to the plain [`Hand::execute`] path.
    ///
    /// A command still running after `ctx.bash_background_ms` (> 0) is
    /// promoted to a job in the shared [`crate::hands::jobs::JobTable`]:
    /// it keeps running, its output streams into a spill file, and a
    /// normal tool result points the model at the `jobs` tool.
    pub fn execute_streaming<'a, P>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
        progress: &'a P,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>>
    where
        P: Fn(String) + Send + Sync,
    {
        Box::pin(async move { self.execute_streaming_checked(args, ctx, progress).await.0 })
    }

    /// Like [`Self::execute_streaming`], also reporting whether secret
    /// redaction modified the child's output (`true` = secret was touched,
    /// used by taint-aware egress escalation).
    pub fn execute_streaming_checked<'a, P>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
        progress: &'a P,
    ) -> Pin<Box<dyn Future<Output = (ToolOutput, bool)> + Send + 'a>>
    where
        P: Fn(String) + Send + Sync,
    {
        Box::pin(async move {
            let Some(command) = args.get("command").and_then(Value::as_str) else {
                return (ToolOutput::err("bash: missing required 'command'"), false);
            };
            let timeout_ms = args
                .get("timeout_ms")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_TIMEOUT_MS)
                .min(MAX_TIMEOUT_MS);
            let persistent = ctx.shell_env.persistent;
            let pty = args.get("pty").and_then(Value::as_bool).unwrap_or(false);
            #[cfg(not(unix))]
            if pty {
                return (
                    ToolOutput::err("bash: pty=true is only supported on Unix"),
                    false,
                );
            }
            #[cfg(unix)]
            if pty && !script_on_path() {
                return (
                    ToolOutput::err(
                        "bash: pty=true requested but the `script` CLI was not found on PATH",
                    ),
                    false,
                );
            }
            let state_cwd = if persistent {
                ctx.spill
                    .shell_state
                    .lock()
                    .cwd
                    .clone()
                    .filter(|p| p.is_dir() && persisted_cwd_in_workspace(ctx, p))
            } else {
                None
            };
            let cwd = args
                .get("cwd")
                .and_then(Value::as_str)
                .map(|p| super::read::resolve(ctx, p))
                .or(state_cwd)
                .unwrap_or_else(|| ctx.cwd.clone());
            let raw = args.get("raw").and_then(Value::as_bool).unwrap_or(false);
            let background = args
                .get("background")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            // Detached-capable spawn: output goes straight into a spill
            // file, the exit code lands in `<spill>.done`, and the child
            // runs in its own process group so it survives session exit.
            let (spill_path, _ptr) = match ctx.spill.slot() {
                Ok(s) => s,
                Err(e) => {
                    return (
                        ToolOutput::err(format!(
                            "bash: cannot create output spill: {e}\n{command}"
                        )),
                        false,
                    );
                }
            };
            restrict_spill_perms(&spill_path);
            let done_path = super::jobs::done_path(&spill_path);
            let pwd_marker = marker_path(&spill_path, ".pwd");
            let env_marker = marker_path(&spill_path, ".env");
            let state_source = marker_path(&spill_path, ".state");
            if persistent {
                for marker in [&pwd_marker, &env_marker] {
                    let _ = std::fs::write(marker, b"");
                    restrict_spill_perms(marker);
                }
            }
            // The session's MCP policy rides *inside* the child shell: a
            // `ka mcp` grandchild enforces toggles it cannot see itself,
            // and env-clearing sandbox backends (bwrap --clearenv, the
            // landlock trampoline) cannot drop it because the shell sets
            // it after the backend starts.
            let session_pairs = crate::mcp::session_env_pairs(self.session_env.read().as_deref());
            let session_prelude = crate::mcp::session_env_prelude(&session_pairs);
            let state_env = if persistent {
                format!(
                    "KA_STATE_PWD={}; KA_STATE_ENV={}; export KA_STATE_PWD KA_STATE_ENV; ",
                    sh_quote(&pwd_marker.to_string_lossy()),
                    sh_quote(&env_marker.to_string_lossy()),
                )
            } else {
                String::new()
            };
            let state_import = if persistent {
                let state = ctx.spill.shell_state.lock();
                if !state.env.is_empty() || !state.unset.is_empty() {
                    let strip_secrets = matches!(ctx.sandbox, ka_sandbox::Policy::Fs { .. });
                    if write_state_source(&state, &state_source, strip_secrets).is_ok() {
                        format!(
                            ". {} 2>/dev/null || true; ",
                            sh_quote(&state_source.to_string_lossy())
                        )
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            let inner = if persistent {
                // `pwd -W` is the MSYS spelling of a native path (Git `sh`
                // reports `/c/…`, `/tmp` otherwise); POSIX shells reject
                // the flag and fall back
                format!(
                    "trap '_ka_rc=$?; pwd -W > \"$KA_STATE_PWD\" 2>/dev/null || pwd > \"$KA_STATE_PWD\"; env > \"$KA_STATE_ENV\" 2>/dev/null; exit \"$_ka_rc\"' EXIT; {command}"
                )
            } else {
                command.to_string()
            };
            let subshell = format!("( {inner} )");
            let body = format!("{session_prelude}{state_env}{state_import}{subshell}");
            let script = if pty {
                #[cfg(target_os = "macos")]
                {
                    format!(
                        "script -q /dev/null sh -c {} > {} 2>&1; echo $? > {}",
                        sh_quote(&body),
                        sh_quote(&spill_path.to_string_lossy()),
                        sh_quote(&done_path.to_string_lossy()),
                    )
                }
                #[cfg(not(target_os = "macos"))]
                {
                    format!(
                        "script -qefc {} /dev/null > {} 2>&1; echo $? > {}",
                        sh_quote(&body),
                        sh_quote(&spill_path.to_string_lossy()),
                        sh_quote(&done_path.to_string_lossy()),
                    )
                }
            } else {
                format!(
                    "{body} > {} 2>&1; echo $? > {}",
                    sh_quote(&spill_path.to_string_lossy()),
                    sh_quote(&done_path.to_string_lossy()),
                )
            };
            // sandbox policy may wrap the command (fail-closed when the
            // configured enforcement tool is missing)
            let argv = match ka_sandbox::wrap_command(&ctx.sandbox, &script, &cwd) {
                Ok(a) => a,
                Err(e) => return (ToolOutput::err(e), false),
            };
            let mut cmd = Command::new(&argv[0]);
            cmd.args(&argv[1..]).current_dir(&cwd);
            // [shell] env policy: all (default) inherits everything;
            // core/none start from the documented floor plus keep/set
            ctx.shell_env.apply_to(&mut cmd);
            // [sandbox] PERM-03: a domain-restricted policy keeps the
            // loopback proxy live and injects its URL (applied LAST so
            // the policy wins over inherited or [shell] env_set proxy
            // vars). bwrap/landlock/firejail already carry the proxy env
            // inside `wrap_command`'s backend argv (--setenv / env_pairs
            // / --env), so only Seatbelt (which inherits the caller's
            // environment) needs the process-level env injection. Skipping
            // the redundant `proxy_env` call on other backends also avoids
            // tearing down a proxy owned by a concurrent restricted call.
            if matches!(ka_sandbox::detect_tool(), Some(ka_sandbox::Tool::Seatbelt)) {
                match ka_sandbox::proxy_env(&ctx.sandbox) {
                    Ok(Some(env)) => {
                        for (name, value) in env.vars() {
                            cmd.env(name, value);
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        return (
                            ToolOutput::err(format!("bash: sandbox proxy: {e}\n{command}")),
                            false,
                        );
                    }
                }
            }
            // CVE-2026-82533: propagate registered loopback control-plane
            // ports to child processes so nested proxies enforce isolation.
            if let Some(ports) = ka_sandbox::control_ports_env() {
                cmd.env("KA_CONTROL_PORTS", ports);
            }
            // the launcher's own stderr (bwrap, `sandbox-exec`, a missing
            // backend) lands in the spill with the command's output: a
            // refused launch explains itself instead of leaving
            // "(no exit status)" alone
            let launcher_stderr = std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(&spill_path)
                .map(std::process::Stdio::from)
                .unwrap_or_else(|_| std::process::Stdio::null());
            let mut child = match child_spawn(&mut cmd, launcher_stderr) {
                Ok(c) => c,
                Err(e) => return (ToolOutput::err(format!("bash spawn: {e}")), false),
            };
            let pid = child.id();
            let _started = Instant::now();
            let started_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            // Abort/timeout safety: while this future is alive the guard
            // kills the process tree on drop (abort cancels in-flight
            // tool futures; the hard timeout path below also hits it).
            let mut guard = KillGuard { pid, armed: true };

            if background {
                // Explicit background launch: register immediately without
                // waiting out `bash_background_ms` (dev servers, watchers).
                guard.disarm();
                let id =
                    ctx.jobs
                        .register(command.to_string(), started_ms, spill_path.clone(), pid);
                ctx.ledger.lock().invalidate_all();
                let ptr = super::jobs::spill_pointer(&spill_path).unwrap_or_default();
                return (
                    ToolOutput {
                        content: format!(
                            "backgrounded as job {id} — keeps running detached; poll with jobs (output {ptr})"
                        ),
                        is_error: false,
                        spill: None,
                        images: Vec::new(),
                    },
                    false,
                );
            }

            // Run: spill-tail previews vs child exit vs the
            // auto-background threshold, all under the hard timeout.
            enum Phase {
                Exited,
                Promote,
            }
            let background_ms = ctx.bash_background_ms;
            let run = async {
                let mut ticker = tokio::time::interval(Duration::from_millis(PREVIEW_TICK_MS));
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                let bg = tokio::time::sleep(Duration::from_millis(background_ms));
                tokio::pin!(bg);
                loop {
                    tokio::select! {
                        _ = ticker.tick() => {
                            let tail = super::jobs::tail_of(&spill_path);
                            if !tail.is_empty() {
                                progress(cap_preview(&tail));
                            }
                        }
                        _ = child.wait() => break Phase::Exited,
                        _ = &mut bg, if background_ms > 0 => break Phase::Promote,
                    }
                }
            };
            let outcome = tokio::time::timeout(Duration::from_millis(timeout_ms), run).await;
            match outcome {
                // hard timeout: the still-armed drop guard kills the tree
                Err(_) => {
                    ctx.ledger.lock().invalidate_all();
                    (
                        ToolOutput::err(format!(
                            "bash: timed out after {timeout_ms}ms (killed):\n{command}"
                        )),
                        false,
                    )
                }
                Ok(Phase::Promote) => {
                    // the command keeps running detached; ka may even exit
                    guard.disarm();
                    let id =
                        ctx.jobs
                            .register(command.to_string(), started_ms, spill_path.clone(), pid);
                    ctx.ledger.lock().invalidate_all();
                    (
                        ToolOutput {
                            content: format!(
                                "backgrounded as job {id} — keeps running detached; poll with jobs"
                            ),
                            is_error: false,
                            spill: None,
                            images: Vec::new(),
                        },
                        false,
                    )
                }
                Ok(Phase::Exited) => {
                    guard.disarm();
                    ctx.ledger.lock().invalidate_all();
                    if persistent {
                        capture_shell_state(ctx, &pwd_marker, &env_marker);
                        let _ = std::fs::remove_file(&pwd_marker);
                        let _ = std::fs::remove_file(&env_marker);
                        let _ = std::fs::remove_file(&state_source);
                    }
                    let spill_len = std::fs::metadata(&spill_path).map(|m| m.len()).unwrap_or(0);
                    let raw_text = read_spill_bounded(&spill_path);
                    let (text, secret_redacted) = super::secrets::redact_checked(&raw_text);
                    // Only rewrite the job spill when the bounded read saw
                    // the whole file; a multi-megabyte log keeps its full
                    // raw content on disk for jobs to read later.
                    if secret_redacted && spill_len <= SPILL_READ_CAP {
                        let _ = std::fs::write(&spill_path, &text);
                        restrict_spill_perms(&spill_path);
                    }
                    // the inner command's code comes from the .done marker
                    // (the outer shell itself exits with echo's status)
                    let code = std::fs::read_to_string(super::jobs::done_path(&spill_path))
                        .ok()
                        .and_then(|t| t.trim().parse::<i32>().ok());
                    let is_error = code.map(|c| c != 0).unwrap_or(true);
                    if code == Some(0) && ctx.bash_output_filter && !raw {
                        if let Some(comp) = crate::output_filter::compress(command, &text) {
                            let pointer = park_redacted(ctx, &text);
                            let mut rendered = comp.render(pointer.as_deref());
                            if rendered.len() > TAIL_CAP + HEAD_CAP {
                                let head: String = rendered.chars().take(HEAD_CAP).collect();
                                let tail: String = rendered
                                    .chars()
                                    .rev()
                                    .take(TAIL_CAP)
                                    .collect::<Vec<_>>()
                                    .into_iter()
                                    .rev()
                                    .collect();
                                let elided = rendered.len().saturating_sub(HEAD_CAP + TAIL_CAP);
                                rendered = format!("{head}\n[…{elided} bytes elided…]\n{tail}");
                            }
                            return (
                                ToolOutput {
                                    content: format!("$ {command}\n{rendered}"),
                                    is_error: false,
                                    spill: pointer,
                                    images: Vec::new(),
                                },
                                secret_redacted,
                            );
                        }
                    }
                    let digest = if is_error {
                        crate::failure_digest::extract(command, &text).unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let capped = cap_output(ctx, &text, raw);
                    let exit_note = match code {
                        Some(0) => String::new(),
                        Some(c) => format!("(exit {c})\n"),
                        None => "(no exit status)\n".to_string(),
                    };
                    let header = format!("{exit_note}$ {command}\n{digest}");
                    let output = if capped.spilled {
                        let pointer = capped.pointer.clone().unwrap_or_default();
                        ToolOutput {
                            content: format!(
                                "{header}{}[output capped; full output at {pointer}]",
                                capped.text
                            ),
                            is_error,
                            spill: capped.pointer,
                            images: Vec::new(),
                        }
                    } else {
                        ToolOutput {
                            content: format!("{header}{}", capped.text),
                            is_error,
                            spill: None,
                            images: Vec::new(),
                        }
                    };
                    (output, secret_redacted)
                }
            }
        })
    }
}

/// Drop guard for a spawned child: while armed, dropping kills the whole
/// process tree. Covers every early return and — crucially — the abort
/// path, where the awaiting future is dropped mid-flight and nothing
/// else would reap the child. The child must lead its own process group
/// (`process_group(0)`), as the bash hand's and every config-named
/// child's do.
pub(crate) struct KillGuard {
    pid: Option<u32>,
    armed: bool,
}

impl KillGuard {
    pub(crate) fn armed(pid: Option<u32>) -> Self {
        Self { pid, armed: true }
    }

    pub(crate) fn disarm(&mut self) {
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
            kill_tree(pid);
        }
    }
}

/// Collapse carriage-return progress-bar overwrites: each line keeps
/// only its final `\r`-delimited segment.
pub fn collapse_cr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (idx, line) in s.split('\n').enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if line.contains('\r') {
            let last = line.rsplit('\r').find(|seg| !seg.is_empty()).unwrap_or("");
            out.push_str(last);
        } else {
            out.push_str(line);
        }
    }
    out
}

/// Strip ANSI escape sequences (CSI runs and OSC strings), keeping
/// printable text only.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            out.push(c);
            continue;
        }
        match chars.peek() {
            Some('[') => {
                chars.next();
                // CSI: parameters + intermediates, then one final byte
                while let Some(&n) = chars.peek() {
                    chars.next();
                    if ('\u{40}'..='\u{7e}').contains(&n) {
                        break;
                    }
                }
            }
            Some(']') => {
                chars.next();
                // OSC: terminated by BEL or ESC \
                while let Some(&n) = chars.peek() {
                    chars.next();
                    if n == '\u{7}' {
                        break;
                    }
                    if n == '\x1b' {
                        chars.next();
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Cap a live preview excerpt: ANSI-stripped, at most the last
/// [`PREVIEW_LINES`] lines and [`PREVIEW_BYTES`] bytes.
pub fn cap_preview(raw: &str) -> String {
    let plain = strip_ansi(raw);
    let mut lines: Vec<&str> = plain.lines().collect();
    if lines.len() > PREVIEW_LINES {
        lines.drain(..lines.len() - PREVIEW_LINES);
    }
    let mut text = lines.join("\n");
    if text.len() > PREVIEW_BYTES {
        let start = text.len() - PREVIEW_BYTES;
        let start = (start..=text.len())
            .find(|&i| text.is_char_boundary(i))
            .unwrap_or(text.len());
        text = text[start..].to_string();
    }
    text
}

/// Finish configuring and spawn the bash child (null stdin/stdout: the
/// output is redirected inside the script; `stderr` is the launcher's own;
/// own process group for clean kills).
fn child_spawn(
    cmd: &mut Command,
    stderr: std::process::Stdio,
) -> std::io::Result<tokio::process::Child> {
    use std::process::Stdio;
    // stdin is null: commands must never compete with crossterm for the
    // terminal's input (a child reading stdin would steal keystrokes).
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr);
    #[cfg(unix)]
    cmd.process_group(0);
    cmd.spawn()
}

/// Single-quote a path for safe shell embedding.
fn sh_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

pub(crate) fn kill_tree(pid: u32) {
    // Bash children run in their own process group (process_group(0)),
    // so a negative-pid kill sweeps the entire tree (shell + any nested
    // subshells + grandchildren) and can never hit the caller's own
    // group. The one-level pkill/direct kill remains as fallback for
    // anything spawned without its own group.
    let script = format!(
        "kill -9 -{pid} 2>/dev/null; pkill -9 -P {pid} 2>/dev/null; kill -9 {pid} 2>/dev/null; true"
    );
    let _ = std::process::Command::new("sh")
        .arg("-c")
        .arg(&script)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

struct Capped {
    text: String,
    spilled: bool,
    pointer: Option<String>,
}

/// Restrict a spill file to owner-only permissions (0600) on Unix so
/// command output cannot be read by other local users.
fn restrict_spill_perms(path: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Park redacted raw output in `ctx.spill` and restrict permissions to 0600.
fn park_redacted(ctx: &HandContext, redacted: &str) -> Option<String> {
    let pointer = ctx.spill.park(redacted).ok();
    if let Some(id) = pointer.as_deref().and_then(|p| p.strip_prefix("spill://")) {
        restrict_spill_perms(&super::spills_root().join(id));
    }
    pointer
}

/// Sanitize terminal control output (ANSI + CR progress overwrites)
/// unless the caller asked for raw bytes.
pub fn sanitize_terminal(raw: &str, preserve_raw: bool) -> String {
    if preserve_raw {
        return raw.to_string();
    }
    collapse_cr(&strip_ansi(raw))
}

/// Read the job spill file at command exit without ever materializing a
/// giant log: files up to 2 MiB read whole; larger files read only a
/// bounded head + tail slice via Seek (a 1 GB log never OOMs ka).
const SPILL_READ_CAP: u64 = 2 * 1024 * 1024;

fn read_spill_bounded(path: &std::path::Path) -> String {
    use std::io::Seek as _;
    let Ok(meta) = std::fs::metadata(path) else {
        return String::new();
    };
    let len = meta.len();
    if len <= SPILL_READ_CAP {
        return std::fs::read(path)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
    }
    let half = (SPILL_READ_CAP / 2) as usize;
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let mut head = vec![0u8; half];
    let head_read = std::io::Read::read(&mut file, &mut head).unwrap_or(0);
    head.truncate(head_read);
    let mut tail = vec![0u8; half];
    let tail_read = if file.seek(std::io::SeekFrom::End(-(half as i64))).is_ok() {
        std::io::Read::read(&mut file, &mut tail).unwrap_or(0)
    } else {
        0
    };
    tail.truncate(tail_read);
    let elided = len.saturating_sub((head.len() + tail.len()) as u64);
    format!(
        "{}\n[…{elided} bytes omitted…]\n{}",
        String::from_utf8_lossy(&head),
        String::from_utf8_lossy(&tail)
    )
}

fn cap_output(ctx: &HandContext, raw: &str, preserve_raw: bool) -> Capped {
    let sanitized = sanitize_terminal(raw, preserve_raw);
    let redacted = super::secrets::redact(&sanitized);
    let line_capped: Vec<String> = redacted
        .lines()
        .map(|l| {
            if l.chars().count() > LINE_CAP {
                let t: String = l.chars().take(LINE_CAP).collect();
                format!("{t}…")
            } else {
                l.to_string()
            }
        })
        .collect();
    let joined = line_capped.join("\n");
    if joined.len() <= TAIL_CAP + HEAD_CAP {
        return Capped {
            text: joined,
            spilled: false,
            pointer: None,
        };
    }
    let head: String = joined.chars().take(HEAD_CAP).collect();
    let tail: String = joined
        .chars()
        .rev()
        .take(TAIL_CAP)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let pointer = park_redacted(ctx, &redacted);
    Capped {
        text: format!(
            "{head}\n[…{} bytes elided…]\n{tail}",
            joined.len() - HEAD_CAP - TAIL_CAP
        ),
        spilled: true,
        pointer,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    #[tokio::test]
    async fn streaming_emits_capped_partials() {
        let dir = std::env::temp_dir().join(format!("ka-bash-stream-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let got: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = got.clone();
        let progress = move |excerpt: String| sink.lock().push(excerpt);
        let out = BashHand::default()
            .execute_streaming(
                &json!({
                    "command": "for i in 1 2 3 4 5 6; do echo line-$i; sleep 0.12; done"
                }),
                &ctx,
                &progress,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("line-6"), "final output complete");
        let partials = got.lock().clone();
        assert!(
            !partials.is_empty(),
            "a slow multi-line command must produce partial previews"
        );
        for p in &partials {
            assert!(p.lines().count() <= PREVIEW_LINES, "line cap: {p:?}");
            assert!(p.len() <= PREVIEW_BYTES, "byte cap: {p:?}");
            assert!(!p.contains('\x1b'), "ansi stripped: {p:?}");
            assert!(p.contains("line-"), "output content: {p:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Under the fs sandbox the persistent-shell replay never re-exports
    /// a secret-bearing name: a state captured under another policy must
    /// not inject credentials into a shell started after the environment
    /// was cleared. With the sandbox off the replay is unchanged.
    #[test]
    fn state_source_strips_secret_env_only_under_the_fs_sandbox() {
        let dir = std::env::temp_dir().join(format!("ka-bash-state-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("state.sh");
        let mut env = std::collections::BTreeMap::new();
        env.insert("OPENAI_API_KEY".to_string(), "sk-secret".to_string());
        env.insert("MY_VAR".to_string(), "kept".to_string());
        let state = ShellState {
            cwd: None,
            env,
            unset: std::collections::BTreeSet::new(),
        };
        write_state_source(&state, &path, true).unwrap();
        let source = std::fs::read_to_string(&path).unwrap();
        assert!(source.contains("MY_VAR"), "ordinary export kept: {source}");
        assert!(
            !source.contains("OPENAI_API_KEY"),
            "secret-bearing name must not be replayed: {source}"
        );
        write_state_source(&state, &path, false).unwrap();
        let source = std::fs::read_to_string(&path).unwrap();
        assert!(
            source.contains("OPENAI_API_KEY"),
            "sandbox off: in-session exports replay unchanged: {source}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cap_preview_strips_ansi_and_keeps_tail() {
        let text = strip_ansi("\x1b[31mred\x1b[0m plain \x1b]0;title\x07end");
        assert_eq!(text, "red plain end");
        let ten: String = (1..=10).map(|i| format!("line-{i}\n")).collect();
        let capped = cap_preview(&ten);
        let lines: Vec<&str> = capped.lines().collect();
        assert_eq!(lines.len(), PREVIEW_LINES, "{capped:?}");
        assert_eq!(lines.first(), Some(&"line-3"), "keeps the tail");
        assert_eq!(lines.last(), Some(&"line-10"));
        let long = format!("x{}y", "é".repeat(1_000));
        let capped = cap_preview(&long);
        assert!(capped.len() <= PREVIEW_BYTES, "byte cap on one long line");
        assert!(capped.ends_with('y'), "tail preserved");
    }

    use parking_lot::Mutex;

    use super::*;

    use crate::hands::jobs::JobTable;
    use crate::hands::{Ledger, Spill};

    fn ctx_for(dir: &std::path::Path) -> HandContext {
        HandContext {
            extra_dirs: Vec::new(),
            cwd: dir.to_path_buf(),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            spill: Arc::new(Spill::new()),
            snapshots: Arc::new(parking_lot::Mutex::new(
                crate::hands::snapshots::Snapshots::inert(),
            )),
            jobs: Arc::new(JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        }
    }

    #[tokio::test]
    async fn runs_and_reports_exit_codes() {
        let dir = std::env::temp_dir().join(format!("ka-bash-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = BashHand::default()
            .execute(&json!({"command": "echo hello"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("hello"));
        let out = BashHand::default()
            .execute(&json!({"command": "exit 3"}), &ctx)
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("(exit 3)"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -------------------------------------------- [shell] env policy
    // Fixture: `sh -c` expansions — `echo` is a builtin, so a stripped
    // environment cannot break the fixture itself.

    async fn probe(ctx: &HandContext, expr: &str) -> String {
        let out = BashHand::default()
            .execute(&json!({"command": format!("echo {expr}")}), ctx)
            .await;
        assert!(!out.is_error, "{expr}: {}", out.content);
        // the hand echoes the command line; the expansion is the tail
        out.content
            .lines()
            .rev()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or_default()
            .to_string()
    }

    thread_local! {
        /// The last child the probe below could not run: what the hand
        /// reported (the backend's refusal, a sandbox denial).
        static CHILD_ERROR: std::cell::RefCell<String> =
            const { std::cell::RefCell::new(String::new()) };
    }

    /// printenv's value for `var` inside the child, None when the
    /// child lacks it (printenv exits 1; the hand's echoed command
    /// line is skipped) or when the child could not run at all (then
    /// [`CHILD_ERROR`] says why). CARGO_PKG_NAME is the inheritance
    /// probe: the test process always has it and a stripped shell never
    /// fabricates it (unlike PATH, which bash rebuilds when absent).
    async fn child_env(ctx: &HandContext, var: &str) -> Option<String> {
        let out = BashHand::default()
            .execute(&json!({"command": format!("printenv {var}")}), ctx)
            .await;
        if out.is_error {
            CHILD_ERROR.with(|slot| *slot.borrow_mut() = out.content);
            return None;
        }
        out.content
            .lines()
            .rev()
            .find(|l| !l.starts_with("$ "))
            .map(|l| l.trim().to_string())
    }

    /// `all` (the default) keeps today's behavior: the child inherits
    /// the full parent environment, and `env_set` rides on top.
    /// CARGO_PKG_NAME is the inheritance probe — the test process
    /// always has it and a stripped child shell never fabricates it
    /// (unlike PATH/HOME, which bash rebuilds when absent).
    #[tokio::test]
    async fn env_policy_all_inherits_and_set_injects() {
        let dir = std::env::temp_dir().join(format!("ka-bash-env-all-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        assert_eq!(
            child_env(&ctx, "CARGO_PKG_NAME").await.as_deref(),
            Some("ka-engine"),
            "parent env inherited by default"
        );
        ctx.shell_env
            .set
            .insert("KA_PERM_PROBE".into(), "via-set".into());
        assert_eq!(probe(&ctx, "\"$KA_PERM_PROBE\"").await, "via-set");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// PERM-03: a domain-restricted sandbox policy injects the loopback
    /// proxy URL into bash children (the sandbox policy wins over
    /// inherited/[shell]-set proxy vars), and an unrestricted policy
    /// injects nothing.
    #[tokio::test]
    async fn domain_policy_injects_proxy_env_into_children() {
        // wrap_command needs an enforcement backend; on hosts without
        // one the fs command fails closed before any env is injected,
        // so the injection itself is only observable where a backend
        // exists — and a bwrap host additionally needs the sandbox-init
        // proxy bridge (the test harness cannot serve as it; ka-sandbox's
        // python stand-in does, where python3 exists)
        if ka_sandbox::detect_tool().is_none() || !crate::hands::test_bridge::available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("ka-bash-proxy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        // /tmp and the spill root ride the allowlist: the hand redirects
        // bash output (and the exit marker) into the spill file
        ctx.sandbox = ka_sandbox::Policy::Fs {
            // the platform temp dir too: macOS' is `/var/folders/…`, not `/tmp`
            allow_write: vec![
                std::env::temp_dir(),
                std::path::PathBuf::from("/tmp"),
                crate::hands::spills_root(),
            ],
            allow_net: false,
            pass_env: Vec::new(),
            net: ka_sandbox::NetDomains {
                allow: vec!["example.com".into()],
                deny: Vec::new(),
            },
            protect_git_internals: true,
        };
        // the proxy env must reach the child even when [shell] env_set
        // tried to set its own proxy: the policy wins (applied last)
        ctx.shell_env
            .set
            .insert("HTTPS_PROXY".into(), "http://10.9.9.9:1".into());
        let proxy = child_env(&ctx, "HTTPS_PROXY").await;
        let proxy = proxy.unwrap_or_else(|| {
            panic!(
                "domain-restricted policy injects HTTPS_PROXY — the sandboxed child reported: {}",
                CHILD_ERROR.with(|slot| slot.borrow().clone())
            )
        });
        assert!(
            proxy.starts_with("http://127.0.0.1:"),
            "policy proxy wins over [shell] env_set: {proxy}"
        );
        let no_proxy = child_env(&ctx, "NO_PROXY").await;
        assert_eq!(
            no_proxy.as_deref(),
            Some(ka_sandbox::proxy::NO_PROXY_LOOPBACK)
        );
        let http = child_env(&ctx, "http_proxy").await;
        // the port can be re-created by a concurrent policy swap in the
        // process-global proxy slot (test runs share one process); the
        // injected loopback shape is what this test pins
        assert!(
            http.as_deref()
                .is_some_and(|v| v.starts_with("http://127.0.0.1:")),
            "lowercase variant injected too: {http:?}"
        );
        // unrestricted policies inject nothing (proxy inert)
        ctx.sandbox = ka_sandbox::Policy::Off;
        ctx.shell_env.set.remove("HTTPS_PROXY");
        assert_eq!(child_env(&ctx, "HTTPS_PROXY").await, None);
        assert_eq!(child_env(&ctx, "NO_PROXY").await, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `none` strips everything except `env_keep` and `env_set`.
    /// The session's MCP policy reaches the child even though it is set
    /// inside the shell (so env-clearing sandbox backends cannot drop it).
    #[tokio::test]
    async fn session_env_rides_the_child_shell() {
        let dir = std::env::temp_dir().join(format!("ka-bash-session-env-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let slot: crate::mcp::SessionSlot = Default::default();
        *slot.write() = Some(vec!["ghost".to_string()]);
        let out = BashHand::new(slot)
            .execute(&json!({"command": "printenv KA_SESSION_MCP"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let line = out
            .content
            .lines()
            .rev()
            .find(|l| !l.starts_with("$ "))
            .map(|l| l.trim().to_string())
            .unwrap_or_default();
        assert_eq!(line, r#"["ghost"]"#, "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn env_policy_none_keeps_only_keep_and_set() {
        let dir = std::env::temp_dir().join(format!("ka-bash-env-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.shell_env.mode = crate::config::ShellEnvMode::None;
        ctx.shell_env.keep.push("CARGO_PKG_NAME".into());
        ctx.shell_env
            .set
            .insert("KA_PERM_PROBE".into(), "via-set".into());
        assert_eq!(
            probe(&ctx, "\"$KA_PERM_PROBE\"").await,
            "via-set",
            "env_set still injects"
        );
        assert_eq!(
            child_env(&ctx, "CARGO_PKG_NAME").await.as_deref(),
            Some("ka-engine"),
            "env_keep passes the named var through"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `none` without keep/set is an empty environment: an inherited
    /// parent var (CARGO_PKG_NAME — present in the test process, never
    /// fabricated by a stripped shell) is gone.
    #[tokio::test]
    async fn env_policy_none_strips_the_floor() {
        let dir = std::env::temp_dir().join(format!("ka-bash-env-bare-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.shell_env.mode = crate::config::ShellEnvMode::None;
        assert_eq!(
            child_env(&ctx, "CARGO_PKG_NAME").await,
            None,
            "inherited vars stripped under none"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `core` carries exactly the documented floor (plus set); a var
    /// outside the floor and not in keep/set is absent.
    #[tokio::test]
    async fn env_policy_core_carries_the_documented_floor() {
        let dir = std::env::temp_dir().join(format!("ka-bash-env-core-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.shell_env.mode = crate::config::ShellEnvMode::Core;
        ctx.shell_env
            .set
            .insert("KA_PERM_PROBE".into(), "via-set".into());
        assert_ne!(
            probe(&ctx, "\"[${PATH:-}]\"").await,
            "[]",
            "PATH inherited under core"
        );
        assert_eq!(probe(&ctx, "\"[$KA_PERM_PROBE]\"").await, "[via-set]");
        assert_eq!(
            child_env(&ctx, "CARGO_PKG_NAME").await,
            None,
            "non-core vars stay out"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `env_keep` passes an extra parent var through `core`.
    #[tokio::test]
    async fn env_policy_core_keep_passes_extra_vars() {
        let dir = std::env::temp_dir().join(format!("ka-bash-env-keep-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.shell_env.mode = crate::config::ShellEnvMode::Core;
        ctx.shell_env.keep.push("CARGO_PKG_NAME".into());
        assert_eq!(
            child_env(&ctx, "CARGO_PKG_NAME").await.as_deref(),
            Some("ka-engine"),
            "kept var present"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn timeout_kills_and_errors() {
        let dir = std::env::temp_dir().join(format!("ka-bash-to-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let started = std::time::Instant::now();
        let out = BashHand::default()
            .execute(&json!({"command": "sleep 5", "timeout_ms": 300}), &ctx)
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("timed out"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "kill must be prompt"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn huge_output_spills() {
        let dir = std::env::temp_dir().join(format!("ka-bash-cap-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = BashHand::default()
            .execute(&json!({"command": "seq 1 60000"}), &ctx)
            .await;
        assert!(!out.is_error);
        assert!(out.spill.is_some(), "expected spill pointer");
        assert!(
            out.content.contains("elided"),
            "{}",
            out.content.chars().take(200).collect::<String>()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn bash_invalidates_ledger() {
        let dir = std::env::temp_dir().join(format!("ka-bash-led-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("f.txt");
        std::fs::write(&f, "v1").unwrap();
        let ctx = ctx_for(&dir);
        let meta = std::fs::metadata(&f).unwrap();
        ctx.ledger.lock().mint(&f, &meta);
        assert_eq!(ctx.ledger.lock().len(), 1);
        BashHand::default()
            .execute(&json!({"command": "true"}), &ctx)
            .await;
        assert!(
            ctx.ledger.lock().is_empty(),
            "any bash run must invalidate the ledger"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Is `pid` alive? (zombie-aware via the jobs helper)
    #[cfg(unix)]
    fn pid_alive(pid: u32) -> bool {
        crate::hands::jobs::pid_alive(Some(pid))
    }

    /// Poll until `pred` holds (or `secs` elapse).
    #[cfg(unix)]
    async fn wait_for(pred: impl Fn() -> bool, secs: u64) -> bool {
        let deadline = std::time::Instant::now() + Duration::from_secs(secs);
        while std::time::Instant::now() < deadline {
            if pred() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        pred()
    }

    /// Unix-only: detached jobs and the process-group sweep that kills
    /// a job and its children have no Windows equivalent.
    #[cfg(unix)]
    #[tokio::test]
    async fn drop_guard_kills_child_when_future_dropped() {
        let dir = std::env::temp_dir().join(format!("ka-bash-drop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let pidfile = dir.join("sleeper.pid");
        let cmd = format!("sleep 30 & echo $! > {}; wait", pidfile.display());
        let hand = BashHand::default();
        let args = json!({"command": cmd});
        let noop = |_: String| {};
        let task = tokio::spawn(async move { hand.execute_streaming(&args, &ctx, &noop).await });
        // wait for the sleeper to publish its pid
        assert!(
            wait_for(|| pidfile.metadata().is_ok(), 5).await,
            "sleeper must start"
        );
        let sleeper: u32 = std::fs::read_to_string(&pidfile)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(pid_alive(sleeper));
        // drop the awaiting future: the guard must kill the whole tree
        task.abort();
        let _ = task.await;
        assert!(
            wait_for(|| !pid_alive(sleeper), 5).await,
            "dropped bash future must not orphan the child (pid {sleeper})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Unix-only: the process-group sweep that kills a job and its
    /// children has no Windows equivalent.
    #[cfg(unix)]
    #[tokio::test]
    async fn background_promotes_running_command_into_a_job() {
        let dir = std::env::temp_dir().join(format!("ka-bash-bg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.bash_background_ms = 80;
        let jobs = ctx.jobs.clone();

        let out = BashHand::default()
            .execute(&json!({"command": "echo started; sleep 30"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("backgrounded as job 1"),
            "{}",
            out.content
        );
        assert!(out.content.contains("poll with jobs"), "{}", out.content);
        // the call returned well before the 30s child finished
        let snap = jobs.snapshot();
        assert_eq!(snap.len(), 1, "exactly one job registered");
        assert_eq!(snap[0].id, 1);
        assert_eq!(snap[0].state, crate::hands::jobs::JobState::Running);
        assert_eq!(snap[0].cmd, "echo started; sleep 30");
        // output streams into the spill file (generous window: the
        // watcher ticks at 300ms but WSL2 spawns can lag far behind)
        assert!(
            wait_for(
                || {
                    std::fs::read_to_string(&snap[0].spill)
                        .map(|s| s.contains("started"))
                        .unwrap_or(false)
                },
                30
            )
            .await,
            "spill file must carry streamed output"
        );

        // jobs kill tears the promoted child down; the watcher records exit
        assert!(jobs.kill(1).is_ok());
        assert!(
            wait_for(
                || jobs.snapshot()[0].state != crate::hands::jobs::JobState::Running,
                5
            )
            .await,
            "killed job must reach a terminal state"
        );
        assert!(matches!(
            jobs.snapshot()[0].state,
            crate::hands::jobs::JobState::Exited(_)
        ));
        assert!(jobs.kill(1).is_err(), "double kill must be an error");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn background_off_by_default_and_fast_commands_never_promote() {
        let dir = std::env::temp_dir().join(format!("ka-bash-bg0-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = BashHand::default()
            .execute(&json!({"command": "echo quick"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("quick"));
        assert!(
            ctx.jobs.snapshot().is_empty(),
            "threshold 0 disables backgrounding"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    fn write_exec_script(path: &std::path::Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, body).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn passing_verbose_output_compacts_parks_spill_and_respects_raw_escape() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("ka-bash-ofilt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let script = bin.join("cargo");
        write_exec_script(
            &script,
            "#!/bin/sh\n\
             echo 'running 120 tests'\n\
             i=0\n\
             while [ $i -lt 120 ]; do\n\
               echo \"test suite::case_$i ... ok\"\n\
               i=$((i + 1))\n\
             done\n\
             echo 'test result: ok. 120 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out'\n",
        );

        let mut ctx = ctx_for(&dir);
        let base_path = std::env::var("PATH").unwrap_or_default();
        ctx.shell_env
            .set
            .insert("PATH".into(), format!("{}:{base_path}", bin.display()));

        // Default: compacts passing output and parks full raw output in spill://
        let out = BashHand::default()
            .execute(&json!({"command": "cargo test"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content
                .contains("<output-filter profile=\"cargo_test\""),
            "{}",
            out.content
        );
        assert!(
            out.content
                .contains("test result: ok. 120 passed; 0 failed"),
            "{}",
            out.content
        );
        assert!(
            !out.content.contains("test suite::case_50 ... ok"),
            "filtered output should drop passing rows: {}",
            out.content
        );
        let ptr = out.spill.as_deref().expect("raw output must be parked");
        assert!(
            out.content.contains(&format!("raw=\"{ptr}\"")),
            "header must reference spill pointer: {}",
            out.content
        );
        let spill_id = ptr.strip_prefix("spill://").unwrap();
        let spill_file = crate::hands::spills_root().join(spill_id);
        let raw_on_disk = std::fs::read_to_string(&spill_file).unwrap();
        assert!(
            raw_on_disk.contains("test suite::case_50 ... ok"),
            "spill file must contain full raw output"
        );
        let mode = std::fs::metadata(&spill_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "spill file must be owner-only (0600)");
        let _ = std::fs::remove_file(&spill_file);

        // Escape hatch: raw = true bypasses output filter completely
        let raw_out = BashHand::default()
            .execute(&json!({"command": "cargo test", "raw": true}), &ctx)
            .await;
        assert!(!raw_out.is_error, "{}", raw_out.content);
        assert!(
            !raw_out.content.contains("<output-filter"),
            "raw=true must bypass compaction: {}",
            raw_out.content
        );
        assert!(
            raw_out.content.contains("test suite::case_50 ... ok"),
            "raw=true must return full output"
        );

        // Config toggle: bash_output_filter = false disables compaction
        ctx.bash_output_filter = false;
        let off_out = BashHand::default()
            .execute(&json!({"command": "cargo test"}), &ctx)
            .await;
        assert!(!off_out.is_error, "{}", off_out.content);
        assert!(!off_out.content.contains("<output-filter"));
        assert!(off_out.content.contains("test suite::case_50 ... ok"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn failing_verbose_command_keeps_failure_digest_untouched() {
        let dir = std::env::temp_dir().join(format!("ka-bash-ofilt-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let script = bin.join("cargo");
        write_exec_script(
            &script,
            "#!/bin/sh\n\
             i=0\n\
             while [ $i -lt 50 ]; do\n\
               echo \"   Compiling dep-$i v0.1.0\"\n\
               i=$((i + 1))\n\
             done\n\
             echo \"thread 'demo::boom' panicked at crates/ka-engine/src/demo.rs:9:5:\"\n\
             echo 'test demo::boom ... FAILED'\n\
             echo 'test result: FAILED. 0 passed; 1 failed'\n\
             exit 101\n",
        );

        let mut ctx = ctx_for(&dir);
        let base_path = std::env::var("PATH").unwrap_or_default();
        ctx.shell_env
            .set
            .insert("PATH".into(), format!("{}:{base_path}", bin.display()));

        let out = BashHand::default()
            .execute(&json!({"command": "cargo test"}), &ctx)
            .await;
        assert!(out.is_error, "{}", out.content);
        assert!(
            !out.content.contains("<output-filter"),
            "failing commands must never use output_filter: {}",
            out.content
        );
        assert!(
            out.content.contains("<failure-digest profile=\"cargo\">"),
            "failing commands must preserve failure_digest: {}",
            out.content
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stdin_is_null_so_children_never_wait_on_terminal() {
        let dir = std::env::temp_dir().join(format!("ka-bash-stdin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = BashHand::default()
            .execute(
                &json!({"command": "cat; echo after-cat", "timeout_ms": 3000}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("after-cat"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn strips_ansi_and_cr_progress_unless_raw() {
        let dir = std::env::temp_dir().join(format!("ka-bash-ansi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let cmd = r"printf '\033[31mred\033[0m\nstep1\rstep2\n'";
        let out = BashHand::default()
            .execute(&json!({"command": cmd}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(!out.content.contains('\x1b'), "{:?}", out.content);
        assert!(!out.content.contains('\r'), "{:?}", out.content);
        assert!(out.content.contains("red"), "{:?}", out.content);
        assert!(out.content.contains("step2"), "{:?}", out.content);
        assert!(
            !out.content.lines().any(|l| l == "step1"),
            "progress overwrite collapsed: {:?}",
            out.content
        );

        let raw = BashHand::default()
            .execute(&json!({"command": cmd, "raw": true}), &ctx)
            .await;
        assert!(!raw.is_error, "{}", raw.content);
        assert!(raw.content.contains('\x1b'), "{:?}", raw.content);
        assert!(raw.content.contains("step1\rstep2"), "{:?}", raw.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Unix-only: the process-group sweep that kills a job and its
    /// children has no Windows equivalent.
    #[cfg(unix)]
    #[tokio::test]
    async fn explicit_background_true_registers_job_immediately() {
        let dir = std::env::temp_dir().join(format!("ka-bash-bgflag-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        assert_eq!(ctx.bash_background_ms, 0);
        let out = BashHand::default()
            .execute(
                &json!({"command": "echo explicit-bg; sleep 30", "background": true}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("backgrounded as job 1"),
            "{}",
            out.content
        );
        assert!(out.content.contains("spill://"), "{}", out.content);
        let snap = ctx.jobs.snapshot();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].state, crate::hands::jobs::JobState::Running);
        assert!(ctx.jobs.kill(1).is_ok());
        assert!(
            wait_for(
                || matches!(
                    ctx.jobs.snapshot().first().map(|j| j.state),
                    Some(crate::hands::jobs::JobState::Exited(_))
                ),
                5
            )
            .await
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_spill_read_never_materializes_giant_logs() {
        let dir = std::env::temp_dir().join(format!("ka-bash-bounded-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("big.log");
        let mut body = String::from("HEAD-MARKER\n");
        for i in 0..120_000 {
            body.push_str(&format!("middle line {i}\n"));
        }
        body.push_str("TAIL-MARKER\n");
        std::fs::write(&path, &body).unwrap();
        assert!(std::fs::metadata(&path).unwrap().len() > SPILL_READ_CAP);
        let got = read_spill_bounded(&path);
        assert!(
            got.len() < SPILL_READ_CAP as usize + 200,
            "bounded: {}",
            got.len()
        );
        assert!(
            got.starts_with("HEAD-MARKER"),
            "{}",
            &got[..40.min(got.len())]
        );
        assert!(got.contains("TAIL-MARKER"), "tail preserved");
        assert!(
            got.contains("bytes omitted"),
            "elision marker: {}",
            &got[..40.min(got.len())]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whether some output line is a `pwd` naming `expected` (`pwd -W`
    /// spells a native path with `/`, POSIX shells print it as it is).
    fn pwd_names(content: &str, expected: &Path) -> bool {
        let want = crate::canonicalize(expected).unwrap_or_else(|_| expected.to_path_buf());
        content
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .any(|line| crate::canonicalize(line).is_ok_and(|p| p == want))
    }

    #[tokio::test]
    async fn persistent_shell_preserves_cwd_and_env_bounded_to_workspace() {
        let dir = std::env::temp_dir().join(format!("ka-bash-persist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.shell_env.persistent = true;

        let out = BashHand::default()
            .execute(
                &json!({"command": "cd sub && export KA_PERSIST_PROBE=from-shell"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);

        let out = BashHand::default()
            .execute(
                &json!({"command": "pwd -W 2>/dev/null || pwd; echo $KA_PERSIST_PROBE"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            pwd_names(&out.content, &dir.join("sub")),
            "cwd must persist: {}",
            out.content
        );
        assert!(
            out.content.contains("from-shell"),
            "exported env must persist: {}",
            out.content
        );

        // Escaping the workspace root does not update the persisted cwd.
        let out = BashHand::default()
            .execute(&json!({"command": "cd /tmp"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let out = BashHand::default()
            .execute(&json!({"command": "pwd -W 2>/dev/null || pwd"}), &ctx)
            .await;
        assert!(
            pwd_names(&out.content, &dir.join("sub")),
            "outside-workspace cd must be ignored: {}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn persistent_shell_is_off_by_default() {
        let dir = std::env::temp_dir().join(format!("ka-bash-nopersist-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let ctx = ctx_for(&dir);
        assert!(!ctx.shell_env.persistent);
        let out = BashHand::default()
            .execute(&json!({"command": "cd sub"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let out = BashHand::default()
            .execute(&json!({"command": "pwd"}), &ctx)
            .await;
        assert!(
            !out.content.contains(&dir.join("sub").display().to_string()),
            "cwd must not persist by default: {}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pty_mode_allocates_tty_and_strips_ansi() {
        if !script_on_path() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("ka-bash-pty-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = BashHand::default()
            .execute(
                &json!({
                    "command": "test -t 0 && echo HAS_TTY || echo NO_TTY; printf '\\033[31mred\\033[0m\\n'",
                    "pty": true
                }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("HAS_TTY"), "{}", out.content);
        assert!(out.content.contains("red"), "{}", out.content);
        assert!(
            !out.content.contains('\x1b'),
            "ansi must be stripped: {:?}",
            out.content
        );

        let out = BashHand::default()
            .execute(
                &json!({"command": "test -t 0 && echo HAS_TTY || echo NO_TTY"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("NO_TTY"), "{}", out.content);

        // Exit status propagates through script -e.
        let out = BashHand::default()
            .execute(&json!({"command": "exit 7", "pty": true}), &ctx)
            .await;
        assert!(out.is_error, "{}", out.content);
        assert!(out.content.contains("(exit 7)"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
