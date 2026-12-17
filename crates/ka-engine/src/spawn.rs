//! Config-named child shell commands: the processes ka starts because a
//! configuration file or a skill told it to — `[verify] test`, the
//! `[[verify.lints]]` commands, a task contract's `verify`, the
//! `` !`command` `` lines of a `SKILL.md`, and `[[hooks]]` command hooks.
//!
//! These are executables launched without the bash hand's permission gate,
//! so they get the gate's containment instead: the session's `fs` sandbox
//! wraps them when it is on (fail-closed — a policy this host cannot
//! enforce refuses the launch), they run on the core environment plus
//! `[shell] env_keep` / `env_set` — never on ka's own environment, so the
//! parent's API keys do not leak into a test runner or a hook — and each
//! one leads its own process group so a timeout kills the whole tree.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use tokio::process::Command;

use crate::config::{CORE_ENV_VARS, ShellEnvMode, ShellEnvPolicy};

/// How a config-named child launches: the session's sandbox policy and
/// `[shell]` environment policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildLaunch {
    /// The session sandbox policy (`[sandbox]`): `Fs` wraps every child.
    pub sandbox: ka_sandbox::Policy,
    /// The session's `[shell]` policy. Only its `env_keep` / `env_set`
    /// reach config-named children, on the core floor — see
    /// [`child_env_policy`].
    pub shell_env: ShellEnvPolicy,
}

impl ChildLaunch {
    pub fn new(sandbox: ka_sandbox::Policy, shell_env: ShellEnvPolicy) -> Self {
        Self { sandbox, shell_env }
    }
}

/// The environment a config-named child inherits: the core shell vars
/// plus the session's `env_keep` / `env_set` — never the full parent
/// environment, whatever `[shell] env = "all"` grants bash children.
/// `core` and `none` stay as narrow as configured; `env_keep` is the
/// explicit way to pass one more variable through.
pub fn child_env_policy(session: &ShellEnvPolicy) -> ShellEnvPolicy {
    ShellEnvPolicy {
        mode: match session.mode {
            ShellEnvMode::All => ShellEnvMode::Core,
            narrow => narrow,
        },
        keep: session.keep.clone(),
        set: session.set.clone(),
        persistent: false,
    }
}

/// `name` is usable as a shell variable name (the only kind an `env_set`
/// entry may become in a script).
fn is_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// POSIX single-quote `s` for safe interpolation into a `sh -c` script:
/// wrap in `'…'` with embedded quotes escaped as `'\''`.
pub(crate) fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

/// Build the `sh -c` command running `script` in `cwd` under `launch`
/// (see the module doc): `stdout` / `stderr` piped, stdin closed unless
/// the caller reopens it, killed with its process group on drop.
///
/// `Err` = fail closed: the sandbox is on and this host cannot enforce
/// it, its domain proxy cannot start, or an `env_set` key is not a
/// variable name.
pub fn config_child_command(
    script: &str,
    cwd: &Path,
    launch: &ChildLaunch,
) -> Result<Command, String> {
    let (argv, env) = config_child_argv(script, cwd, launch)?;
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]).current_dir(cwd);
    env.apply_to(&mut cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    // own process group: a timeout or an abort sweeps the whole tree
    #[cfg(unix)]
    cmd.process_group(0);
    Ok(cmd)
}

/// The launcher argv and launcher environment policy for a config-named
/// child: `["sh", "-c", script]` plus the core floor with the sandbox
/// off; the sandbox launcher's argv with it on (the script then carries
/// the `env_set` exports, so an env-clearing backend cannot drop them).
fn config_child_argv(
    script: &str,
    cwd: &Path,
    launch: &ChildLaunch,
) -> Result<(Vec<String>, ShellEnvPolicy), String> {
    let mut env = child_env_policy(&launch.shell_env);
    // `env_set` rides inside the shell, set after the backend starts — like
    // the bash hand's session prelude — so an env-clearing backend cannot
    // drop it; the launcher itself never carries it.
    let mut full = String::new();
    for (name, value) in &env.set {
        if !is_env_name(name) {
            return Err(format!(
                "[shell] env_set key {name:?} is not a variable name — refusing to launch"
            ));
        }
        full.push_str(&format!("export {}={};\n", name, sh_quote(value)));
    }
    env.set.clear();
    full.push_str(script);
    // an env-clearing backend keeps only the pass-through names: the core
    // floor (paths and names, never secrets) and the session's `env_keep`
    let policy = match &launch.sandbox {
        ka_sandbox::Policy::Off => ka_sandbox::Policy::Off,
        ka_sandbox::Policy::Fs {
            allow_write,
            allow_net,
            pass_env,
            net,
            protect_git_internals,
        } => {
            let mut names = pass_env.clone();
            for name in CORE_ENV_VARS
                .iter()
                .filter(|_| env.mode != ShellEnvMode::None)
                .map(|name| (*name).to_string())
                .chain(env.keep.iter().filter(|n| is_env_name(n)).cloned())
            {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            ka_sandbox::Policy::Fs {
                allow_write: allow_write.clone(),
                allow_net: *allow_net,
                pass_env: names,
                net: net.clone(),
                protect_git_internals: *protect_git_internals,
            }
        }
    };
    let argv = ka_sandbox::wrap_command(&policy, &full, cwd)?;
    Ok((argv, env))
}

/// Run a [`config_child_command`] child to completion under `timeout`.
/// On expiry the whole process group is killed and `Err` names the
/// timeout; a spawn or wait failure is `Err` too. `Err` messages lead
/// with `label` when it is not empty (`"skill command: timed out …"`).
pub async fn run_to_completion(
    mut cmd: Command,
    timeout: Duration,
    label: &str,
) -> Result<std::process::Output, String> {
    let labelled = |what: String| {
        if label.is_empty() {
            what
        } else {
            format!("{label}: {what}")
        }
    };
    let child = cmd
        .spawn()
        .map_err(|e| labelled(format!("failed to spawn: {e}")))?;
    let pid = child.id();
    // armed until the child has exited: the timeout below, an early
    // return, or the awaiting future being dropped (abort) all sweep
    // the whole process group
    let mut guard = crate::hands::bash::KillGuard::armed(pid);
    let outcome = tokio::time::timeout(timeout, child.wait_with_output()).await;
    // a clean exit is the only outcome that leaves nothing to sweep
    if matches!(outcome, Ok(Ok(_))) {
        guard.disarm();
    }
    match outcome {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(e)) => Err(labelled(e.to_string())),
        Err(_) => Err(labelled(format!(
            "timed out after {}s (killed)",
            timeout.as_secs()
        ))),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-spawn-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// What a config-named child under `launch` sees in `var`: `None`
    /// when it is unset, else its value (empty values are values).
    async fn env_of(launch: &ChildLaunch, var: &str) -> Option<String> {
        let dir = scratch("env");
        let script = format!(
            "if [ \"${{{var}+set}}\" = set ]; then printf 'set:%s' \"${var}\"; else printf 'unset'; fi"
        );
        let cmd = config_child_command(&script, &dir, launch).unwrap();
        let out = run_to_completion(cmd, Duration::from_secs(10), "probe")
            .await
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(out.status.success(), "probe for {var} failed: {text}");
        text.strip_prefix("set:").map(str::to_string)
    }

    /// Whatever `[shell] env` says for bash children, a config-named child
    /// gets the core floor: PATH yes, an ordinary parent variable no;
    /// `env_keep` passes one through and `env_set` injects one.
    #[tokio::test]
    async fn config_children_run_on_the_core_floor_not_the_parent_environment() {
        let all = ChildLaunch::new(
            ka_sandbox::Policy::Off,
            ShellEnvPolicy {
                mode: ShellEnvMode::All,
                ..Default::default()
            },
        );
        // `CARGO_PKG_NAME` is in the test process's environment and is not
        // a core variable: the bash hand would inherit it, we must not
        let inherited = std::env::var("CARGO_PKG_NAME").unwrap_or_default();
        assert!(!inherited.is_empty(), "cargo sets CARGO_PKG_NAME for tests");
        assert_eq!(
            env_of(&all, "CARGO_PKG_NAME").await,
            None,
            "the parent environment must not leak into a config-named child"
        );
        // MSYS `sh` rewrites PATH into its POSIX spelling on Windows
        #[cfg(not(windows))]
        assert_eq!(
            env_of(&all, "PATH").await,
            std::env::var("PATH").ok(),
            "PATH is inherited from the parent under the core floor"
        );

        // `env_keep` / `env_set` are the explicit passthrough
        let keep = ChildLaunch::new(
            ka_sandbox::Policy::Off,
            ShellEnvPolicy {
                mode: ShellEnvMode::All,
                keep: vec!["CARGO_PKG_NAME".to_string()],
                set: [("KA_PROBE_SET".to_string(), "via set".to_string())]
                    .into_iter()
                    .collect(),
                persistent: false,
            },
        );
        assert_eq!(
            env_of(&keep, "CARGO_PKG_NAME").await.as_deref(),
            Some(inherited.as_str())
        );
        assert_eq!(
            env_of(&keep, "KA_PROBE_SET").await.as_deref(),
            Some("via set")
        );

        // `none` drops the floor too (`sh` hands its children a default
        // PATH, so HOME is the probe)
        #[cfg(unix)]
        let none = ChildLaunch::new(
            ka_sandbox::Policy::Off,
            ShellEnvPolicy {
                mode: ShellEnvMode::None,
                ..Default::default()
            },
        );
        // MSYS `sh` derives HOME from USERPROFILE on Windows
        #[cfg(unix)]
        assert_eq!(
            env_of(&none, "HOME").await,
            None,
            "`none` keeps no parent var"
        );
    }

    /// A child that outlives its timeout is killed together with the
    /// process group it spawned.
    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_kills_the_whole_process_group() {
        let dir = scratch("kill");
        let marker = dir.join("grandchild");
        let script = format!("( sleep 2; touch {} ) & wait", marker.display());
        let cmd = config_child_command(
            &script,
            &dir,
            &ChildLaunch::new(ka_sandbox::Policy::Off, ShellEnvPolicy::default()),
        )
        .unwrap();
        let started = std::time::Instant::now();
        let err = run_to_completion(cmd, Duration::from_millis(300), "probe")
            .await
            .unwrap_err();
        assert!(
            err.contains("probe: timed out after"),
            "the error names the label and the timeout: {err}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "the timeout must return promptly: {:?}",
            started.elapsed()
        );
        // the grandchild (2 s) would have landed had the group survived
        tokio::time::sleep(Duration::from_millis(2500)).await;
        assert!(
            !marker.exists(),
            "a timed-out config child must not leave grandchildren running"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `env_set` rides inside the script: a value with shell
    /// metacharacters arrives verbatim and executes nothing, and a key
    /// that is not a variable name refuses the launch.
    #[tokio::test]
    async fn env_set_values_are_quoted_into_the_script() {
        let dir = scratch("quote");
        let marker = dir.join("injected");
        let value = format!("x'; touch {}; echo '", marker.display());
        let launch = ChildLaunch::new(
            ka_sandbox::Policy::Off,
            ShellEnvPolicy {
                mode: ShellEnvMode::Core,
                set: [("KA_PROBE".to_string(), value.clone())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            },
        );
        let cmd = config_child_command("printf '%s' \"$KA_PROBE\"", &dir, &launch).unwrap();
        let out = run_to_completion(cmd, Duration::from_secs(10), "probe")
            .await
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&out.stdout), value);
        assert!(!marker.exists(), "an env_set value must never execute");

        let bogus = ChildLaunch::new(
            ka_sandbox::Policy::Off,
            ShellEnvPolicy {
                mode: ShellEnvMode::Core,
                set: [("NOT A NAME".to_string(), "x".to_string())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            },
        );
        let err = config_child_command("true", &dir, &bogus).unwrap_err();
        assert!(err.contains("not a variable name"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With the sandbox on, the child runs through the sandbox launcher
    /// (never a bare `sh`); a policy this host cannot enforce refuses the
    /// launch. Off, it is the plain `sh -c`.
    #[test]
    fn sandbox_policy_wraps_or_refuses_fail_closed() {
        let dir = scratch("wrap");
        let script = "printf '%s' \"$PATH\"";
        let launch = ChildLaunch::new(
            ka_sandbox::Policy::fs(vec![dir.clone()]),
            ShellEnvPolicy {
                keep: vec!["KA_PROBE_KEEP".to_string()],
                ..Default::default()
            },
        );
        match config_child_argv(script, &dir, &launch) {
            Ok((argv, _)) => {
                assert_eq!(argv.last().map(String::as_str), Some(script));
                assert!(
                    argv.first().map(String::as_str) != Some("sh"),
                    "a sandboxed child must not launch bare: {argv:?}"
                );
                assert!(
                    ka_sandbox::detect_tool().is_some(),
                    "no backend on this host — the launch should have been refused"
                );
            }
            Err(err) => {
                assert!(
                    ka_sandbox::detect_tool().is_none(),
                    "a backend exists on this host, so the wrap had no reason to fail: {err}"
                );
                assert!(err.contains("refusing to run unsandboxed"), "{err}");
            }
        }
        let off = config_child_argv(
            script,
            &dir,
            &ChildLaunch::new(ka_sandbox::Policy::Off, ShellEnvPolicy::default()),
        )
        .unwrap()
        .0;
        assert_eq!(
            off,
            vec!["sh".to_string(), "-c".to_string(), script.to_string()]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
