//! Test-only stand-in for the bwrap proxy bridge. Under a
//! domain-restricted policy the bwrap backend runs the bridge as the
//! sandbox init and re-execs the running binary with
//! `ka-sandbox-proxy-bridge` — a libtest harness cannot dispatch that,
//! so tests that launch a real sandboxed child install ka-sandbox's
//! python helper as the bridge instead (the production bridge is
//! `ka ka-sandbox-proxy-bridge`, covered by ka-sandbox's own suites).

use std::path::PathBuf;
use std::sync::LazyLock;

const HELPER: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../ka-sandbox/tests/support/proxy_bridge_helper.py"
));

/// The installed helper, or `None` when this host can neither run bwrap
/// sandboxes nor python3 (the caller skips its launch-level check).
static INSTALLED: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
    if ka_sandbox::detect_tool() != Some(ka_sandbox::Tool::Bubblewrap) {
        // another backend wraps the command without a bridge
        return Some(PathBuf::new());
    }
    let python = std::process::Command::new("python3")
        .args(["-c", "import sys; print(sys.executable)"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|path| !path.is_empty())?;
    // helpers of test processes that are gone are dead weight
    sweep_stale_helpers();
    let dir = std::env::temp_dir().join(format!("ka-engine-test-bridge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).ok()?;
    // the sandbox clears PATH: the shebang names the interpreter absolutely
    let script = HELPER.replacen("#!/usr/bin/env python3", &format!("#!{python}"), 1);
    let path = dir.join("proxy_bridge.py");
    std::fs::write(&path, script).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).ok()?;
    }
    ka_sandbox::set_proxy_bridge_exe(path.clone());
    Some(path)
});

/// Whether a real bwrap launch can relay through the test bridge.
pub(crate) fn available() -> bool {
    INSTALLED.is_some()
}

/// Remove `ka-engine-test-bridge-<pid>` directories whose pid is gone
/// (`/proc` is the oracle; without it nothing is swept).
#[cfg(unix)]
fn sweep_stale_helpers() {
    const PREFIX: &str = "ka-engine-test-bridge-";
    if !std::path::Path::new("/proc/self").exists() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(pid) = name.strip_prefix(PREFIX) else {
            continue;
        };
        if !pid.is_empty()
            && pid.bytes().all(|b| b.is_ascii_digit())
            && !std::path::Path::new("/proc").join(pid).exists()
        {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(not(unix))]
fn sweep_stale_helpers() {}
