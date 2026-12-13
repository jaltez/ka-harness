//! Filesystem-backed live session status markers for `ka board`.
//!
//! Zero daemons: every active `ka` process writes a small atomic JSON marker
//! under `<KA_DATA_DIR>/live/<strand_id>.json` on state transitions and
//! removes it on clean exit. Crashed sessions are pruned by checking PID
//! liveness without `unsafe` code.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Live execution state of a `ka` session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LiveState {
    Working,
    Blocked,
    Idle,
    Done,
    Error,
}

impl LiveState {
    /// Priority rank for cockpit display: `blocked` first (needs attention),
    /// then `working`, `error`, `idle`, `done`.
    pub fn sort_rank(self) -> u8 {
        match self {
            Self::Blocked => 0,
            Self::Working => 1,
            Self::Error => 2,
            Self::Idle => 3,
            Self::Done => 4,
        }
    }

    /// Short uppercase label for tables and badges.
    pub fn label(self) -> &'static str {
        match self {
            Self::Blocked => "BLOCKED",
            Self::Working => "WORKING",
            Self::Idle => "IDLE",
            Self::Done => "DONE",
            Self::Error => "ERROR",
        }
    }
}

/// One live session status marker serialized to `<KA_DATA_DIR>/live/<id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LiveSession {
    pub strand_id: String,
    pub pid: u32,
    pub cwd: String,
    pub branch: Option<String>,
    pub title: String,
    pub model: String,
    pub state: LiveState,
    pub blocked_reason: Option<String>,
    pub turns: u32,
    pub cost_usd: f64,
    pub serve_url: Option<String>,
    pub updated_ms: u64,
}

/// Directory holding live session markers: `<KA_DATA_DIR>/live`.
pub fn live_dir() -> PathBuf {
    crate::data_dir().join("live")
}

/// Current wall-clock timestamp in milliseconds since Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Sanitize a strand id into a safe single filename stem.
fn sanitize_id(strand_id: &str) -> String {
    let clean: String = strand_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        .collect();
    if clean.is_empty() {
        "session".to_string()
    } else {
        clean
    }
}

/// Path to the marker file for `strand_id` inside `dir`.
pub fn marker_path(dir: &Path, strand_id: &str) -> PathBuf {
    dir.join(format!("{}.json", sanitize_id(strand_id)))
}

/// Atomically write a live session marker (`write .tmp` + `0600` + `rename`).
pub fn write_live_session(dir: &Path, session: &LiveSession) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let final_path = marker_path(dir, &session.strand_id);
    let tmp_path = dir.join(format!(
        ".{}.{}.tmp",
        sanitize_id(&session.strand_id),
        std::process::id()
    ));
    let payload = serde_json::to_vec_pretty(session).map_err(io::Error::other)?;
    fs::write(&tmp_path, payload)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp_path, &final_path)
}

/// Read a single live session marker from disk.
pub fn read_live_session(path: &Path) -> io::Result<LiveSession> {
    let bytes = fs::read(path)?;
    serde_json::from_slice(&bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Best-effort removal of a live session marker.
pub fn remove_live_session(dir: &Path, strand_id: &str) {
    let _ = fs::remove_file(marker_path(dir, strand_id));
}

/// Check whether `pid` is still alive without using `unsafe`.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        use std::process::{Command, Stdio};
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(not(unix))]
    {
        let _ = pid;
        true
    }
}

/// Sort sessions for cockpit display: `blocked` first, then `working`,
/// `error`, `idle`, `done`; newest `updated_ms` first within the same state.
pub fn sort_sessions(sessions: &mut [LiveSession]) {
    sessions.sort_by(|a, b| {
        a.state
            .sort_rank()
            .cmp(&b.state.sort_rank())
            .then_with(|| b.updated_ms.cmp(&a.updated_ms))
            .then_with(|| a.strand_id.cmp(&b.strand_id))
    });
}

/// Scan `dir`, prune markers whose PID is no longer alive (or whose JSON is
/// unreadable), and return the surviving live sessions sorted by priority.
pub fn prune_stale_entries(dir: &Path) -> io::Result<Vec<LiveSession>> {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };

    let mut live = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        match read_live_session(&path) {
            Ok(session) => {
                if is_pid_alive(session.pid) {
                    live.push(session);
                } else {
                    let _ = fs::remove_file(&path);
                }
            }
            Err(_) => {
                let _ = fs::remove_file(&path);
            }
        }
    }

    sort_sessions(&mut live);
    Ok(live)
}

/// RAII guard that maintains a live session marker and removes it on drop.
pub struct LivePresence {
    dir: PathBuf,
    session: LiveSession,
    active: bool,
}

impl LivePresence {
    /// Create a guard and immediately write the initial marker.
    pub fn start(dir: PathBuf, mut session: LiveSession) -> Self {
        session.updated_ms = now_ms();
        let _ = write_live_session(&dir, &session);
        Self {
            dir,
            session,
            active: true,
        }
    }

    /// Mutate the session metadata and flush an atomic update.
    pub fn update(&mut self, f: impl FnOnce(&mut LiveSession)) {
        f(&mut self.session);
        self.session.updated_ms = now_ms();
        let _ = write_live_session(&self.dir, &self.session);
    }

    /// Current snapshot of the tracked session.
    pub fn session(&self) -> &LiveSession {
        &self.session
    }

    /// Explicitly remove the marker early.
    pub fn finish(&mut self) {
        if self.active {
            remove_live_session(&self.dir, &self.session.strand_id);
            self.active = false;
        }
    }
}

impl Drop for LivePresence {
    fn drop(&mut self) {
        self.finish();
    }
}
