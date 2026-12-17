//! Filesystem-backed live session status markers for `ka board`.
//!
//! Zero daemons: every active `ka` process writes a small atomic JSON marker
//! under `<KA_DATA_DIR>/live/<strand_id>.json` on state transitions and
//! removes it on clean exit. Crashed sessions are pruned by checking PID
//! liveness without `unsafe` code.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// A marker's heartbeat counts as proof of life for this long. Only
/// platforms without a cheap PID probe (Windows) ever need it.
pub const STALE_HEARTBEAT_MS: u64 = 120_000;

/// An orphaned `.tmp` file from an interrupted marker write is swept
/// once it is this old, whatever process wrote it.
const ORPHAN_TMP_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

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

/// What one sweep of a live directory removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Sweep {
    /// Markers whose process is gone (or whose JSON is unreadable).
    pub markers_removed: usize,
    /// Orphaned `.tmp` files left by interrupted marker writes.
    pub tmp_removed: usize,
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

/// Whether a marker written at `updated_ms` still counts as proof that
/// its process is running (heartbeat within [`STALE_HEARTBEAT_MS`]).
pub fn heartbeat_is_fresh(updated_ms: u64, now_ms: u64) -> bool {
    now_ms.saturating_sub(updated_ms) <= STALE_HEARTBEAT_MS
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

/// Whether `name` is one of the temporary files [`write_live_session`]
/// writes before its rename (`.<stem>.<pid>.tmp`).
fn is_tmp_marker(name: &str) -> bool {
    name.starts_with('.') && name.ends_with(".tmp")
}

/// The pid an orphaned `.tmp` marker names, when its name still has the
/// `.<stem>.<pid>.tmp` shape.
fn tmp_owner_pid(name: &str) -> Option<u32> {
    name.trim_start_matches('.')
        .trim_end_matches(".tmp")
        .rsplit_once('.')?
        .1
        .parse()
        .ok()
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

/// Check whether `pid` is still running without using `unsafe`.
pub fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        linux_pid_alive(pid)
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
    #[cfg(windows)]
    {
        // Windows has neither /proc nor signal 0: `tasklist` filtered
        // to the pid is the probe. A probe that cannot run answers
        // "not running" — callers fall back to the heartbeat TTL.
        tasklist_output(pid).is_some_and(|out| tasklist_reports_pid(&out, pid))
    }
}

/// Linux: `/proc/<pid>/stat` exists while the process does — including
/// as a zombie. The bare `/proc/<pid>` directory of a crashed ka stays
/// listed until its parent collects it, so the state field decides.
#[cfg(target_os = "linux")]
fn linux_pid_alive(pid: u32) -> bool {
    std::fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| proc_stat_running(&stat))
}

/// The state field of a `/proc/<pid>/stat` line: the first character
/// after the comm, which is parenthesized and may itself contain
/// spaces and parentheses (`ka (beta)`). `Z` (zombie) and `X`/`x`
/// (dying) are not running.
#[cfg(any(target_os = "linux", test))]
fn proc_stat_running(stat: &str) -> bool {
    stat.trim_end()
        .rsplit_once(')')
        .and_then(|(_, rest)| rest.trim_start().chars().next())
        .is_some_and(|state| !matches!(state, 'Z' | 'X' | 'x'))
}

/// The `tasklist` listing for `pid`, `None` when the probe cannot run.
#[cfg(windows)]
fn tasklist_output(pid: u32) -> Option<String> {
    use std::process::{Command, Stdio};
    let out = Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Whether a `tasklist /FO CSV /NH` listing carries a row for `pid`
/// (`"image","1234",…`). The localized "no tasks match" info line has
/// no second CSV field and matches nothing.
#[cfg(any(windows, test))]
fn tasklist_reports_pid(stdout: &str, pid: u32) -> bool {
    stdout.lines().any(|line| {
        line.split(',')
            .nth(1)
            .is_some_and(|field| field.trim().trim_matches('"').parse::<u32>() == Ok(pid))
    })
}

/// Whether the process behind `session` is still running.
///
/// Unix reads the kernel's own answer. Windows cannot probe cheaply
/// (each probe spawns `tasklist`), so a fresh heartbeat is proof of
/// life on its own and only stale markers pay for the probe — and a
/// stale marker whose probe cannot run is dead, which is the
/// heartbeat-TTL fallback.
pub fn is_session_alive(session: &LiveSession) -> bool {
    #[cfg(windows)]
    {
        if heartbeat_is_fresh(session.updated_ms, now_ms()) {
            return true;
        }
    }
    is_pid_alive(session.pid)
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

/// Scan `dir`, prune markers whose PID is no longer alive (or whose JSON
/// is unreadable) and the `.tmp` files of interrupted writes, and return
/// the surviving live sessions sorted by priority. Under `dry_run` the
/// same items are counted and nothing is touched.
pub fn sweep(dir: &Path, dry_run: bool) -> io::Result<(Vec<LiveSession>, Sweep)> {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((Vec::new(), Sweep::default())),
        Err(e) => return Err(e),
    };

    let mut live = Vec::new();
    let mut removed = Sweep::default();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if is_tmp_marker(&name) {
            if tmp_is_orphan(&path, &name) {
                removed.tmp_removed += 1;
                if !dry_run {
                    let _ = fs::remove_file(&path);
                }
            }
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let keep = match read_live_session(&path) {
            Ok(session) if is_session_alive(&session) => Some(session),
            _ => None,
        };
        match keep {
            Some(session) => live.push(session),
            None => {
                removed.markers_removed += 1;
                if !dry_run {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }

    sort_sessions(&mut live);
    Ok((live, removed))
}

/// Whether an interrupted marker write left `path` behind for good: its
/// writer is gone, or it is older than any live write could be.
fn tmp_is_orphan(path: &Path, name: &str) -> bool {
    let writer_gone = tmp_owner_pid(name).is_none_or(|pid| !is_pid_alive(pid));
    let aged = entry_age(path).is_some_and(|age| age > ORPHAN_TMP_MAX_AGE);
    writer_gone || aged
}

/// How long ago `path` was last modified.
fn entry_age(path: &Path) -> Option<Duration> {
    let mtime = fs::metadata(path).ok()?.modified().ok()?;
    SystemTime::now().duration_since(mtime).ok()
}

/// Scan `dir`, prune what [`sweep`] prunes, and return the surviving
/// live sessions sorted by priority.
pub fn prune_stale_entries(dir: &Path) -> io::Result<Vec<LiveSession>> {
    sweep(dir, false).map(|(live, _)| live)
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-presence-{tag}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn session(id: &str, pid: u32, updated_ms: u64) -> LiveSession {
        LiveSession {
            strand_id: id.to_string(),
            pid,
            cwd: "/repo".to_string(),
            branch: None,
            title: String::new(),
            model: String::new(),
            state: LiveState::Idle,
            blocked_reason: None,
            turns: 0,
            cost_usd: 0.0,
            serve_url: None,
            updated_ms,
        }
    }

    #[test]
    fn proc_stat_state_is_read_after_the_comm_field() {
        assert!(proc_stat_running("4242 (ka) S 1 4242 4242 0"));
        assert!(proc_stat_running("7 (Web Content) R 1"));
        // the comm may hold spaces and parentheses: the LAST `)` ends it
        assert!(proc_stat_running("9 (ka (beta)) S 1"));
        // a zombie still has a stat file, but is not running
        assert!(!proc_stat_running("4242 (ka) Z 1 4242"));
        assert!(!proc_stat_running("4242 (ka) X 1 4242"));
        assert!(!proc_stat_running(""));
        assert!(!proc_stat_running("no parens here"));
    }

    #[test]
    fn tmp_names_carry_their_writer_pid() {
        assert!(is_tmp_marker(".s1.4242.tmp"));
        assert!(!is_tmp_marker(".s1.4242.json"));
        assert!(!is_tmp_marker("s1.4242.tmp"));
        assert_eq!(tmp_owner_pid(".s1.4242.tmp"), Some(4242));
        assert_eq!(tmp_owner_pid(".a.b.77.tmp"), Some(77));
        assert_eq!(tmp_owner_pid(".junk.tmp"), None);
    }

    #[test]
    fn heartbeat_freshness_is_bounded() {
        let now = 1_000_000;
        assert!(heartbeat_is_fresh(now, now));
        assert!(heartbeat_is_fresh(now - STALE_HEARTBEAT_MS, now));
        assert!(!heartbeat_is_fresh(now - STALE_HEARTBEAT_MS - 1, now));
        // a clock that went backwards never reads as stale
        assert!(heartbeat_is_fresh(now + 5_000, now));
    }

    #[test]
    fn tasklist_rows_match_the_pid_only_as_a_field() {
        let listing = "\"ka.exe\",\"4242\",\"Console\",\"1\",\"12,000 K\"\n";
        assert!(tasklist_reports_pid(listing, 4242));
        assert!(!tasklist_reports_pid(listing, 424));
        // the localized "no tasks" info line is not a row
        assert!(!tasklist_reports_pid(
            "INFO: No tasks are running which match the specified criteria.",
            4242
        ));
        assert!(!tasklist_reports_pid("", 4242));
    }

    /// A crashed session's marker (dead pid), an unreadable marker, and
    /// the `.tmp` of an interrupted write by a dead process all go; a
    /// live session's marker and its in-flight `.tmp` stay. A dry run
    /// counts the same items and touches nothing.
    #[test]
    fn sweep_prunes_dead_markers_and_orphan_tmp_files() {
        let dir = temp_dir("sweep");
        let dead = 999_999_999u32;
        let me = std::process::id();
        write_live_session(&dir, &session("alive", me, now_ms())).unwrap();
        // a crashed session's heartbeat stopped too: Windows trusts a
        // fresh heartbeat over the pid (pids are reused there)
        write_live_session(
            &dir,
            &session("dead", dead, now_ms() - STALE_HEARTBEAT_MS - 1),
        )
        .unwrap();
        fs::write(dir.join("corrupt.json"), "{not json").unwrap();
        fs::write(dir.join(format!(".dead.{dead}.tmp")), b"{}").unwrap();
        fs::write(dir.join(format!(".alive.{me}.tmp")), b"{}").unwrap();
        fs::write(dir.join("notes.txt"), "unrelated").unwrap();

        let (live, removed) = sweep(&dir, true).unwrap();
        assert_eq!(
            removed,
            Sweep {
                markers_removed: 2,
                tmp_removed: 1
            }
        );
        assert_eq!(
            live.iter()
                .map(|s| s.strand_id.as_str())
                .collect::<Vec<_>>(),
            ["alive"]
        );
        // nothing touched
        assert!(marker_path(&dir, "dead").exists());
        assert!(dir.join(format!(".dead.{dead}.tmp")).exists());

        let (live, removed) = sweep(&dir, false).unwrap();
        assert_eq!(
            removed,
            Sweep {
                markers_removed: 2,
                tmp_removed: 1
            }
        );
        assert_eq!(live.len(), 1);
        assert!(marker_path(&dir, "alive").exists());
        assert!(!marker_path(&dir, "dead").exists());
        assert!(!dir.join("corrupt.json").exists());
        assert!(!dir.join(format!(".dead.{dead}.tmp")).exists());
        // the live writer's tmp and the unrelated file stay
        assert!(dir.join(format!(".alive.{me}.tmp")).exists());
        assert!(dir.join("notes.txt").exists());
        // a second pass finds nothing left to do
        assert_eq!(sweep(&dir, false).unwrap().1, Sweep::default());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A `.tmp` older than any live write is an orphan whoever wrote it.
    #[test]
    fn aged_tmp_files_are_orphans_whatever_their_writer() {
        let dir = temp_dir("aged-tmp");
        let me = std::process::id();
        let tmp = dir.join(format!(".alive.{me}.tmp"));
        fs::write(&tmp, b"{}").unwrap();
        assert!(!tmp_is_orphan(&tmp, &format!(".alive.{me}.tmp")));
        let old = SystemTime::now() - Duration::from_secs(48 * 3600);
        let file = fs::File::options().write(true).open(&tmp).unwrap();
        file.set_times(fs::FileTimes::new().set_modified(old))
            .unwrap();
        drop(file);
        assert!(tmp_is_orphan(&tmp, &format!(".alive.{me}.tmp")));
        assert_eq!(sweep(&dir, false).unwrap().1.tmp_removed, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Linux: a crashed ka whose parent has not collected it yet is a
    /// zombie — `/proc/<pid>` still exists, so the bare directory check
    /// kept it on `ka board` forever.
    #[cfg(target_os = "linux")]
    #[test]
    fn zombie_processes_are_not_alive() {
        use std::process::{Command, Stdio};
        let mut child = Command::new("sh")
            .args(["-c", "exit 0"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id();
        let stat = PathBuf::from(format!("/proc/{pid}/stat"));
        let deadline = SystemTime::now() + Duration::from_secs(10);
        // the child exits at once; unreaped, it lingers as a zombie
        while !fs::read_to_string(&stat).is_ok_and(|s| s.contains(") Z")) {
            assert!(
                SystemTime::now() < deadline,
                "the child must become a zombie"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!is_pid_alive(pid), "a zombie pid is not alive");
        let marker = session("zombie", pid, now_ms());
        assert!(!is_session_alive(&marker));
        assert_eq!(child.wait().unwrap().code(), Some(0));
        assert!(!is_pid_alive(pid));
    }

    #[test]
    fn this_process_is_alive_and_pid_zero_is_not() {
        assert!(is_pid_alive(std::process::id()));
        assert!(is_session_alive(&session("me", std::process::id(), 0)));
        assert!(!is_pid_alive(0));
        assert!(!is_session_alive(&session("none", 0, 0)));
    }
}
