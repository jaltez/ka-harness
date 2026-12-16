//! `ka board`: daemon-free multi-session supervision cockpit.
//!
//! Reads lightweight per-session JSON markers from `<KA_DATA_DIR>/live/`
//! (written atomically by active `ka` sessions) and renders either a
//! structured snapshot (`--json` / `--once`) or an interactive ratatui
//! dashboard with one-keystroke jump/resume or attach.
//!
//! Enter resumes finished sessions and attaches read-only to served ones;
//! a live session without a `serve_url` is refused — its process owns the
//! strand's only writer (see [`open_refusal`]).

use std::collections::HashSet;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use ka_protocol::Event;
use ka_strand::presence::{
    LivePresence, LiveSession, LiveState, is_session_alive, live_dir, marker_path, now_ms,
    prune_stale_entries, remove_live_session, sort_sessions,
};
use ka_term::board::{BoardAction, run_board_tui};

/// Run `ka board [--json] [--once] [--all-recent]`.
pub fn run(json: bool, once: bool, all_recent: bool) -> Result<ExitCode, String> {
    let dir = live_dir();
    if json {
        let sessions = collect_sessions(&dir, all_recent)?;
        println!("{}", format_json(&sessions)?);
        return Ok(ExitCode::SUCCESS);
    }

    if once || !std::io::stdout().is_terminal() {
        let sessions = collect_sessions(&dir, all_recent)?;
        print!("{}", format_table(&sessions));
        return Ok(ExitCode::SUCCESS);
    }

    match run_board_tui(&dir, all_recent, recent_sessions_for_cwd, &open_refusal) {
        Ok(BoardAction::Quit) => Ok(ExitCode::SUCCESS),
        Ok(BoardAction::Open(session)) => open_session(&session),
        Err(err) => Err(format!("board tui: {err}")),
    }
}

/// Collect live sessions from `dir` (pruning dead PIDs) and optionally
/// append recent completed strands for the current directory.
pub fn collect_sessions(dir: &Path, all_recent: bool) -> Result<Vec<LiveSession>, String> {
    let mut sessions =
        prune_stale_entries(dir).map_err(|e| format!("reading {}: {e}", dir.display()))?;
    if all_recent {
        let mut seen: HashSet<String> = sessions.iter().map(|s| s.strand_id.clone()).collect();
        for recent in recent_sessions_for_cwd() {
            if seen.insert(recent.strand_id.clone()) {
                sessions.push(recent);
            }
        }
        sort_sessions(&mut sessions);
    }
    Ok(sessions)
}

/// Recent completed strands for the current working directory, mapped into
/// `LiveSession` rows with `LiveState::Done`.
fn recent_sessions_for_cwd() -> Vec<LiveSession> {
    let Ok(cwd) = std::env::current_dir() else {
        return Vec::new();
    };
    let cwd_str = cwd.to_string_lossy().into_owned();
    let Ok(summaries) = ka_strand::list(&cwd) else {
        return Vec::new();
    };
    summaries
        .into_iter()
        .take(20)
        .map(|s| LiveSession {
            strand_id: s.id,
            pid: 0,
            cwd: cwd_str.clone(),
            branch: None,
            title: s.title,
            model: String::new(),
            state: LiveState::Done,
            blocked_reason: None,
            turns: u32::try_from(s.messages).unwrap_or(u32::MAX),
            cost_usd: s.cost,
            serve_url: None,
            updated_ms: 0,
        })
        .collect()
}

/// Format sessions as pretty-printed JSON (`ka board --json`).
pub fn format_json(sessions: &[LiveSession]) -> Result<String, String> {
    serde_json::to_string_pretty(sessions).map_err(|e| format!("json: {e}"))
}

/// Format sessions as a crisp tabular snapshot (`ka board --once`).
pub fn format_table(sessions: &[LiveSession]) -> String {
    if sessions.is_empty() {
        return "No live sessions.\n".to_string();
    }
    let mut out = String::new();
    out.push_str(&format!(
        "{:<10} {:<24} {:<30} {:<18} {:>5} {:>8}\n",
        "STATUS", "PROJECT", "TITLE", "MODEL", "TURNS", "COST"
    ));
    for s in sessions {
        let badge = match s.state {
            LiveState::Blocked => "● BLOCKED",
            LiveState::Working => "▸ WORKING",
            LiveState::Error => "✕ ERROR",
            LiveState::Idle => "○ IDLE",
            LiveState::Done => "✓ DONE",
        };
        let project = project_label(s);
        out.push_str(&format!(
            "{:<10} {:<24} {:<30} {:<18} {:>5} {:>7.2}\n",
            badge,
            truncate(&project, 24),
            truncate(&s.title, 30),
            truncate(&s.model, 18),
            s.turns,
            s.cost_usd
        ));
        if let Some(reason) = &s.blocked_reason {
            out.push_str(&format!(
                "           └─ blocked: {}\n",
                truncate(reason, 80)
            ));
        }
    }
    out
}

fn project_label(session: &LiveSession) -> String {
    let base = Path::new(&session.cwd)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&session.cwd);
    match &session.branch {
        Some(branch) if !branch.is_empty() => format!("{base}@{branch}"),
        _ => base.to_string(),
    }
}

fn truncate(s: &str, max: usize) -> String {
    let flat: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    if flat.chars().count() <= max {
        flat
    } else if max > 1 {
        let head: String = flat.chars().take(max - 1).collect();
        format!("{head}…")
    } else {
        "…".to_string()
    }
}

/// Why `Enter` may not open `session`. A live session with no `serve_url`
/// owns its strand's only writer — strands are single-writer with no
/// cross-process lock, so a second `ka --session` would interleave two
/// writers on one JSONL file. Read-only `ka attach` (needs `ka serve`) and
/// resuming a session whose process is gone are fine: `Ok(())`.
fn open_refusal(session: &LiveSession) -> Result<(), String> {
    if session.serve_url.is_some() || !is_session_alive(session) {
        return Ok(());
    }
    Err(format!(
        "session {} is live in another ka process (pid {}, {}) with no serve URL: a strand is \
         single-writer with no cross-process lock, so opening a second `ka --session {}` here \
         would interleave two writers on the same JSONL. Observe it read-only via `ka serve` + \
         `ka attach`, or resume it once that process exits.",
        session.strand_id,
        session.pid,
        session.state.label(),
        session.strand_id
    ))
}

/// Launch `ka --session <id>` (or `ka attach <id> --addr <url>` if `serve_url`
/// is present) in the selected session's `cwd`. Refuses a live session
/// without a `serve_url` ([`open_refusal`]) before anything is spawned.
fn open_session(session: &LiveSession) -> Result<ExitCode, String> {
    open_refusal(session)?;
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut cmd = Command::new(exe);
    if !session.cwd.is_empty() && Path::new(&session.cwd).is_dir() {
        cmd.current_dir(&session.cwd);
    }
    if let Some(url) = &session.serve_url {
        cmd.args(["attach", &session.strand_id, "--addr", url]);
    } else {
        cmd.args(["--session", &session.strand_id]);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("launching session {}: {e}", session.strand_id))?;
    Ok(ExitCode::from(
        u8::try_from(status.code().unwrap_or(1)).unwrap_or(1),
    ))
}

/// Best-effort current git branch for `cwd` (empty on non-git dirs).
pub fn current_git_branch(cwd: &Path) -> Option<String> {
    let out = Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(cwd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let branch = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if branch.is_empty() || branch == "HEAD" {
        None
    } else {
        Some(branch)
    }
}

/// Tracks a running session's live marker across engine `Event` transitions
/// and cleans it up on drop.
pub struct PresenceTracker {
    dir: PathBuf,
    guard: LivePresence,
}

impl PresenceTracker {
    pub fn start(
        strand_id: String,
        cwd: &Path,
        title: String,
        model: String,
        serve_url: Option<String>,
    ) -> Self {
        Self::start_in(live_dir(), strand_id, cwd, title, model, serve_url)
    }

    /// `start` against an explicit live directory (tests).
    fn start_in(
        dir: PathBuf,
        strand_id: String,
        cwd: &Path,
        title: String,
        model: String,
        serve_url: Option<String>,
    ) -> Self {
        let session = LiveSession {
            strand_id,
            pid: std::process::id(),
            cwd: cwd.to_string_lossy().into_owned(),
            branch: current_git_branch(cwd),
            title,
            model,
            state: LiveState::Idle,
            blocked_reason: None,
            turns: 0,
            cost_usd: 0.0,
            serve_url,
            updated_ms: now_ms(),
        };
        Self {
            dir: dir.clone(),
            guard: LivePresence::start(dir, session),
        }
    }

    /// Update the live marker from an engine `Event`.
    pub fn on_event(&mut self, event: &Event) {
        match event {
            Event::SessionInfo { id } => {
                // Runners bootstrap the marker as `pid-<pid>` before the
                // strand exists; the engine announces the real strand id
                // here. Migrate atomically: write the marker under the real
                // id first (keeping pid/state/turns/cost), then drop the
                // placeholder, so `ka board` never sees a dead id nor a
                // gap where the session vanished.
                let placeholder = self.guard.session().strand_id.clone();
                if id.is_empty() || *id == placeholder {
                    return;
                }
                // A different id is a different strand: `/session`, `/fork`
                // and `/transfer` all re-announce through `SessionInfo`. The
                // counters describe the strand being left, never the one
                // being entered, so they start over.
                self.guard.update(|s| {
                    s.strand_id = id.clone();
                    s.turns = 0;
                    s.cost_usd = 0.0;
                });
                // Two distinct ids can sanitize to the same marker file
                // name; removing the placeholder then would delete the
                // marker we just rewrote for the real id.
                if marker_path(&self.dir, id) != marker_path(&self.dir, &placeholder) {
                    remove_live_session(&self.dir, &placeholder);
                }
            }
            Event::Title { title } => {
                // Absent titles deserialize empty; keep the current label.
                if title.is_empty() {
                    return;
                }
                self.guard.update(|s| s.title = title.clone());
            }
            Event::ModelChanged { selector } => {
                self.guard.update(|s| s.model = selector.clone());
            }
            Event::TurnStarted { .. } => {
                self.guard.update(|s| {
                    s.state = LiveState::Working;
                    s.blocked_reason = None;
                });
            }
            Event::Ask { questions, .. } => {
                let reason = questions
                    .first()
                    .map(|q| q.text.clone())
                    .unwrap_or_else(|| "awaiting approval".to_string());
                self.guard.update(|s| {
                    s.state = LiveState::Blocked;
                    s.blocked_reason = Some(reason);
                });
            }
            Event::TurnFinished { usage, .. } => {
                self.guard.update(|s| {
                    s.turns = s.turns.saturating_add(1);
                    s.cost_usd += usage.cost;
                    s.state = LiveState::Idle;
                    s.blocked_reason = None;
                });
            }
            Event::Error {
                message,
                retryable: false,
                ..
            } => {
                self.guard.update(|s| {
                    s.state = LiveState::Error;
                    s.blocked_reason = Some(message.clone());
                });
            }
            Event::Idle => {
                self.guard.update(|s| {
                    if s.state != LiveState::Error {
                        s.state = LiveState::Idle;
                        s.blocked_reason = None;
                    }
                });
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ka_strand::presence::{
        marker_path, read_live_session, remove_live_session, write_live_session,
    };

    fn temp_live_dir(tag: &str) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "ka-board-test-{tag}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn sample_session(id: &str, pid: u32, state: LiveState, updated_ms: u64) -> LiveSession {
        LiveSession {
            strand_id: id.to_string(),
            pid,
            cwd: "/repo/worktree-a".to_string(),
            branch: Some("feat/auth".to_string()),
            title: format!("Task {id}"),
            model: "zai/glm-5.4".to_string(),
            state,
            blocked_reason: if state == LiveState::Blocked {
                Some("PROTECTED — .git/hooks/pre-commit".to_string())
            } else {
                None
            },
            turns: 4,
            cost_usd: 0.18,
            serve_url: None,
            updated_ms,
        }
    }

    #[test]
    fn write_read_update_and_cleanup_marker_atomically() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_live_dir("crud")?;
        let mut session = sample_session("s-alpha", std::process::id(), LiveState::Working, 100);
        write_live_session(&dir, &session)?;

        let path = marker_path(&dir, "s-alpha");
        assert!(path.exists());
        let loaded = read_live_session(&path)?;
        assert_eq!(loaded, session);

        session.state = LiveState::Blocked;
        session.blocked_reason = Some("confirm rm".to_string());
        session.turns = 5;
        write_live_session(&dir, &session)?;

        let updated = read_live_session(&path)?;
        assert_eq!(updated.state, LiveState::Blocked);
        assert_eq!(updated.blocked_reason.as_deref(), Some("confirm rm"));
        assert_eq!(updated.turns, 5);

        remove_live_session(&dir, "s-alpha");
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn sorting_puts_blocked_above_working_above_idle_and_done() {
        let mut sessions = vec![
            sample_session("s-done", 1, LiveState::Done, 500),
            sample_session("s-idle", 2, LiveState::Idle, 400),
            sample_session("s-working", 3, LiveState::Working, 300),
            sample_session("s-blocked", 4, LiveState::Blocked, 200),
        ];
        sort_sessions(&mut sessions);
        let order: Vec<&str> = sessions.iter().map(|s| s.strand_id.as_str()).collect();
        assert_eq!(order, vec!["s-blocked", "s-working", "s-idle", "s-done"]);
    }

    #[test]
    fn stale_pid_pruning_removes_dead_and_keeps_live_pid() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = temp_live_dir("prune")?;
        let alive = sample_session("s-alive", std::process::id(), LiveState::Working, 200);
        let dead = sample_session("s-dead", 999_999_999, LiveState::Blocked, 300);
        write_live_session(&dir, &alive)?;
        write_live_session(&dir, &dead)?;

        let surviving = prune_stale_entries(&dir)?;
        assert_eq!(surviving.len(), 1);
        assert_eq!(surviving[0].strand_id, "s-alive");
        assert!(marker_path(&dir, "s-alive").exists());
        assert!(!marker_path(&dir, "s-dead").exists());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn json_and_once_table_rendering_are_structured_and_crisp()
    -> Result<(), Box<dyn std::error::Error>> {
        let sessions = vec![
            sample_session("s-1", std::process::id(), LiveState::Blocked, 200),
            sample_session("s-2", std::process::id(), LiveState::Working, 150),
        ];

        let json_out = format_json(&sessions)?;
        let parsed: Vec<LiveSession> = serde_json::from_str(&json_out)?;
        assert_eq!(parsed, sessions);

        let table_out = format_table(&sessions);
        assert!(table_out.contains("STATUS"));
        assert!(table_out.contains("● BLOCKED"));
        assert!(table_out.contains("▸ WORKING"));
        assert!(table_out.contains("worktree-a@feat/auth"));
        assert!(table_out.contains("PROTECTED — .git/hooks/pre-commit"));
        Ok(())
    }

    #[test]
    fn session_info_migrates_marker_to_real_strand_and_updates_fields()
    -> Result<(), Box<dyn std::error::Error>> {
        use ka_protocol::ContextMeter;

        let dir = temp_live_dir("migrate")?;
        let placeholder = format!("pid-{}", std::process::id());
        let mut tracker = PresenceTracker::start_in(
            dir.clone(),
            placeholder.clone(),
            Path::new("/repo/worktree-a"),
            "interactive".to_string(),
            "zai/glm-5.4".to_string(),
            None,
        );

        // synthetic runner stream: turn in flight when identity lands —
        // migration must keep the state it already recorded
        tracker.on_event(&Event::TurnStarted {
            context: ContextMeter {
                used: 1,
                window: 100,
            },
        });
        tracker.on_event(&Event::SessionInfo {
            id: "s-live-1".to_string(),
        });
        tracker.on_event(&Event::Title {
            title: "fix board wiring".to_string(),
        });
        tracker.on_event(&Event::ModelChanged {
            selector: "zai/glm-5.4-turbo".to_string(),
        });

        // what `ka board` reads: exactly one live row, under the real id,
        // with the announced title/model and the working state preserved
        let rows = prune_stale_entries(&dir)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].strand_id, "s-live-1");
        assert_eq!(rows[0].title, "fix board wiring");
        assert_eq!(rows[0].model, "zai/glm-5.4-turbo");
        assert_eq!(rows[0].state, LiveState::Working);
        // no residue from the bootstrap placeholder
        assert!(!marker_path(&dir, &placeholder).exists());

        // cleanup on drop targets the migrated marker only
        drop(tracker);
        assert!(!marker_path(&dir, "s-live-1").exists());
        assert!(!marker_path(&dir, &placeholder).exists());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// `/session`, `/fork` and `/transfer` switch strands under one
    /// process: the marker follows the engine to the new strand id and
    /// the turn/cost counters start over instead of carrying the strand
    /// being left.
    #[test]
    fn session_info_switch_resets_turns_and_cost_to_the_new_strand()
    -> Result<(), Box<dyn std::error::Error>> {
        use ka_protocol::{ContextMeter, Stop, Usage};

        let dir = temp_live_dir("switch")?;
        let mut tracker = PresenceTracker::start_in(
            dir.clone(),
            "strand-a".to_string(),
            Path::new("/repo"),
            "interactive".to_string(),
            "zai/glm-5.4".to_string(),
            None,
        );
        let cost = Usage {
            input: 10,
            output: 5,
            cache_read: 0,
            cache_write: 0,
            cost: 0.25,
        };
        for _ in 0..3 {
            tracker.on_event(&Event::TurnStarted {
                context: ContextMeter {
                    used: 1,
                    window: 100,
                },
            });
            tracker.on_event(&Event::TurnFinished {
                stop: Stop::Done,
                usage: cost,
            });
        }
        let before = read_live_session(&marker_path(&dir, "strand-a"))?;
        assert_eq!((before.turns, before.cost_usd), (3, 0.75));

        tracker.on_event(&Event::SessionInfo {
            id: "strand-b".to_string(),
        });
        let switched = read_live_session(&marker_path(&dir, "strand-b"))?;
        assert_eq!(
            (switched.turns, switched.cost_usd),
            (0, 0.0),
            "the new strand does not inherit the previous strand's counters"
        );
        assert!(!marker_path(&dir, "strand-a").exists());

        // counting resumes on the new strand; an echo of its id is a no-op
        tracker.on_event(&Event::SessionInfo {
            id: "strand-b".to_string(),
        });
        tracker.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage {
                cost: 0.1,
                ..Usage::default()
            },
        });
        let after = read_live_session(&marker_path(&dir, "strand-b"))?;
        assert_eq!((after.turns, after.cost_usd), (1, 0.1));

        drop(tracker);
        assert!(!marker_path(&dir, "strand-b").exists());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// Enter on a live session without a `serve_url` must not spawn a
    /// second writer on the same strand; served (read-only attach) and
    /// finished sessions open as before.
    #[test]
    fn opening_a_live_local_session_without_serve_url_is_refused() {
        let live = sample_session("s-live", std::process::id(), LiveState::Idle, 100);
        let err = match open_session(&live) {
            Err(err) => err,
            Ok(_) => panic!("a live local session must not be opened"),
        };
        assert!(err.contains("s-live"), "{err}");
        assert!(err.contains("single-writer"), "{err}");
        assert!(err.contains("ka attach"), "{err}");
        assert!(
            err.contains(&format!("pid {}", std::process::id())),
            "{err}"
        );

        // read-only attach over a serve URL never races the writer
        let served = LiveSession {
            serve_url: Some("http://127.0.0.1:8417".to_string()),
            ..live.clone()
        };
        assert!(open_refusal(&served).is_ok());
        // a marker whose process is gone is stale: resuming races nobody
        let dead = sample_session("s-dead", 999_999_999, LiveState::Working, 0);
        assert!(open_refusal(&dead).is_ok());
        // recent (finished) rows carry no pid at all
        let done = sample_session("s-done", 0, LiveState::Done, 0);
        assert!(open_refusal(&done).is_ok());
    }

    #[test]
    fn session_info_keeps_marker_when_ids_collide_after_sanitizing()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_live_dir("migrate-collision")?;
        // "pid-42?" sanitizes to the same marker file stem as "pid-42":
        // migration must not delete the marker it just rewrote.
        let placeholder = "pid-42".to_string();
        let real_id = "pid-42?".to_string();
        assert_eq!(
            marker_path(&dir, &real_id),
            marker_path(&dir, &placeholder),
            "ids must collide after sanitizing for this test to be meaningful"
        );
        let mut tracker = PresenceTracker::start_in(
            dir.clone(),
            placeholder,
            Path::new("/repo"),
            "interactive".to_string(),
            "zai/glm-5.4".to_string(),
            None,
        );

        tracker.on_event(&Event::SessionInfo {
            id: real_id.clone(),
        });

        let rows = prune_stale_entries(&dir)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].strand_id, real_id);
        assert!(
            marker_path(&dir, &real_id).exists(),
            "migrated marker must survive a sanitized-id collision"
        );

        // cleanup on drop targets the single colliding marker only
        drop(tracker);
        assert!(!marker_path(&dir, &real_id).exists());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn session_info_ignores_empty_and_current_ids() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_live_dir("migrate-noop")?;
        let placeholder = format!("pid-{}", std::process::id());
        let mut tracker = PresenceTracker::start_in(
            dir.clone(),
            placeholder.clone(),
            Path::new("/repo"),
            "interactive".to_string(),
            "zai/glm-5.4".to_string(),
            None,
        );

        // empty ids (older engines) and echoes of the current id are no-ops
        tracker.on_event(&Event::SessionInfo { id: String::new() });
        tracker.on_event(&Event::SessionInfo {
            id: placeholder.clone(),
        });
        let rows = prune_stale_entries(&dir)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].strand_id, placeholder);

        // absent titles deserialize empty and must not blank the label
        tracker.on_event(&Event::Title {
            title: String::new(),
        });
        tracker.on_event(&Event::Title {
            title: "real title".to_string(),
        });
        let loaded = read_live_session(&marker_path(&dir, &placeholder))?;
        assert_eq!(loaded.title, "real title");

        drop(tracker);
        assert!(!marker_path(&dir, &placeholder).exists());
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
