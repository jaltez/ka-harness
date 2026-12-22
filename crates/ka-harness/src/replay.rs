//! `ka replay <strand>` — Strand time-travel replay & empirical diffing.
//!
//! Restores the working tree at turn `--from <N>` (preferring the strand's
//! private git snapshot at that turn, else an isolated detached git worktree
//! at HEAD — never mutating the user's live working directory), replays the
//! user prompt(s) under a different `--model`, `--posture`, or offline
//! `--play-cassette`, optionally runs `--verify <cmd>`, and prints a crisp
//! side-by-side comparison table against the original strand's metrics.

use std::path::{Path, PathBuf};
use std::process::{Command as ProcCommand, ExitCode};
use std::time::Instant;

use ka_dialect::Catalog;
use ka_engine::{CassetteMode, Config, StrandChoice, spawn_full, spawn_with_cassette};
use ka_protocol::{Command, DeltaKind, Event, Mode, Usage};
use ka_strand::{Record, Role, StrandFile};
use serde::Serialize;

/// Options for `ka replay`.
#[derive(Debug, Clone)]
pub struct ReplayOpts {
    /// Strand file path, id prefix, or session name.
    pub strand: String,
    /// 1-based user turn index to start replaying from (default 1).
    pub from_turn: usize,
    /// Model selector override for the replay (`vendor/model[@effort]`).
    pub model: Option<String>,
    /// Optional posture override (`standard` | `minimal` | `local`).
    pub posture: Option<String>,
    /// Optional shell verification command run in the isolated tree after replay.
    pub verify: Option<String>,
    /// Optional cassette file for deterministic $0 offline playback.
    pub play_cassette: Option<PathBuf>,
    /// Emit structured JSON instead of a human scorecard.
    pub json: bool,
    /// Layered base configuration (user < project < extra files < env).
    pub base_cfg: Config,
    /// Resolved model catalog (embedded + overlays + local discovery).
    pub catalog: Catalog,
}

/// Aggregated metrics from the original strand (for comparison).
#[derive(Debug, Clone, Default, Serialize)]
pub struct StrandMetrics {
    pub turns: usize,
    pub tool_calls: usize,
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cost_usd: f64,
}

/// Empirical comparison report emitted by `ka replay`.
#[derive(Debug, Clone, Serialize)]
pub struct ReplayReport {
    pub strand_path: String,
    pub from_turn: usize,
    pub snapshot_source: String,
    pub replay_model: String,
    pub original: StrandMetrics,
    pub replay: StrandMetrics,
    pub elapsed_secs: f64,
    pub verify_passed: Option<bool>,
    pub diff_stat: String,
    pub final_reply: String,
}

/// Summarize prompts and historical metrics from an opened strand.
pub fn extract_strand_summary(strand: &StrandFile) -> (Vec<String>, StrandMetrics) {
    let mut prompts = Vec::new();
    let mut m = StrandMetrics::default();
    for rec in strand.records() {
        match rec {
            Record::Message {
                role: Role::User,
                content,
                ..
            } => {
                prompts.push(content.clone());
                m.turns += 1;
            }
            Record::Message {
                role: Role::Assistant,
                calls,
                ..
            } => {
                m.tool_calls += calls.len();
            }
            Record::Usage {
                cost,
                input,
                output,
                cache_read,
                ..
            } => {
                m.cost_usd += *cost;
                m.input += *input;
                m.output += *output;
                m.cache_read += *cache_read;
            }
            _ => {}
        }
    }
    (prompts, m)
}

/// Resolve a strand argument: literal file path first, else id-prefix or name
/// under the current workspace's strands list.
fn resolve_strand_path(cwd: &Path, query: &str) -> Result<PathBuf, String> {
    let direct = PathBuf::from(query);
    if direct.is_file() {
        return Ok(direct);
    }
    let list = ka_strand::list(cwd).map_err(|e| format!("listing strands: {e}"))?;
    let needle = query.to_ascii_lowercase();
    if let Some(hit) = list.iter().find(|s| {
        s.id.to_ascii_lowercase().starts_with(&needle)
            || s.name
                .as_deref()
                .is_some_and(|n| n.to_ascii_lowercase() == needle)
            || s.title.to_ascii_lowercase().contains(&needle)
    }) {
        return Ok(hit.path.clone());
    }
    Err(format!(
        "replay: strand {query:?} not found (pass a strand JSONL path, id prefix, or name)"
    ))
}

/// Prepare an isolated workspace for the replay (never mutating `cwd`).
/// Prefers the strand's private git snapshot for `from_turn - 1` when present,
/// falling back to a detached git worktree at HEAD (or temp dir copy for
/// non-git dirs).
fn prepare_workspace(
    cwd: &Path,
    strand_id: &str,
    from_turn: usize,
) -> Result<(PathBuf, String, bool), String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dest = std::env::temp_dir().join(format!("ka-replay-{}-{stamp}", std::process::id()));

    // 1. Try private git snapshot for this strand at turn index (from_turn - 1)
    let snaps = ka_engine::hands::git_snapshots::GitSnapshots::open(cwd);
    if snaps.is_enabled() {
        snaps.set_strand(strand_id);
        snaps.reopen();
        let list = snaps.snapshots_for_strand();
        let want_idx = from_turn.saturating_sub(1);
        if let Some((_, sha)) = list.get(want_idx).or_else(|| list.first()) {
            if snaps.export_snapshot_tree(sha, &dest).is_ok() {
                let _ = init_temp_git(&dest);
                let short = &sha[..sha.len().min(8)];
                return Ok((dest, format!("git-snapshot:{short}"), false));
            }
        }
    }

    // 2. Detached git worktree if inside a git repo
    let in_git = ProcCommand::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .current_dir(cwd)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
    if let Some(root) = in_git {
        let out = ProcCommand::new("git")
            .args([
                "worktree",
                "add",
                "--detach",
                &dest.to_string_lossy(),
                "HEAD",
            ])
            .current_dir(&root)
            .output()
            .map_err(|e| format!("replay: git worktree add failed: {e}"))?;
        if out.status.success() {
            return Ok((dest, "git-head-worktree".to_string(), true));
        }
    }

    // 3. Fallback: empty temp workspace
    std::fs::create_dir_all(&dest).map_err(|e| format!("replay: mkdir {}: {e}", dest.display()))?;
    Ok((dest, "empty-temp".to_string(), false))
}

fn init_temp_git(dir: &Path) -> Result<(), String> {
    let run = |args: &[&str]| {
        ProcCommand::new("git")
            .args(args)
            .env("GIT_AUTHOR_NAME", "ka")
            .env("GIT_AUTHOR_EMAIL", "ka@localhost")
            .env("GIT_COMMITTER_NAME", "ka")
            .env("GIT_COMMITTER_EMAIL", "ka@localhost")
            .current_dir(dir)
            .output()
    };
    let _ = run(&["init", "-q"]);
    let _ = run(&["add", "-A"]);
    let _ = run(&["commit", "-q", "-m", "replay-baseline"]);
    Ok(())
}

fn cleanup_workspace(cwd: &Path, dest: &Path, is_worktree: bool) {
    if is_worktree {
        let _ = ProcCommand::new("git")
            .args(["worktree", "remove", "--force", &dest.to_string_lossy()])
            .current_dir(cwd)
            .output();
    }
    let _ = std::fs::remove_dir_all(dest);
}

fn git_diff_stat(dir: &Path) -> String {
    ProcCommand::new("git")
        .args(["diff", "--stat"])
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// Execute `ka replay`.
pub async fn run(opts: ReplayOpts) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let strand_path = resolve_strand_path(&cwd, &opts.strand)?;
    let strand = StrandFile::open(&strand_path)
        .map_err(|e| format!("replay {}: {e}", strand_path.display()))?;
    let strand_id = strand
        .records()
        .iter()
        .find_map(|r| match r {
            Record::Header { id, .. } => Some(id.0.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "strand".to_string());
    let (all_prompts, original) = extract_strand_summary(&strand);
    if all_prompts.is_empty() {
        return Err(format!(
            "replay: strand {} contains no user prompts",
            strand_path.display()
        ));
    }
    let from = opts.from_turn.max(1);
    if from > all_prompts.len() {
        return Err(format!(
            "replay: --from {from} exceeds strand turn count ({})",
            all_prompts.len()
        ));
    }
    let prompts_to_run = &all_prompts[(from - 1)..];

    let (work_dir, snapshot_source, is_worktree) = prepare_workspace(&cwd, &strand_id, from)?;

    // Build replay config from layered base config, isolated in work_dir
    let mut cfg = opts.base_cfg;
    cfg.cwd = Some(work_dir.display().to_string());
    cfg.mode = Some(Mode::Allow);
    cfg.history.persistence = Some(ka_engine::config::HistoryPersistence::None);
    if let Some(m) = &opts.model {
        cfg.model = Some(m.clone());
    }
    if let Some(p) = &opts.posture {
        cfg.posture = Some(match p.as_str() {
            "minimal" => ka_engine::config::Posture::Minimal,
            "standard" => ka_engine::config::Posture::Standard,
            "local" => ka_engine::config::Posture::Local,
            other => {
                cleanup_workspace(&cwd, &work_dir, is_worktree);
                return Err(format!(
                    "replay: unknown --posture {other:?} (expected standard|minimal|local)"
                ));
            }
        });
    }
    let replay_model = cfg.model.clone().unwrap_or_else(|| "(canned)".to_string());
    let catalog = opts.catalog;

    let started = Instant::now();
    let mut handle = match &opts.play_cassette {
        Some(path) => match spawn_with_cassette(
            cfg,
            catalog,
            StrandChoice::New,
            CassetteMode::Play(path.clone()),
        ) {
            Ok(h) => h,
            Err(e) => {
                cleanup_workspace(&cwd, &work_dir, is_worktree);
                return Err(e);
            }
        },
        None => spawn_full(cfg, catalog, StrandChoice::New),
    };

    let mut replay_metrics = StrandMetrics::default();
    let mut final_reply = String::new();
    for prompt in prompts_to_run {
        replay_metrics.turns += 1;
        final_reply.clear();
        let _ = handle
            .commands
            .send(Command::Prompt {
                text: prompt.clone(),
                model: opts.model.clone(),
                allowed_tools: None,
                skills: Vec::new(),
                images: Vec::new(),
                schema: None,
            })
            .await;
        while let Some(ev) = handle.events.recv().await {
            match ev {
                Event::Delta {
                    kind: DeltaKind::Text(t),
                } => final_reply.push_str(&t),
                Event::CallStarted { .. } => replay_metrics.tool_calls += 1,
                Event::TurnFinished {
                    usage:
                        Usage {
                            input,
                            output,
                            cache_read,
                            cost,
                            ..
                        },
                    ..
                } => {
                    replay_metrics.input += input;
                    replay_metrics.output += output;
                    replay_metrics.cache_read += cache_read;
                    replay_metrics.cost_usd += cost;
                }
                Event::Ask { id, questions, .. } => {
                    // Headless replay never blocks on asks: deny — the last
                    // option by convention, never a positional guess
                    let _ = handle
                        .commands
                        .send(Command::Answer {
                            question: id,
                            choice: crate::deny_choice(&questions),
                            edited_args: None,
                        })
                        .await;
                }
                Event::Idle => break,
                _ => {}
            }
        }
    }
    drop(handle.commands);

    let elapsed_secs = started.elapsed().as_secs_f64();
    let verify_passed = opts.verify.as_ref().map(|cmd| {
        ProcCommand::new("sh")
            .args(["-c", cmd])
            .current_dir(&work_dir)
            .status()
            .is_ok_and(|s| s.success())
    });
    let diff_stat = git_diff_stat(&work_dir);
    cleanup_workspace(&cwd, &work_dir, is_worktree);

    let report = ReplayReport {
        strand_path: strand_path.display().to_string(),
        from_turn: from,
        snapshot_source,
        replay_model,
        original,
        replay: replay_metrics,
        elapsed_secs,
        verify_passed,
        diff_stat,
        final_reply,
    };

    if opts.json {
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{body}");
    } else {
        print_scorecard(&report);
    }

    match report.verify_passed {
        Some(false) => Ok(ExitCode::from(1)),
        _ => Ok(ExitCode::SUCCESS),
    }
}

fn cache_pct(input: u64, cache_read: u64) -> String {
    let total = input.saturating_add(cache_read);
    match cache_read.saturating_mul(100).checked_div(total) {
        Some(pct) => format!("{pct}%"),
        None => "—".to_string(),
    }
}

fn print_scorecard(r: &ReplayReport) {
    println!("ka replay · {} (from turn #{})", r.strand_path, r.from_turn);
    println!("  workspace : {}", r.snapshot_source);
    println!("  model     : {}", r.replay_model);
    println!(
        "  {:<12} {:>6} {:>7} {:>9} {:>9} {:>7} {:>8}",
        "run", "turns", "tools", "input", "output", "cache", "cost"
    );
    println!(
        "  {:<12} {:>6} {:>7} {:>9} {:>9} {:>7} ${:>7.4}",
        "original",
        r.original.turns,
        r.original.tool_calls,
        r.original.input,
        r.original.output,
        cache_pct(r.original.input, r.original.cache_read),
        r.original.cost_usd
    );
    println!(
        "  {:<12} {:>6} {:>7} {:>9} {:>9} {:>7} ${:>7.4}",
        "replay",
        r.replay.turns,
        r.replay.tool_calls,
        r.replay.input,
        r.replay.output,
        cache_pct(r.replay.input, r.replay.cache_read),
        r.replay.cost_usd
    );
    println!("  elapsed   : {:.2}s", r.elapsed_secs);
    if let Some(ok) = r.verify_passed {
        println!("  verify    : {}", if ok { "PASS" } else { "FAIL" });
    }
    if !r.diff_stat.is_empty() {
        println!("  diff stat :\n{}", r.diff_stat);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn extract_strand_summary_collects_prompts_and_usage() {
        let dir = std::env::temp_dir().join(format!("ka-replay-sum-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = StrandFile::create(&dir, None).unwrap();
        s.append(Record::Message {
            id: ka_strand::new_record_id(),
            role: Role::User,
            content: "first prompt".into(),
            thinking: None,
            calls: Vec::new(),
            results: Vec::new(),
            images: Vec::new(),
        })
        .unwrap();
        s.append(Record::Usage {
            id: ka_strand::new_record_id(),
            cost: 0.05,
            input: 1000,
            output: 200,
            cache_read: 500,
            cache_write: 0,
        })
        .unwrap();
        let (prompts, metrics) = extract_strand_summary(&s);
        assert_eq!(prompts, vec!["first prompt".to_string()]);
        assert_eq!(metrics.turns, 1);
        assert_eq!(metrics.input, 1000);
        assert_eq!(metrics.cache_read, 500);
        assert!((metrics.cost_usd - 0.05).abs() < 1e-6);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
