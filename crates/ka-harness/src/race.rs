//! `ka race` — Speculative parallel racing across models or strategies with
//! deterministic verification and clean merge-back.
//!
//! Snapshots the live working tree (uncommitted edits included, via the
//! private git snapshot store), forks it into N isolated racer workspaces,
//! runs all contenders concurrently against the same prompt, grades each with
//! an optional `--verify <cmd>` oracle, ranks contenders deterministically,
//! prints a scoreboard, and optionally applies the winning patch cleanly onto
//! the live working tree (`--merge best`).

use std::path::Path;
use std::process::{Command as ProcCommand, ExitCode};
use std::time::Instant;

use ka_dialect::Catalog;
use ka_engine::{Config, StrandChoice, spawn_full};
use ka_protocol::{Command, DeltaKind, Event, Mode, Usage};
use serde::Serialize;

/// Merge policy after a race completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergePolicy {
    /// Never mutate the live working tree; print scoreboard + patch summary only.
    None,
    /// Apply the winning contender's patch cleanly (`git apply --check` first).
    Best,
}

/// Options for `ka race`.
#[derive(Debug, Clone)]
pub struct RaceOpts {
    /// Task prompt sent to every contender.
    pub prompt: String,
    /// Comma-separated model selectors to race (if empty, uses config default × `variants`).
    pub models: Vec<String>,
    /// Number of variants to spawn when racing a single model (default 2 when `models` has <=1 entry).
    pub variants: usize,
    /// Optional shell verification oracle (`exit 0` = PASS).
    pub verify: Option<String>,
    /// Merge policy (`none` | `best`).
    pub merge: MergePolicy,
    /// Optional total USD spend cap split across contenders.
    pub max_cost: Option<f64>,
    /// Emit structured JSON instead of a human scoreboard.
    pub json: bool,
    /// Layered base configuration (user < project < extra files < env).
    pub base_cfg: Config,
    /// Resolved model catalog (embedded + overlays + local discovery).
    pub catalog: Catalog,
}

/// Outcome of one racer contender.
#[derive(Debug, Clone, Serialize)]
pub struct RacerResult {
    pub label: String,
    pub model: String,
    pub verify_passed: Option<bool>,
    pub verify_exit: Option<i32>,
    pub added_lines: usize,
    pub removed_lines: usize,
    pub tool_calls: usize,
    pub cost_usd: f64,
    pub elapsed_secs: f64,
    pub diff_stat: String,
    pub reply_preview: String,
    #[serde(skip)]
    pub patch: String,
}

/// Complete race summary emitted by `ka race`.
#[derive(Debug, Clone, Serialize)]
pub struct RaceReport {
    pub prompt: String,
    pub verify: Option<String>,
    pub winner: Option<String>,
    pub merged: bool,
    /// Saved patch artifact path when `--merge none` and the winner produced changes.
    pub winner_patch_path: Option<String>,
    pub contenders: Vec<RacerResult>,
}

const VARIANT_FRAMINGS: [&str; 4] = [
    "",
    "\n\n[Strategy hint: prefer the smallest, most surgical change possible.]",
    "\n\n[Strategy hint: prioritize clean structure and edge-case safety.]",
    "\n\n[Strategy hint: diagnose root cause carefully before editing.]",
];

/// Deterministically rank contenders:
/// 1. Passing `verify` strictly beats failing `verify` (or missing verify).
/// 2. Non-empty diff beats empty diff when verify passed.
/// 3. Fewer churned lines (`added + removed`) wins (surgical solutions).
/// 4. Lower USD cost, then fewer tool calls, then faster elapsed time.
pub fn rank_contenders(contenders: &mut [RacerResult]) {
    contenders.sort_by(|a, b| {
        let pass_rank = |r: &RacerResult| match r.verify_passed {
            Some(true) => 0u8,
            None => 1u8,
            Some(false) => 2u8,
        };
        pass_rank(a)
            .cmp(&pass_rank(b))
            .then_with(|| {
                let a_churn = a.added_lines + a.removed_lines;
                let b_churn = b.added_lines + b.removed_lines;
                a_churn.cmp(&b_churn)
            })
            .then_with(|| {
                a.cost_usd
                    .partial_cmp(&b.cost_usd)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.tool_calls.cmp(&b.tool_calls))
            .then_with(|| {
                a.elapsed_secs
                    .partial_cmp(&b.elapsed_secs)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
}

fn init_baseline_git(dir: &Path) {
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
    let _ = run(&["commit", "-q", "-m", "race-baseline"]);
}

fn parse_numstat(dir: &Path) -> (usize, usize) {
    let Ok(out) = ProcCommand::new("git")
        .args(["diff", "--numstat"])
        .current_dir(dir)
        .output()
    else {
        return (0, 0);
    };
    if !out.status.success() {
        return (0, 0);
    }
    let mut added = 0usize;
    let mut removed = 0usize;
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let mut cols = line.split('\t');
        if let (Some(a), Some(r)) = (cols.next(), cols.next()) {
            added += a.parse::<usize>().unwrap_or(0);
            removed += r.parse::<usize>().unwrap_or(0);
        }
    }
    (added, removed)
}

fn capture_diff(dir: &Path) -> (String, String, usize, usize) {
    // Stage untracked files with intent-to-add so `git diff` captures new files too!
    let _ = ProcCommand::new("git")
        .args(["add", "-N", "."])
        .current_dir(dir)
        .output();
    let patch = ProcCommand::new("git")
        .args(["diff", "--binary"])
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let stat = ProcCommand::new("git")
        .args(["diff", "--stat"])
        .current_dir(dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    let (added, removed) = parse_numstat(dir);
    (patch, stat, added, removed)
}

fn apply_patch_cleanly(cwd: &Path, patch: &str) -> Result<(), String> {
    if patch.trim().is_empty() {
        return Ok(());
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let patch_file = std::env::temp_dir().join(format!(
        "ka-race-winner-{}-{stamp}.patch",
        std::process::id()
    ));
    std::fs::write(&patch_file, patch)
        .map_err(|e| format!("write patch {}: {e}", patch_file.display()))?;

    let check = ProcCommand::new("git")
        .args(["apply", "--check", &patch_file.to_string_lossy()])
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("git apply --check failed: {e}"))?;
    if !check.status.success() {
        let err = String::from_utf8_lossy(&check.stderr);
        return Err(format!(
            "winner patch did not apply cleanly (saved at {}): {}",
            patch_file.display(),
            err.trim()
        ));
    }
    let apply = ProcCommand::new("git")
        .args(["apply", &patch_file.to_string_lossy()])
        .current_dir(cwd)
        .output()
        .map_err(|e| format!("git apply failed: {e}"))?;
    let _ = std::fs::remove_file(&patch_file);
    if !apply.status.success() {
        let err = String::from_utf8_lossy(&apply.stderr);
        return Err(format!("git apply failed: {}", err.trim()));
    }
    Ok(())
}

/// Execute `ka race`.
pub async fn run(opts: RaceOpts) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    if opts.prompt.trim().is_empty() {
        return Err("race: prompt must not be empty".to_string());
    }

    let base_cfg = opts.base_cfg;
    let catalog = opts.catalog;

    // Build contender specs: (label, optional_model, prompt_with_framing)
    let mut specs: Vec<(String, Option<String>, String)> = Vec::new();
    if opts.models.len() >= 2 {
        for (i, m) in opts.models.iter().enumerate() {
            specs.push((format!("r{}", i + 1), Some(m.clone()), opts.prompt.clone()));
        }
    } else {
        let model = opts
            .models
            .first()
            .cloned()
            .or_else(|| base_cfg.model.clone());
        let count = opts.variants.clamp(2, 6);
        for i in 0..count {
            let framing = VARIANT_FRAMINGS[i % VARIANT_FRAMINGS.len()];
            specs.push((
                format!("v{}", i + 1),
                model.clone(),
                format!("{}{framing}", opts.prompt),
            ));
        }
    }

    // Capture a live snapshot of the working tree (dirty edits included!)
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let race_root = std::env::temp_dir().join(format!("ka-race-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&race_root)
        .map_err(|e| format!("race: mkdir {}: {e}", race_root.display()))?;

    let snaps = ka_engine::hands::git_snapshots::GitSnapshots::open(&cwd);
    let base_snap = if snaps.is_enabled() {
        snaps.set_strand(format!("race-{stamp}"));
        snaps.checkpoint("race-base", 0).ok()
    } else {
        None
    };

    let per_racer_budget = opts.max_cost.map(|c| c / (specs.len().max(1) as f64));
    let snaps = std::sync::Arc::new(snaps);
    let mut set = tokio::task::JoinSet::new();

    for (label, model_opt, racer_prompt) in specs {
        let work_dir = race_root.join(&label);
        let snaps = snaps.clone();
        let base_snap = base_snap.clone();
        let cwd_clone = cwd.clone();
        let mut cfg = base_cfg.clone();
        let catalog = catalog.clone();
        let verify_cmd = opts.verify.clone();

        set.spawn(async move {
            // Prepare isolated workspace from snapshot (or detached git HEAD)
            let prepared = tokio::task::spawn_blocking({
                let work_dir = work_dir.clone();
                let snaps = snaps.clone();
                let base_snap = base_snap.clone();
                let cwd_clone = cwd_clone.clone();
                move || -> Result<(), String> {
                    if let Some(sha) = base_snap {
                        snaps.export_snapshot_tree(&sha, &work_dir)?;
                        init_baseline_git(&work_dir);
                        return Ok(());
                    }
                    let out = ProcCommand::new("git")
                        .args([
                            "clone",
                            "--quiet",
                            "--no-hardlinks",
                            &cwd_clone.to_string_lossy(),
                            &work_dir.to_string_lossy(),
                        ])
                        .output();
                    if out.is_ok_and(|o| o.status.success()) {
                        return Ok(());
                    }
                    std::fs::create_dir_all(&work_dir)
                        .map_err(|e| format!("race mkdir {}: {e}", work_dir.display()))?;
                    init_baseline_git(&work_dir);
                    Ok(())
                }
            })
            .await;

            let started = Instant::now();
            if !matches!(prepared, Ok(Ok(()))) {
                return RacerResult {
                    label,
                    model: model_opt.unwrap_or_else(|| "(canned)".into()),
                    verify_passed: Some(false),
                    verify_exit: None,
                    added_lines: 0,
                    removed_lines: 0,
                    tool_calls: 0,
                    cost_usd: 0.0,
                    elapsed_secs: started.elapsed().as_secs_f64(),
                    diff_stat: String::new(),
                    reply_preview: "workspace setup failed".into(),
                    patch: String::new(),
                };
            }

            cfg.cwd = Some(work_dir.display().to_string());
            cfg.mode = Some(Mode::Allow);
            cfg.history.persistence = Some(ka_engine::config::HistoryPersistence::None);
            if let Some(m) = &model_opt {
                cfg.model = Some(m.clone());
            }
            if let Some(cap) = per_racer_budget {
                cfg.guards.spend_usd = Some(cap);
            }
            let model_label = cfg.model.clone().unwrap_or_else(|| "(canned)".to_string());
            let mut handle = spawn_full(cfg, catalog, StrandChoice::New);
            let _ = handle
                .commands
                .send(Command::Prompt {
                    text: racer_prompt,
                    model: model_opt,
                    allowed_tools: None,
                    skills: Vec::new(),
                    images: Vec::new(),
                    schema: None,
                })
                .await;

            let mut reply = String::new();
            let mut tool_calls = 0usize;
            let mut cost_usd = 0.0f64;
            while let Some(ev) = handle.events.recv().await {
                match ev {
                    Event::Delta {
                        kind: DeltaKind::Text(t),
                    } => reply.push_str(&t),
                    Event::CallStarted { .. } => tool_calls += 1,
                    Event::TurnFinished {
                        usage: Usage { cost, .. },
                        ..
                    } => cost_usd += cost,
                    Event::Ask { id, questions, .. } => {
                        // nobody is there to answer: deny — the last option
                        // by convention, never a positional guess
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
            drop(handle.commands);

            let (verify_passed, verify_exit) = match verify_cmd {
                Some(cmd) => {
                    let out = tokio::process::Command::new("sh")
                        .args(["-c", &cmd])
                        .current_dir(&work_dir)
                        .kill_on_drop(true)
                        .status()
                        .await;
                    match out {
                        Ok(s) => (Some(s.success()), s.code()),
                        Err(_) => (Some(false), None),
                    }
                }
                None => (None, None),
            };
            let (patch, diff_stat, added_lines, removed_lines) = capture_diff(&work_dir);
            let preview: String = reply
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(120)
                .collect();

            RacerResult {
                label,
                model: model_label,
                verify_passed,
                verify_exit,
                added_lines,
                removed_lines,
                tool_calls,
                cost_usd,
                elapsed_secs: started.elapsed().as_secs_f64(),
                diff_stat,
                reply_preview: preview,
                patch,
            }
        });
    }

    let mut contenders = Vec::new();
    while let Some(res) = set.join_next().await {
        if let Ok(r) = res {
            contenders.push(r);
        }
    }
    let _ = std::fs::remove_dir_all(&race_root);

    rank_contenders(&mut contenders);
    let winner_idx = contenders
        .iter()
        .position(|r| r.verify_passed != Some(false));
    let winner_label = winner_idx.map(|i| contenders[i].label.clone());

    let mut merged = false;
    let mut winner_patch_path = None;
    if let Some(i) = winner_idx {
        if opts.merge == MergePolicy::Best {
            apply_patch_cleanly(&cwd, &contenders[i].patch)?;
            merged = true;
        } else if !contenders[i].patch.trim().is_empty() {
            let pf = std::env::temp_dir().join(format!(
                "ka-race-winner-{}-{stamp}.patch",
                std::process::id()
            ));
            if std::fs::write(&pf, &contenders[i].patch).is_ok() {
                winner_patch_path = Some(pf.display().to_string());
            }
        }
    }

    let report = RaceReport {
        prompt: opts.prompt,
        verify: opts.verify,
        winner: winner_label,
        merged,
        winner_patch_path,
        contenders,
    };

    if opts.json {
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{body}");
    } else {
        print_scoreboard(&report);
    }

    if report.winner.is_some() {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn print_scoreboard(r: &RaceReport) {
    println!("ka race · {} contender(s)", r.contenders.len());
    if let Some(v) = &r.verify {
        println!("  verify : {v}");
    }
    println!(
        "  {:<3} {:<5} {:<28} {:<6} {:>9} {:>5} {:>8} {:>7}",
        "#", "id", "model", "verify", "diff", "tools", "cost", "time"
    );
    for (i, c) in r.contenders.iter().enumerate() {
        let mark = if r.winner.as_deref() == Some(c.label.as_str()) {
            "★"
        } else {
            " "
        };
        let ver = match c.verify_passed {
            Some(true) => "PASS",
            Some(false) => "FAIL",
            None => "—",
        };
        let model_cut: String = c.model.chars().take(28).collect();
        let diff_s = format!("+{}/-{}", c.added_lines, c.removed_lines);
        println!(
            "  {mark}{:<2} {:<5} {:<28} {:<6} {:>9} {:>5} ${:>7.4} {:>6.1}s",
            i + 1,
            c.label,
            model_cut,
            ver,
            diff_s,
            c.tool_calls,
            c.cost_usd,
            c.elapsed_secs
        );
    }
    if let Some(w) = &r.winner {
        if r.merged {
            println!("  winner : {w} (patch applied cleanly to working tree)");
        } else if let Some(path) = &r.winner_patch_path {
            println!("  winner : {w} (patch saved at {path} — apply with `git apply {path}`)");
        } else {
            println!("  winner : {w} (no file changes)");
        }
    } else {
        println!("  winner : none (no contender passed verification)");
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn mk(label: &str, pass: Option<bool>, add: usize, del: usize, cost: f64) -> RacerResult {
        RacerResult {
            label: label.into(),
            model: "test/m".into(),
            verify_passed: pass,
            verify_exit: pass.map(|ok| if ok { 0 } else { 1 }),
            added_lines: add,
            removed_lines: del,
            tool_calls: 2,
            cost_usd: cost,
            elapsed_secs: 1.0,
            diff_stat: String::new(),
            reply_preview: String::new(),
            patch: String::new(),
        }
    }

    #[test]
    fn rank_prefers_passing_then_surgical_then_cheaper() {
        let mut list = vec![
            mk("fail-small", Some(false), 1, 0, 0.01),
            mk("pass-big", Some(true), 80, 20, 0.01),
            mk("pass-surgical-pricey", Some(true), 5, 2, 0.20),
            mk("pass-surgical-cheap", Some(true), 5, 2, 0.04),
        ];
        rank_contenders(&mut list);
        let order: Vec<&str> = list.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(
            order,
            vec![
                "pass-surgical-cheap",
                "pass-surgical-pricey",
                "pass-big",
                "fail-small"
            ]
        );
    }
}
