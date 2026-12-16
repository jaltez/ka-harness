//! Local-only harness hit-counter logger (`<data_dir>/metrics.jsonl`).
//!
//! Records which configured permission rules, hooks, and skills actually
//! fire during live turns so `ka doctor --decay` can identify dead rules,
//! unused skills, and expired model workarounds. Strictly local, append-only,
//! owner-only (`0600` on Unix), and zero-network — IO errors never fail a turn.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// File name inside `<KA_DATA_DIR>` for the append-only hit-counter log.
pub const METRICS_FILE: &str = "metrics.jsonl";

/// Size cap for the metrics log: once `metrics.jsonl` reaches this many
/// bytes it is rotated to `metrics.jsonl.1` (overwriting the previous
/// generation) before the next append, so disk use stays bounded and the
/// primary file always holds the newest data. Fixed — no config knob.
const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024;

/// Default lookback window in days for `ka doctor --decay`.
pub const DEFAULT_LOOKBACK_DAYS: u64 = 30;

/// Milliseconds in one day.
const MS_PER_DAY: u64 = 86_400_000;

/// Category of harness artifact recorded in `metrics.jsonl`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    Rule,
    Hook,
    Skill,
}

/// Outcome recorded when a harness artifact fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricOutcome {
    Allow,
    Ask,
    Deny,
    Activated,
    Blocked,
}

/// One append-only JSONL record in `<data_dir>/metrics.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricEntry {
    /// Unix timestamp in milliseconds.
    pub ts_ms: u64,
    /// Harness artifact category (`rule`, `hook`, or `skill`).
    pub kind: MetricKind,
    /// Canonical artifact name (`<tool>:<pattern>`, hook id, or skill name).
    pub name: String,
    /// Outcome (`allow`, `ask`, `deny`, `activated`, `blocked`).
    pub outcome: MetricOutcome,
    /// Active model selector (empty if unset).
    pub model: String,
}

impl MetricEntry {
    /// Build an entry stamped with the current wall-clock time.
    pub fn now(
        kind: MetricKind,
        name: impl Into<String>,
        outcome: MetricOutcome,
        model: impl Into<String>,
    ) -> Self {
        Self {
            ts_ms: now_ms(),
            kind,
            name: name.into(),
            outcome,
            model: model.into(),
        }
    }
}

/// Aggregated hit counts from `<data_dir>/metrics.jsonl` over a lookback window.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MetricSummary {
    /// Whether `metrics.jsonl` existed and could be opened.
    pub log_present: bool,
    /// Total valid entries inside the lookback window.
    pub total_entries: u64,
    /// Number of malformed or non-UTF-8 lines skipped gracefully.
    pub corrupt_lines: u64,
    /// Hit counts per rule identifier (`Rule::metric_name`).
    pub rules: BTreeMap<String, u64>,
    /// Hit counts per hook identifier (`Hook::metric_name`).
    pub hooks: BTreeMap<String, u64>,
    /// Hit counts per skill name.
    pub skills: BTreeMap<String, u64>,
}

impl MetricSummary {
    /// Number of recorded hits for a rule identifier within the lookback window.
    pub fn rule_hits(&self, name: &str) -> u64 {
        self.rules.get(name).copied().unwrap_or(0)
    }

    /// Number of recorded hits for a hook identifier within the lookback window.
    pub fn hook_hits(&self, name: &str) -> u64 {
        self.hooks.get(name).copied().unwrap_or(0)
    }

    /// Number of recorded activations for a skill name within the lookback window.
    pub fn skill_hits(&self, name: &str) -> u64 {
        self.skills.get(name).copied().unwrap_or(0)
    }
}

/// Full path to the local hit-counter log inside `data_dir`.
pub fn metrics_path(data_dir: &Path) -> PathBuf {
    data_dir.join(METRICS_FILE)
}

/// Current Unix wall-clock timestamp in milliseconds.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Append one metric entry to `<data_dir>/metrics.jsonl`.
///
/// Strictly local and best-effort: creates `data_dir` if needed, rotates
/// the log to `metrics.jsonl.1` once it exceeds [`MAX_LOG_BYTES`],
/// enforces owner-only (`0600`) permissions on Unix, and silently ignores
/// any IO or serialization error so logging can never fail a turn.
pub fn record_metric(data_dir: &Path, entry: &MetricEntry) {
    record_metric_capped(data_dir, entry, MAX_LOG_BYTES);
}

/// [`record_metric`] with an explicit size cap (deterministic rotation tests).
fn record_metric_capped(data_dir: &Path, entry: &MetricEntry, cap: u64) {
    let Ok(mut line) = serde_json::to_string(entry) else {
        return;
    };
    line.push('\n');

    if std::fs::create_dir_all(data_dir).is_err() {
        return;
    }
    let path = metrics_path(data_dir);
    // Size-cap rotation BEFORE appending: demote the current log to
    // `metrics.jsonl.1` (previous generation overwritten in place) so the
    // newest entries stay in `metrics.jsonl` and the log never grows past
    // roughly twice the cap. Best-effort like every IO path here — a
    // failed rotation just keeps appending.
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.len() >= cap {
            let rotated = data_dir.join(format!("{METRICS_FILE}.1"));
            let _ = std::fs::remove_file(&rotated);
            let _ = std::fs::rename(&path, &rotated);
        }
    }
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let Ok(mut file) = opts.open(&path) else {
        return;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = file.metadata() {
            if meta.permissions().mode() & 0o777 != 0o600 {
                let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
            }
        }
    }
    let _ = file.write_all(line.as_bytes());
}

/// The rotated previous generation of the log (`metrics.jsonl.1`).
pub fn rotated_metrics_path(data_dir: &Path) -> PathBuf {
    data_dir.join(format!("{METRICS_FILE}.1"))
}

/// Summarize rule, hook, and skill hit counts in `<data_dir>/metrics.jsonl`
/// (and its rotated previous generation `metrics.jsonl.1`) over the last
/// `lookback_days` days.
pub fn summarize_metrics(data_dir: &Path, lookback_days: u64) -> MetricSummary {
    summarize_metrics_at(data_dir, lookback_days, now_ms())
}

/// [`summarize_metrics`] with an explicit reference timestamp (deterministic tests).
///
/// Reads BOTH generations: once the 5 MiB rotation demotes the log to
/// `metrics.jsonl.1`, those hits are still inside the lookback window,
/// and reading only the primary file made every rule, hook, and skill
/// look dead on the far side of a rotation.
pub fn summarize_metrics_at(data_dir: &Path, lookback_days: u64, now_ms: u64) -> MetricSummary {
    let cutoff_ms = now_ms.saturating_sub(lookback_days.saturating_mul(MS_PER_DAY));
    let mut summary = MetricSummary::default();
    summary.log_present = fold_file(&rotated_metrics_path(data_dir), cutoff_ms, &mut summary);
    summary.log_present |= fold_file(&metrics_path(data_dir), cutoff_ms, &mut summary);
    summary
}

/// Add one generation's entries past `cutoff_ms` onto `summary`;
/// whether the file existed and opened.
fn fold_file(path: &Path, cutoff_ms: u64, summary: &mut MetricSummary) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let reader = BufReader::new(file);
    for line_res in reader.lines() {
        let Ok(line) = line_res else {
            summary.corrupt_lines += 1;
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<MetricEntry>(trimmed) else {
            summary.corrupt_lines += 1;
            continue;
        };
        if entry.ts_ms < cutoff_ms {
            continue;
        }
        summary.total_entries += 1;
        let bucket = match entry.kind {
            MetricKind::Rule => &mut summary.rules,
            MetricKind::Hook => &mut summary.hooks,
            MetricKind::Skill => &mut summary.skills,
        };
        *bucket.entry(entry.name).or_insert(0) += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ka-metrics-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn append_read_and_summarize_rules_hooks_and_skills() {
        let dir = temp_dir("summarize");
        let base_ts = 1_800_000_000_000u64;

        record_metric(
            &dir,
            &MetricEntry {
                ts_ms: base_ts - 1_000,
                kind: MetricKind::Rule,
                name: "bash:git push --force*".into(),
                outcome: MetricOutcome::Deny,
                model: "anthropic/claude-sonnet-5".into(),
            },
        );
        record_metric(
            &dir,
            &MetricEntry {
                ts_ms: base_ts - 500,
                kind: MetricKind::Rule,
                name: "bash:git push --force*".into(),
                outcome: MetricOutcome::Deny,
                model: "anthropic/claude-sonnet-5".into(),
            },
        );
        record_metric(
            &dir,
            &MetricEntry {
                ts_ms: base_ts - 400,
                kind: MetricKind::Hook,
                name: "pre_tool_use:bash:lint.sh".into(),
                outcome: MetricOutcome::Blocked,
                model: "anthropic/claude-sonnet-5".into(),
            },
        );
        record_metric(
            &dir,
            &MetricEntry {
                ts_ms: base_ts - 200,
                kind: MetricKind::Skill,
                name: "rust-audit".into(),
                outcome: MetricOutcome::Activated,
                model: "openai/gpt-5.4".into(),
            },
        );

        let path = metrics_path(&dir);
        let raw = std::fs::read_to_string(&path).unwrap();
        assert_eq!(raw.lines().count(), 4);
        assert!(raw.contains("\"kind\":\"rule\""));
        assert!(raw.contains("\"outcome\":\"deny\""));
        assert!(raw.contains("\"kind\":\"hook\""));
        assert!(raw.contains("\"outcome\":\"blocked\""));
        assert!(raw.contains("\"kind\":\"skill\""));
        assert!(raw.contains("\"outcome\":\"activated\""));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "metrics.jsonl must be owner-only (0600)");
        }

        let summary = summarize_metrics_at(&dir, 30, base_ts);
        assert!(summary.log_present);
        assert_eq!(summary.total_entries, 4);
        assert_eq!(summary.corrupt_lines, 0);
        assert_eq!(summary.rule_hits("bash:git push --force*"), 2);
        assert_eq!(summary.rule_hits("bash:rm -rf*"), 0);
        assert_eq!(summary.hook_hits("pre_tool_use:bash:lint.sh"), 1);
        assert_eq!(summary.skill_hits("rust-audit"), 1);
        assert_eq!(summary.skill_hits("never-used"), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lookback_filters_old_entries_and_skips_corrupt_lines() {
        let dir = temp_dir("lookback-corrupt");
        let now = 1_800_000_000_000u64;
        let old = now - 45 * MS_PER_DAY;
        let recent = now - 5 * MS_PER_DAY;

        let path = metrics_path(&dir);
        let content = format!(
            "{}\nnot valid json at all\n{{\"ts_ms\":1}}\n\n{}\n{}\n",
            serde_json::to_string(&MetricEntry {
                ts_ms: old,
                kind: MetricKind::Rule,
                name: "bash:stale*".into(),
                outcome: MetricOutcome::Allow,
                model: "anthropic/claude-sonnet-4".into(),
            })
            .unwrap(),
            serde_json::to_string(&MetricEntry {
                ts_ms: recent,
                kind: MetricKind::Rule,
                name: "bash:fresh*".into(),
                outcome: MetricOutcome::Ask,
                model: "anthropic/claude-sonnet-5".into(),
            })
            .unwrap(),
            serde_json::to_string(&MetricEntry {
                ts_ms: recent,
                kind: MetricKind::Skill,
                name: "deploy".into(),
                outcome: MetricOutcome::Activated,
                model: "anthropic/claude-sonnet-5".into(),
            })
            .unwrap(),
        );
        std::fs::write(&path, content).unwrap();

        let summary = summarize_metrics_at(&dir, 30, now);
        assert!(summary.log_present);
        assert_eq!(summary.total_entries, 2);
        assert_eq!(summary.corrupt_lines, 2);
        assert_eq!(
            summary.rule_hits("bash:stale*"),
            0,
            "45d old entry filtered"
        );
        assert_eq!(summary.rule_hits("bash:fresh*"), 1);
        assert_eq!(summary.skill_hits("deploy"), 1);

        // Wider 60-day lookback includes the 45-day-old entry
        let wide = summarize_metrics_at(&dir, 60, now);
        assert_eq!(wide.total_entries, 3);
        assert_eq!(wide.rule_hits("bash:stale*"), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// F27: appending past the fixed size cap must rotate the log to
    /// `metrics.jsonl.1` (overwriting it) while keeping the newest data
    /// in `metrics.jsonl` for `summarize_metrics_at`.
    #[test]
    fn append_past_cap_rotates_and_preserves_newest_entries() {
        let dir = temp_dir("rotate");
        let entry = |i: usize| {
            MetricEntry::now(
                MetricKind::Rule,
                format!("bash:gen{i}"),
                MetricOutcome::Allow,
                "m",
            )
        };
        for i in 0..5 {
            record_metric_capped(&dir, &entry(i), 200);
        }

        let rotated_path = dir.join(format!("{METRICS_FILE}.1"));
        let rotated = std::fs::read_to_string(&rotated_path).unwrap();
        let current = std::fs::read_to_string(metrics_path(&dir)).unwrap();

        assert!(
            rotated.contains("bash:gen0"),
            "oldest generation must be demoted to metrics.jsonl.1: {rotated}"
        );
        assert!(
            !rotated.contains("bash:gen4"),
            "newest entry must stay in metrics.jsonl: {rotated}"
        );
        assert!(
            current.contains("bash:gen4"),
            "newest entry must be preserved: {current}"
        );
        assert!(
            !current.contains("bash:gen0"),
            "rotated-off data must leave the primary log: {current}"
        );

        // summarize_metrics_at keeps working over the rotated layout —
        // and still counts the demoted generation, which is inside the
        // lookback window like any other recent hit
        let summary = summarize_metrics_at(&dir, 30, now_ms());
        assert!(summary.log_present);
        assert_eq!(summary.rule_hits("bash:gen4"), 1);
        assert_eq!(summary.rule_hits("bash:gen0"), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Both generations fold into one summary: hits demoted to
    /// `metrics.jsonl.1` by the 5 MiB rotation still count toward the
    /// lookback window instead of vanishing from `ka doctor --decay`.
    #[test]
    fn summarize_reads_the_rotated_generation_too() {
        let dir = temp_dir("both-generations");
        let now = 1_800_000_000_000u64;
        let entry = |ts_ms: u64, kind: MetricKind, name: &str| {
            serde_json::to_string(&MetricEntry {
                ts_ms,
                kind,
                name: name.into(),
                outcome: MetricOutcome::Activated,
                model: String::new(),
            })
            .unwrap()
        };
        // the demoted generation: a recent hit, a stale hit, a corrupt line
        std::fs::write(
            rotated_metrics_path(&dir),
            [
                entry(
                    now - 3 * MS_PER_DAY,
                    MetricKind::Rule,
                    "bash:git push --force*",
                ),
                entry(now - 60 * MS_PER_DAY, MetricKind::Rule, "bash:ancient*"),
                "not json".to_string(),
            ]
            .join("\n")
                + "\n",
        )
        .unwrap();
        // the live log: one more hit on the same rule
        std::fs::write(
            metrics_path(&dir),
            entry(now - MS_PER_DAY, MetricKind::Rule, "bash:git push --force*") + "\n",
        )
        .unwrap();

        let summary = summarize_metrics_at(&dir, 30, now);
        assert!(summary.log_present);
        assert_eq!(
            summary.rule_hits("bash:git push --force*"),
            2,
            "the rotated hit and the live hit both count"
        );
        assert_eq!(
            summary.rule_hits("bash:ancient*"),
            0,
            "lookback still filters"
        );
        assert_eq!(summary.corrupt_lines, 1);
        assert_eq!(summary.total_entries, 2);

        // a rotated generation alone is still a log
        std::fs::remove_file(metrics_path(&dir)).unwrap();
        std::fs::write(
            rotated_metrics_path(&dir),
            entry(now, MetricKind::Skill, "deploy") + "\n",
        )
        .unwrap();
        let only_rotated = summarize_metrics_at(&dir, 30, now);
        assert!(only_rotated.log_present);
        assert_eq!(only_rotated.skill_hits("deploy"), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_and_unwritable_path_are_non_fatal() {
        let dir = temp_dir("missing");
        let empty = summarize_metrics(&dir, 30);
        assert!(!empty.log_present);
        assert_eq!(empty.total_entries, 0);

        // Pointing data_dir at an existing regular file cannot create metrics.jsonl inside it,
        // yet record_metric must silently succeed without panicking.
        let file_as_dir = dir.join("not-a-dir");
        std::fs::write(&file_as_dir, "occupied").unwrap();
        record_metric(
            &file_as_dir,
            &MetricEntry::now(
                MetricKind::Rule,
                "bash:*",
                MetricOutcome::Allow,
                "test/model",
            ),
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
