//! Structured Change Receipts (`ka receipt`) — concise, deterministic,
//! AER-1-aligned verification bundles generated from a strand and its
//! workspace diff.
//!
//! The receipt describes the SESSION's work: the files its edit tools
//! changed (successfully — a failed call changed nothing), the
//! working-tree diff against `HEAD`, files created while it ran, and
//! the commits that landed since it started. Dirt that was already
//! there when the session opened (the header's `repo.dirty`) is left
//! out unless the session touched the file too, so someone else's work
//! in progress never contaminates the receipt.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::process::Command as ProcessCommand;

use ka_strand::{Record, Role};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Schema identifier for serialized change receipts.
pub const RECEIPT_SCHEMA: &str = "ka.receipt/v1";

/// Built-in review-size budget (added + removed lines) when neither the
/// active task contract (`max_diff_lines`) nor `[tui] diff_budget_lines`
/// sets one.
pub const DIFF_BUDGET_LINES: usize = 400;

/// Maximum intent length in characters.
const MAX_INTENT_CHARS: usize = 240;

/// Maximum file rows rendered in Markdown before summarizing the remainder.
const MAX_MD_FILES: usize = 12;

/// Largest untracked file whose lines are counted into the receipt
/// (anything bigger is listed without a line count).
const MAX_UNTRACKED_COUNT_BYTES: u64 = 1024 * 1024;

/// Per-file summary included in a [`ChangeReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeSummary {
    /// Relative or recorded file path.
    pub path: String,
    /// Operations observed on this file (`read`, `edit`, `write`,
    /// `rename`, `untracked`, `git`, `commit`).
    pub ops: Vec<String>,
    /// Lines added (from git numstat when available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub added_lines: Option<usize>,
    /// Lines removed (from git numstat when available).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removed_lines: Option<usize>,
}

/// Aggregate diff statistics for a receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffTotals {
    /// Number of modified files.
    pub files: usize,
    /// Total lines added.
    pub added: usize,
    /// Total lines removed.
    pub removed: usize,
    /// True when `added + removed > budget_lines`.
    pub over_budget: bool,
    /// The review-size budget in force (contract, `[tui]
    /// diff_budget_lines`, or the built-in default).
    #[serde(default = "default_budget_lines")]
    pub budget_lines: usize,
    /// Files that were already dirty when the session opened and that
    /// the session never touched: left out of this receipt.
    #[serde(default)]
    pub pre_existing_dirty_files: usize,
    /// True when commits landed since the session started; their line
    /// counts are folded into the per-file totals under the `commit` op.
    #[serde(default)]
    pub head_moved: bool,
}

fn default_budget_lines() -> usize {
    DIFF_BUDGET_LINES
}

/// A single verification step (test, lint, build, or `x.ka.verify_run` record).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationEntry {
    /// Command that was executed.
    pub command: String,
    /// Whether the verification passed.
    pub passed: bool,
    /// True when this verification ran strictly after the final edit/write.
    pub fresh_after_last_edit: bool,
    /// Provenance (`verify_run` or `bash`).
    pub source: String,
}

/// Token and cost totals across the strand.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ReceiptUsage {
    /// Number of recorded turns.
    pub turns: usize,
    /// Total cost in USD (primary turns).
    pub cost_usd: f64,
    /// Total input tokens.
    pub input_tokens: u64,
    /// Total output tokens.
    pub output_tokens: u64,
    /// Total cache-read tokens.
    pub cache_read_tokens: u64,
    /// Total cache-write tokens. Additive.
    #[serde(default)]
    pub cache_write_tokens: u64,
    /// Harness-side model calls (`x.ka.aux_call`: titles, digests,
    /// recaps, classifiers…). Additive.
    #[serde(default)]
    pub aux_calls: usize,
    /// USD spent by those calls. Additive.
    #[serde(default)]
    pub aux_cost_usd: f64,
    /// Uncached input tokens of those calls. Additive.
    #[serde(default)]
    pub aux_input_tokens: u64,
    /// Output tokens of those calls. Additive.
    #[serde(default)]
    pub aux_output_tokens: u64,
}

/// Deterministic, AER-1-aligned Change Receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChangeReceipt {
    /// Schema tag (`"ka.receipt/v1"`).
    pub schema: String,
    /// Strand identifier.
    pub strand_id: String,
    /// Strand creation timestamp (RFC 3339).
    pub created_ts: String,
    /// Working directory recorded in the strand header.
    pub cwd: String,
    /// Git branch recorded in the strand header, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// Models observed in the strand, in order of first use.
    pub models_used: Vec<String>,
    /// First user prompt, trimmed and capped to 240 characters.
    pub intent: String,
    /// Sorted list of files touched during the strand or present in git diff.
    pub files_touched: Vec<FileChangeSummary>,
    /// Aggregate diff totals and budget flag.
    pub diff_totals: DiffTotals,
    /// Verification commands and their freshness relative to the last edit.
    pub verifications: Vec<VerificationEntry>,
    /// Count of tool errors and failed verification runs.
    pub retries_and_errors: usize,
    /// Token and cost usage summary.
    pub usage: ReceiptUsage,
    /// Deterministic SHA-256 hex digest over the canonical receipt payload.
    pub digest_sha256: String,
    /// Ready-to-paste commit/PR attribution trailer.
    pub attribution_trailer: String,
}

/// Live git statistics collected best-effort from the workspace.
#[derive(Debug, Clone, Default)]
pub struct GitDiffStats {
    /// Per-path `(added, removed)` line counts from `git diff --numstat`
    /// of the working tree against `HEAD`.
    pub numstat: BTreeMap<String, (usize, usize)>,
    /// Optional SHA-256 hex of the raw numstat output for binding into the digest.
    pub diff_hash: Option<String>,
    /// Untracked paths (`git status --porcelain` `??` entries).
    pub untracked: Vec<String>,
    /// Per-path line counts of the commits that landed since the session
    /// started (`git diff --numstat <base> HEAD`).
    pub committed: BTreeMap<String, (usize, usize)>,
    /// SHA-256 hex of the committed numstat output, when any.
    pub committed_hash: Option<String>,
    /// `HEAD` moved since the session started.
    pub head_moved: bool,
}

/// Collect best-effort git diff stats in `cwd`. Returns empty stats if `cwd` is
/// not a git repository or `git` is unavailable.
#[cfg(test)]
#[allow(dead_code)]
pub fn collect_git_diff_stats(cwd: &Path) -> GitDiffStats {
    collect_git_diff_stats_since(cwd, None)
}

/// [`collect_git_diff_stats`] for a session that started at `since_ts`
/// (the strand header's RFC 3339 timestamp): when `HEAD` moved since
/// then, the commits that landed are numstat'd from the commit `HEAD`
/// pointed at back then. Without them a session that committed its own
/// work (auto-commit, a `git commit` tool call) would read as "nothing
/// changed": its diff is no longer in the working tree.
pub fn collect_git_diff_stats_since(cwd: &Path, since_ts: Option<&str>) -> GitDiffStats {
    let mut stats = GitDiffStats::default();
    let working = run_git(cwd, &["diff", "--numstat", "HEAD"])
        .or_else(|| run_git(cwd, &["diff", "--numstat"]));
    if let Some(text) = working {
        stats.numstat = parse_numstat(&text);
        stats.diff_hash = (!text.trim().is_empty()).then(|| sha256_hex(text.as_bytes()));
    }
    if let Some(text) = run_git(cwd, &["status", "--porcelain"]) {
        stats.untracked = text
            .lines()
            .filter_map(|line| line.strip_prefix("?? "))
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(str::to_string)
            .collect();
    }
    if let (Some(base), Some(head)) = (
        since_ts.and_then(|ts| commit_at(cwd, ts)),
        rev_parse_head(cwd),
    ) && base != head
    {
        stats.head_moved = true;
        if let Some(text) = run_git(cwd, &["diff", "--numstat", &base, &head]) {
            stats.committed = parse_numstat(&text);
            stats.committed_hash = (!text.trim().is_empty()).then(|| sha256_hex(text.as_bytes()));
        }
    }
    stats
}

/// Parse `git diff --numstat` output; binary files report `-` and count 0.
fn parse_numstat(text: &str) -> BTreeMap<String, (usize, usize)> {
    let mut numstat = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split('\t');
        let (Some(added_s), Some(removed_s), Some(path)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let added = added_s.parse::<usize>().unwrap_or(0);
        let removed = removed_s.parse::<usize>().unwrap_or(0);
        if !path.is_empty() {
            numstat.insert(path.to_string(), (added, removed));
        }
    }
    numstat
}

/// The review-size budget in force: the active task contract's
/// `max_diff_lines` when `cfg` names a contract carrying one, else
/// `[tui] diff_budget_lines`, else [`DIFF_BUDGET_LINES`].
pub fn diff_budget_for(cfg: Option<&ka_engine::config::Config>, cwd: &Path) -> usize {
    let configured = cfg.and_then(|cfg| {
        cfg.spec
            .contract
            .as_deref()
            .and_then(|contract| {
                let path = Path::new(contract);
                let path = if path.is_absolute() {
                    path.to_path_buf()
                } else {
                    cwd.join(path)
                };
                ka_engine::contract::load_contract(&path).ok()
            })
            .and_then(|contract| contract.max_diff_lines)
            .or(cfg.tui.diff_budget_lines)
    });
    configured.unwrap_or(DIFF_BUDGET_LINES)
}

fn run_git(cwd: &Path, args: &[&str]) -> Option<String> {
    let out = ProcessCommand::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

/// `HEAD` of the repository at `cwd`.
fn rev_parse_head(cwd: &Path) -> Option<String> {
    run_git(cwd, &["rev-parse", "HEAD"])
        .map(|head| head.trim().to_string())
        .filter(|head| !head.is_empty())
}

/// The last commit on the first-parent history made no later than the
/// RFC 3339 instant `ts` — the commit `HEAD` pointed at around then.
fn commit_at(cwd: &Path, ts: &str) -> Option<String> {
    let seconds = rfc3339_to_unix(ts)?;
    // git's internal date format: `<unix timestamp> <offset>`
    run_git(
        cwd,
        &[
            "rev-list",
            "-1",
            "--first-parent",
            &format!("--before={seconds} +0000"),
            "HEAD",
        ],
    )
    .map(|sha| sha.trim().to_string())
    .filter(|sha| !sha.is_empty())
}

/// Unix seconds of an RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`,
/// the shape `ka_strand::now_rfc3339` writes); fractional seconds and
/// any other offset are tolerated by ignoring everything past the
/// seconds.
fn rfc3339_to_unix(ts: &str) -> Option<i64> {
    let bytes = ts.as_bytes();
    if bytes.len() < 20 || bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' {
        return None;
    }
    let num = |range: std::ops::Range<usize>| ts.get(range)?.parse::<i64>().ok();
    let (year, month, day) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (hour, minute, second) = (num(11..13)?, num(14..16)?, num(17..19)?);
    if !(1..=12).contains(&month) {
        return None;
    }
    // days from the civil date (Howard Hinnant's days_from_civil)
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// Build a [`ChangeReceipt`] from strand records and optional workspace git diff stats.
pub fn build_receipt(
    records: &[Record],
    git_stats: &GitDiffStats,
    diff_budget_lines: usize,
) -> ChangeReceipt {
    let mut strand_id = String::new();
    let mut created_ts = String::new();
    let mut cwd = String::new();
    let mut branch: Option<String> = None;
    // paths already dirty when the session opened (the header snapshot)
    let mut pre_session_dirty: Vec<String> = Vec::new();
    let mut models_used: Vec<String> = Vec::new();
    let mut intent = String::new();
    let mut usage = ReceiptUsage::default();
    let mut retries_and_errors: usize = 0;

    // path -> set of ops
    let mut file_ops: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    // every path a successful edit-class call named
    let mut session_paths: BTreeSet<String> = BTreeSet::new();
    // call_id -> (command, seq)
    let mut pending_bash: HashMap<String, (String, usize)> = HashMap::new();
    // (command, passed, seq, source)
    let mut raw_verifications: Vec<(String, bool, usize, String)> = Vec::new();

    // file ops wait for their call's result: a failed call changed nothing
    let mut pending_files: HashMap<String, PendingFileOp> = HashMap::new();
    // calls that may change the workspace without naming a file
    // (mutating bash, `code`, `delegate`, …): call_id -> seq
    let mut pending_mutations: HashMap<String, usize> = HashMap::new();

    let mut seq: usize = 0;
    let mut last_edit_seq: Option<usize> = None;
    // `true` once a tool result landed for an op: unresolved calls at the
    // end of the walk (a crash mid-turn) still count as their tool intended
    let land = |op: PendingFileOp,
                file_ops: &mut BTreeMap<String, BTreeSet<String>>,
                session_paths: &mut BTreeSet<String>,
                last_edit_seq: &mut Option<usize>| {
        if op.edit {
            session_paths.insert(op.path.clone());
            *last_edit_seq = (*last_edit_seq).max(Some(op.seq));
        }
        file_ops
            .entry(op.path)
            .or_default()
            .insert(op.op.to_string());
    };

    for record in records {
        match record {
            Record::Header {
                id,
                ts,
                cwd: header_cwd,
                repo,
                ..
            } => {
                strand_id = id.0.clone();
                created_ts = ts.clone();
                cwd = header_cwd.clone();
                branch = repo.as_ref().map(|r| r.branch.clone());
                pre_session_dirty = repo.as_ref().map(|r| r.dirty.clone()).unwrap_or_default();
            }
            Record::Change {
                model: Some(model), ..
            } => {
                if !models_used.iter().any(|m| m == model) {
                    models_used.push(model.clone());
                }
            }
            Record::Usage {
                cost,
                input,
                output,
                cache_read,
                cache_write,
                ..
            } => {
                usage.turns += 1;
                usage.cost_usd += *cost;
                usage.input_tokens += *input;
                usage.output_tokens += *output;
                usage.cache_read_tokens += *cache_read;
                usage.cache_write_tokens += *cache_write;
            }
            Record::Custom { ns, data, .. } if ns == ka_strand::AUX_CALL_NS => {
                let count = |key: &str| data.get(key).and_then(|v| v.as_u64()).unwrap_or(0);
                usage.aux_calls += 1;
                usage.aux_input_tokens += count("input_tokens");
                usage.aux_output_tokens += count("output_tokens");
                if let Some(cost) = data.get("cost_usd").and_then(|v| v.as_f64())
                    && cost.is_finite()
                {
                    usage.aux_cost_usd += cost;
                }
            }
            Record::Message {
                role,
                content,
                calls,
                results,
                ..
            } => {
                if *role == Role::User && intent.is_empty() {
                    let trimmed = content.trim();
                    if !trimmed.is_empty() {
                        intent = normalize_intent(trimmed);
                    }
                }
                if *role == Role::Assistant {
                    for call in calls {
                        seq += 1;
                        let tool = call.tool.as_str();
                        if is_edit_tool(tool) {
                            if let Some(path) = extract_path(&call.arguments) {
                                pending_files.insert(
                                    call.id.clone(),
                                    PendingFileOp {
                                        path,
                                        op: normalize_op(tool),
                                        seq,
                                        edit: true,
                                    },
                                );
                            } else {
                                // an edit-class call with no file of its own
                                // (`code`, `delegate`, `team`,
                                // `external_agent`): the workspace may have moved
                                pending_mutations.insert(call.id.clone(), seq);
                            }
                        } else if tool == "read" {
                            if let Some(path) = extract_path(&call.arguments) {
                                pending_files.insert(
                                    call.id.clone(),
                                    PendingFileOp {
                                        path,
                                        op: "read",
                                        seq,
                                        edit: false,
                                    },
                                );
                            }
                        } else if matches!(tool, "bash" | "shell")
                            && let Some(cmd) = extract_command(&call.arguments)
                        {
                            if is_verification_command(&cmd) {
                                pending_bash.insert(call.id.clone(), (cmd.clone(), seq));
                            }
                            if is_mutating_command(&cmd) {
                                pending_mutations.insert(call.id.clone(), seq);
                            }
                        }
                    }
                }
                if *role == Role::Tool {
                    for res in results {
                        if res.is_error {
                            retries_and_errors += 1;
                        }
                        // only a call that SUCCEEDED changed anything
                        if let Some(op) = pending_files.remove(&res.call_id)
                            && !res.is_error
                        {
                            land(op, &mut file_ops, &mut session_paths, &mut last_edit_seq);
                        }
                        if let Some(call_seq) = pending_mutations.remove(&res.call_id)
                            && !res.is_error
                        {
                            last_edit_seq = last_edit_seq.max(Some(call_seq));
                        }
                        if let Some((cmd, call_seq)) = pending_bash.remove(&res.call_id) {
                            raw_verifications.push((
                                cmd,
                                !res.is_error,
                                call_seq,
                                "bash".to_string(),
                            ));
                        }
                    }
                }
            }
            Record::Custom { ns, data, .. } if ns == ka_strand::VERIFY_RUN_NS => {
                seq += 1;
                let cmd = data
                    .get("command")
                    .and_then(|v| v.as_str())
                    .unwrap_or("verify")
                    .to_string();
                // Producer (`VerifyTracker::verify_run_record`) writes `ok`;
                // `passed`/`exit_code` are legacy fallbacks for older strands.
                let passed = data
                    .get("ok")
                    .and_then(|v| v.as_bool())
                    .or_else(|| {
                        data.get("passed").and_then(|v| v.as_bool()).or_else(|| {
                            data.get("exit_code")
                                .and_then(|v| v.as_i64())
                                .map(|code| code == 0)
                        })
                    })
                    .unwrap_or(false);
                if !passed {
                    retries_and_errors += 1;
                }
                raw_verifications.push((cmd, passed, seq, "verify_run".to_string()));
            }
            _ => {}
        }
    }

    // calls whose result never landed (a crash mid-turn): the tool was
    // dispatched, so the receipt reads them as their tool intended
    for (_, op) in pending_files {
        land(op, &mut file_ops, &mut session_paths, &mut last_edit_seq);
    }
    for (_, call_seq) in pending_mutations {
        last_edit_seq = last_edit_seq.max(Some(call_seq));
    }

    // git: the working tree against HEAD, files created while the session
    // ran, and the commits that landed since it started. A path the
    // header already listed as dirty stays out unless the session edited
    // it: that dirt is someone else's work in progress.
    let pre_existing = |path: &str| {
        !session_paths.contains(path) && pre_session_dirty.iter().any(|d| same_path(d, path))
    };
    let mut pre_existing_dirty_files = 0usize;
    for path in git_stats.numstat.keys() {
        if pre_existing(path) {
            pre_existing_dirty_files += 1;
        } else {
            file_ops
                .entry(path.clone())
                .or_default()
                .insert("git".to_string());
        }
    }
    for path in &git_stats.untracked {
        if pre_existing(path) {
            pre_existing_dirty_files += 1;
        } else {
            file_ops
                .entry(path.clone())
                .or_default()
                .insert("untracked".to_string());
        }
    }
    for path in git_stats.committed.keys() {
        if pre_existing(path) {
            pre_existing_dirty_files += 1;
        } else {
            file_ops
                .entry(path.clone())
                .or_default()
                .insert("commit".to_string());
        }
    }

    let mut files_touched = Vec::with_capacity(file_ops.len());
    let mut modified_files: usize = 0;
    let mut total_added: usize = 0;
    let mut total_removed: usize = 0;

    for (path, ops_set) in file_ops {
        let ops: Vec<String> = ops_set.into_iter().collect();
        let untracked = git_stats.untracked.iter().any(|u| same_path(u, &path))
            && !git_stats.numstat.contains_key(&path);
        let (added_lines, removed_lines) = line_counts(&path, &cwd, untracked, git_stats);
        total_added += added_lines.unwrap_or(0);
        total_removed += removed_lines.unwrap_or(0);
        if is_modified(added_lines, &ops) {
            modified_files += 1;
        }
        files_touched.push(FileChangeSummary {
            path,
            ops,
            added_lines,
            removed_lines,
        });
    }

    let diff_totals = DiffTotals {
        files: modified_files,
        added: total_added,
        removed: total_removed,
        over_budget: total_added.saturating_add(total_removed) > diff_budget_lines,
        budget_lines: diff_budget_lines,
        pre_existing_dirty_files,
        head_moved: git_stats.head_moved,
    };

    let verifications: Vec<VerificationEntry> = raw_verifications
        .into_iter()
        .map(|(command, passed, v_seq, source)| {
            let fresh_after_last_edit = match last_edit_seq {
                Some(edit_seq) => v_seq > edit_seq,
                None => true,
            };
            VerificationEntry {
                command,
                passed,
                fresh_after_last_edit,
                source,
            }
        })
        .collect();

    let digest_sha256 = compute_digest(
        &strand_id,
        &intent,
        &files_touched,
        &verifications,
        git_stats.diff_hash.as_deref(),
        git_stats.committed_hash.as_deref(),
    );

    let primary_model = models_used.first().map(String::as_str).unwrap_or("unknown");
    let short_digest = digest_sha256.get(..16).unwrap_or(digest_sha256.as_str());
    let attribution_trailer =
        format!("Assisted-by: ka ({primary_model})\nKa-Receipt: sha256:{short_digest}");

    ChangeReceipt {
        schema: RECEIPT_SCHEMA.to_string(),
        strand_id,
        created_ts,
        cwd,
        branch,
        models_used,
        intent,
        files_touched,
        diff_totals,
        verifications,
        retries_and_errors,
        usage,
        digest_sha256,
        attribution_trailer,
    }
}

/// A file operation waiting for its call's result.
struct PendingFileOp {
    path: String,
    op: &'static str,
    seq: usize,
    /// An edit-class call (moves the "last edit" marker).
    edit: bool,
}

/// `(added, removed)` of one path: the working tree against `HEAD` plus
/// the commits since the session started; a file created while the
/// session ran is counted off disk (text, under the size cap).
fn line_counts(
    path: &str,
    cwd: &str,
    untracked: bool,
    git_stats: &GitDiffStats,
) -> (Option<usize>, Option<usize>) {
    let working = git_stats.numstat.get(path).copied();
    let committed = git_stats.committed.get(path).copied();
    let sum = |pick: fn((usize, usize)) -> usize| match (working, committed) {
        (None, None) => None,
        (a, b) => Some(a.map(pick).unwrap_or(0) + b.map(pick).unwrap_or(0)),
    };
    let added = sum(|(a, _)| a).or_else(|| untracked.then(|| untracked_lines(cwd, path)));
    (added, sum(|(_, r)| r))
}

/// Lines of an untracked text file on disk; 0 for anything missing,
/// binary, or over the size cap.
fn untracked_lines(cwd: &str, path: &str) -> usize {
    let Ok(bytes) = std::fs::read(Path::new(cwd).join(path)) else {
        return 0;
    };
    if bytes.len() as u64 > MAX_UNTRACKED_COUNT_BYTES || bytes.contains(&0) {
        return 0;
    }
    let text = String::from_utf8_lossy(&bytes);
    text.lines().count()
}

/// Whether two git paths name the same file across the two spellings
/// `git status --porcelain` and `git diff --numstat` use (renames:
/// `old -> new` and `old => new`): the name a path ENDS with is its
/// current one.
fn same_path(a: &str, b: &str) -> bool {
    a == b || current_name(a) == current_name(b)
}

/// The post-rename name of a git path (`a => b`, `a -> b`), trimmed of
/// the quotes and braces git adds around names with spaces.
fn current_name(path: &str) -> &str {
    let renamed = path
        .rsplit_once(" => ")
        .or_else(|| path.rsplit_once(" -> "))
        .map_or(path, |(_, new)| new);
    renamed.trim_matches(['"', '{', '}', ' '])
}

fn is_modified(added_lines: Option<usize>, ops: &[String]) -> bool {
    const EDIT_OPS: [&str; 6] = ["edit", "write", "delete", "rename", "git", "commit"];
    added_lines.is_some() || ops.iter().any(|o| EDIT_OPS.contains(&o.as_str()))
}

/// Render a [`ChangeReceipt`] as concise, PR-ready Markdown.
pub fn format_markdown(receipt: &ChangeReceipt) -> String {
    let mut out = String::new();
    out.push_str("## Change Receipt\n\n");

    let intent_display = if receipt.intent.is_empty() {
        "_No user prompt recorded._"
    } else {
        receipt.intent.as_str()
    };
    out.push_str(&format!("**Intent:** {intent_display}\n"));

    let models_display = if receipt.models_used.is_empty() {
        "unknown".to_string()
    } else {
        receipt.models_used.join(", ")
    };
    let branch_suffix = match receipt.branch.as_deref() {
        Some(b) if !b.is_empty() => format!(" · **Branch:** `{b}`"),
        _ => String::new(),
    };
    out.push_str(&format!(
        "**Models:** {models_display} · **Strand:** `{}`{branch_suffix}\n\n",
        receipt.strand_id
    ));

    let budget_warn = if receipt.diff_totals.over_budget {
        format!(
            " — **WARNING: over the {}-line review budget**",
            receipt.diff_totals.budget_lines
        )
    } else {
        String::new()
    };
    out.push_str(&format!(
        "### Files Changed ({} files, +{} / -{}){budget_warn}\n",
        receipt.diff_totals.files, receipt.diff_totals.added, receipt.diff_totals.removed
    ));
    if receipt.files_touched.is_empty() {
        out.push_str("_No files recorded._\n");
    } else {
        for f in receipt.files_touched.iter().take(MAX_MD_FILES) {
            let ops = f.ops.join(",");
            match (f.added_lines, f.removed_lines) {
                (Some(a), Some(r)) => {
                    out.push_str(&format!("- `{}` ({ops}, +{a}/-{r})\n", f.path));
                }
                _ => {
                    out.push_str(&format!("- `{}` ({ops})\n", f.path));
                }
            }
        }
        if receipt.files_touched.len() > MAX_MD_FILES {
            let extra = receipt.files_touched.len() - MAX_MD_FILES;
            out.push_str(&format!("- _... and {extra} more files_\n"));
        }
    }
    if receipt.diff_totals.pre_existing_dirty_files > 0 {
        out.push_str(&format!(
            "- _{} file(s) already dirty before the session are left out_\n",
            receipt.diff_totals.pre_existing_dirty_files
        ));
    }
    if receipt.diff_totals.head_moved {
        out.push_str(
            "- _commits landed during the session: their lines are folded in under `commit`_\n",
        );
    }
    out.push('\n');

    out.push_str("### Verification\n");
    if receipt.verifications.is_empty() {
        out.push_str("_No verification runs recorded._\n\n");
    } else {
        out.push_str("| Command | Status | Fresh after last edit? |\n");
        out.push_str("| --- | --- | --- |\n");
        for v in &receipt.verifications {
            let status = if v.passed { "PASS" } else { "FAIL" };
            let fresh = if v.fresh_after_last_edit { "yes" } else { "no" };
            let cmd = v.command.replace('|', "\\|");
            out.push_str(&format!("| `{cmd}` | {status} | {fresh} |\n"));
        }
        out.push('\n');
    }

    let aux = if receipt.usage.aux_calls > 0 {
        format!(
            " · ${:.4} aux over {}",
            receipt.usage.aux_cost_usd, receipt.usage.aux_calls
        )
    } else {
        String::new()
    };
    out.push_str(&format!(
        "**Stats:** {} turns · ${:.4}{} · {} in / {} out ({} cached, {} cache-written) · {} errors/retries\n\n",
        receipt.usage.turns,
        receipt.usage.cost_usd,
        aux,
        receipt.usage.input_tokens,
        receipt.usage.output_tokens,
        receipt.usage.cache_read_tokens,
        receipt.usage.cache_write_tokens,
        receipt.retries_and_errors,
    ));

    out.push_str("```text\n");
    out.push_str(&receipt.attribution_trailer);
    out.push_str(&format!("\nDigest-SHA256: {}\n", receipt.digest_sha256));
    out.push_str("```\n");
    out
}

fn normalize_intent(raw: &str) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let truncated: String = chars.by_ref().take(MAX_INTENT_CHARS).collect();
    if chars.next().is_some() {
        format!("{truncated}...")
    } else {
        truncated
    }
}

/// Hands that change the workspace: the file editors, the LSP
/// refactors, and the hands that drive other writers (`code` scripts,
/// delegated children, external agents).
fn is_edit_tool(tool: &str) -> bool {
    matches!(
        tool,
        "edit"
            | "write"
            | "patch"
            | "multi_edit"
            | "delete"
            | "apply_patch"
            | "lsp_rename"
            | "lsp_actions"
            | "code"
            | "delegate"
            | "team"
            | "external_agent"
    )
}

fn normalize_op(tool: &str) -> &'static str {
    match tool {
        "write" => "write",
        "delete" => "delete",
        "lsp_rename" => "rename",
        _ => "edit",
    }
}

fn extract_path(args: &serde_json::Value) -> Option<String> {
    args.get("path")
        .or_else(|| args.get("file_path"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn extract_command(args: &serde_json::Value) -> Option<String> {
    args.get("command")
        .or_else(|| args.get("cmd"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn is_verification_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "cargo test",
        "cargo check",
        "cargo clippy",
        "cargo fmt",
        "cargo xtask ci",
        "pytest",
        "npm test",
        "pnpm test",
        "yarn test",
        "bun test",
        "vitest",
        "jest",
        "go test",
        "make test",
        "ruff check",
        "eslint",
        "mypy",
        "tsc ",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

/// Shell openers that only read: a command segment starting with one of
/// these (and writing nothing — see [`segment_is_mutating`]) changes no
/// file.
const READ_ONLY_OPENERS: &[&str] = &[
    "cat",
    "ls",
    "head",
    "tail",
    "wc",
    "pwd",
    "echo",
    "printf",
    "grep",
    "rg",
    "egrep",
    "fgrep",
    "ag",
    "ack",
    "which",
    "whereis",
    "type",
    "file",
    "stat",
    "du",
    "df",
    "env",
    "printenv",
    "whoami",
    "id",
    "uname",
    "date",
    "true",
    "false",
    "diff",
    "sort",
    "uniq",
    "cut",
    "tr",
    "awk",
    "jq",
    "yq",
    "basename",
    "dirname",
    "realpath",
    "readlink",
    "sha256sum",
    "shasum",
    "md5sum",
    "seq",
    "sleep",
    "tree",
    "less",
    "more",
    "man",
    "help",
    "pytest",
    "tsc",
    "eslint",
    "mypy",
    "ruff",
    "vitest",
    "jest",
    "go",
    "cargo",
    "npm",
    "pnpm",
    "yarn",
    "bun",
    "make",
    "git",
    "sed",
    "find",
    "test",
    "[",
    "command",
    "hash",
    "getent",
    "nproc",
    "uptime",
];

/// Whether a shell command may change the workspace. A heuristic over
/// each `&&` / `||` / `;` / `|` / newline-separated segment: a segment
/// only reads when its opener is a known reader or verification runner
/// AND nothing in it writes — no output redirection, `tee`, `sed -i`,
/// `find -delete`/`-exec`, and no git/cargo/npm subcommand outside the
/// read-only set. Anything unknown counts as mutating: the receipt
/// would rather order a verification as stale than call a build step
/// fresh evidence.
fn is_mutating_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    if has_write_redirect(&lower) {
        return true;
    }
    cmd.split(['&', '|', ';', '\n'])
        .filter(|segment| !segment.trim().is_empty())
        .any(|segment| segment_is_mutating(segment.trim()))
}

/// An output redirection that writes a file (`> out`, `>> out`,
/// `2> err`): fd duplication (`>&1`) and `/dev/null` sinks do not
/// count, and neither does the `->` of an arrow inside an argument.
fn has_write_redirect(lower: &str) -> bool {
    let mut chars = lower.chars().peekable();
    let mut prev = ' ';
    while let Some(c) = chars.next() {
        if c == '>' && prev != '-' {
            match chars.peek() {
                Some('>') => {
                    chars.next();
                }
                Some('&') => {
                    prev = '&';
                    continue;
                }
                _ => {}
            }
            let target: String = chars.by_ref().take_while(|c| !c.is_whitespace()).collect();
            if target != "/dev/null" {
                return true;
            }
            prev = ' ';
            continue;
        }
        prev = c;
    }
    false
}

/// Whether one command segment can change the workspace.
fn segment_is_mutating(segment: &str) -> bool {
    let lower = segment.to_ascii_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    // a flag named exactly (`-D`, `-i`, `--delete`), or a longer
    // spelling of a multi-character one (`-execdir` under `-exec`).
    // Two-character flags match exactly, so `--ignore-case` never
    // reads as `sed -i`.
    let flag = |needles: &[&str]| {
        words.iter().any(|w| {
            needles
                .iter()
                .any(|n| *w == *n || (n.len() > 2 && w.starts_with(*n)))
        })
    };
    // the opener sits past any leading `VAR=value` assignments
    let assignment = |w: &str| {
        w.split_once('=').is_some_and(|(k, _)| {
            !k.is_empty() && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
    };
    let start = words.iter().take_while(|w| assignment(w)).count();
    let Some(first) = words.get(start) else {
        return false;
    };
    let opener = first
        .trim_start_matches(['(', '{'])
        .rsplit('/')
        .next()
        .unwrap_or("");
    let sub = words.get(start + 1).copied().unwrap_or("");
    let rest: &[&str] = words.get(start + 2..).unwrap_or(&[]);
    if !READ_ONLY_OPENERS.contains(&opener) {
        return true;
    }
    match opener {
        "sed" => flag(&["-i", "--in-place"]),
        "find" => flag(&["-delete", "-exec", "-ok", "-fprint"]),
        "git" => {
            !matches!(
                sub,
                "status"
                    | "log"
                    | "diff"
                    | "show"
                    | "rev-parse"
                    | "ls-files"
                    | "blame"
                    | "describe"
                    | "shortlog"
                    | "cat-file"
                    | "ls-tree"
                    | "grep"
                    | "remote"
                    | "branch"
                    | "tag"
            ) || flag(&["-D", "-d", "-M", "-m", "--delete", "--move"])
        }
        "cargo" => {
            !matches!(
                sub,
                "test" | "check" | "clippy" | "nextest" | "metadata" | "fmt"
            ) || (sub == "fmt" && !rest.contains(&"--check"))
        }
        "npm" | "pnpm" | "yarn" | "bun" => {
            !matches!(sub, "test" | "ls" | "list" | "run")
                || (sub == "run" && !rest.iter().any(|w| matches!(*w, "test" | "lint" | "check")))
        }
        "make" => {
            matches!(sub, "" | "all" | "build" | "install" | "clean") || rest.contains(&"clean")
        }
        "go" => !matches!(sub, "test" | "vet" | "version" | "env" | "list"),
        "python" | "python3" => {
            !(rest.first() == Some(&"-m")
                && matches!(rest.get(1), Some(&("pytest" | "mypy" | "ruff"))))
        }
        _ => false,
    }
}

#[derive(Serialize)]
struct CanonicalDigestPayload<'a> {
    schema: &'static str,
    strand_id: &'a str,
    intent: &'a str,
    files_touched: &'a [FileChangeSummary],
    verifications: &'a [VerificationEntry],
    git_diff_hash: Option<&'a str>,
    /// Hash of the commits that landed since the session started.
    #[serde(skip_serializing_if = "Option::is_none")]
    git_committed_hash: Option<&'a str>,
}

fn compute_digest(
    strand_id: &str,
    intent: &str,
    files_touched: &[FileChangeSummary],
    verifications: &[VerificationEntry],
    git_diff_hash: Option<&str>,
    git_committed_hash: Option<&str>,
) -> String {
    let payload = CanonicalDigestPayload {
        schema: RECEIPT_SCHEMA,
        strand_id,
        intent,
        files_touched,
        verifications,
        git_diff_hash,
        git_committed_hash,
    };
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    sha256_hex(&bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}
#[cfg(test)]
mod tests {
    use super::*;
    use ka_protocol::{RecordId, StrandId};
    use ka_strand::{RepoSnapshot, StoredCall, StoredResult};

    fn sample_records(edit_after_test: bool) -> Vec<Record> {
        let mut records = vec![
            Record::Header {
                id: StrandId("strand-receipt-01".to_string()),
                ts: "2026-12-13T10:00:00Z".to_string(),
                cwd: "/tmp/demo".to_string(),
                version: 1,
                repo: Some(RepoSnapshot {
                    branch: "feat/receipts".to_string(),
                    dirty: vec![],
                }),
                parent: None,
            },
            Record::Change {
                id: RecordId("r1".to_string()),
                model: Some("anthropic/claude-sonnet-4".to_string()),
                effort: None,
                mode: None,
                features: None,
                sandbox: None,
            },
            Record::Message {
                id: RecordId("r2".to_string()),
                role: Role::User,
                content: "Add structured change receipts to ka CLI".to_string(),
                calls: vec![],
                results: vec![],
                thinking: None,
                images: vec![],
            },
            Record::Message {
                id: RecordId("r3".to_string()),
                role: Role::Assistant,
                content: String::new(),
                calls: vec![
                    StoredCall {
                        id: "c1".to_string(),
                        tool: "edit".to_string(),
                        arguments: serde_json::json!({"path": "src/main.rs"}),
                    },
                    StoredCall {
                        id: "c2".to_string(),
                        tool: "write".to_string(),
                        arguments: serde_json::json!({"path": "src/receipt.rs"}),
                    },
                ],
                results: vec![],
                thinking: None,
                images: vec![],
            },
            Record::Message {
                id: RecordId("r4".to_string()),
                role: Role::Tool,
                content: String::new(),
                calls: vec![],
                results: vec![
                    StoredResult {
                        call_id: "c1".to_string(),
                        content: "ok".to_string(),
                        is_error: false,
                        images: vec![],
                    },
                    StoredResult {
                        call_id: "c2".to_string(),
                        content: "ok".to_string(),
                        is_error: false,
                        images: vec![],
                    },
                ],
                thinking: None,
                images: vec![],
            },
            Record::Message {
                id: RecordId("r5".to_string()),
                role: Role::Assistant,
                content: String::new(),
                calls: vec![StoredCall {
                    id: "c3".to_string(),
                    tool: "bash".to_string(),
                    arguments: serde_json::json!({"command": "cargo test -p ka-harness"}),
                }],
                results: vec![],
                thinking: None,
                images: vec![],
            },
            Record::Message {
                id: RecordId("r6".to_string()),
                role: Role::Tool,
                content: String::new(),
                calls: vec![],
                results: vec![StoredResult {
                    call_id: "c3".to_string(),
                    content: "test result: ok".to_string(),
                    is_error: false,
                    images: vec![],
                }],
                thinking: None,
                images: vec![],
            },
            Record::Custom {
                id: RecordId("r7".to_string()),
                ns: "x.ka.verify_run".to_string(),
                data: serde_json::json!({"command": "cargo clippy", "ok": true}),
            },
            Record::Usage {
                id: RecordId("r8".to_string()),
                cost: 0.042,
                input: 1200,
                output: 350,
                cache_read: 800,
                cache_write: 0,
            },
        ];

        if edit_after_test {
            records.push(Record::Message {
                id: RecordId("r9".to_string()),
                role: Role::Assistant,
                content: String::new(),
                calls: vec![StoredCall {
                    id: "c4".to_string(),
                    tool: "edit".to_string(),
                    arguments: serde_json::json!({"path": "src/main.rs"}),
                }],
                results: vec![],
                thinking: None,
                images: vec![],
            });
        }

        records
    }

    #[test]
    fn freshness_tracks_edits_after_last_verification() {
        let fresh = build_receipt(
            &sample_records(false),
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        assert_eq!(fresh.verifications.len(), 2);
        assert!(fresh.verifications.iter().all(|v| v.passed));
        assert!(fresh.verifications.iter().all(|v| v.fresh_after_last_edit));

        let stale = build_receipt(
            &sample_records(true),
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        assert_eq!(stale.verifications.len(), 2);
        assert!(stale.verifications.iter().all(|v| !v.fresh_after_last_edit));
    }

    #[test]
    fn digest_is_deterministic_and_sensitive_to_changes() {
        let records = sample_records(false);
        let r1 = build_receipt(&records, &GitDiffStats::default(), DIFF_BUDGET_LINES);
        let r2 = build_receipt(&records, &GitDiffStats::default(), DIFF_BUDGET_LINES);
        assert_eq!(r1.digest_sha256, r2.digest_sha256);
        assert_eq!(r1.digest_sha256.len(), 64);

        let mut git_stats = GitDiffStats::default();
        git_stats
            .numstat
            .insert("src/receipt.rs".to_string(), (120, 0));
        git_stats.diff_hash = Some("abc123".to_string());
        let r3 = build_receipt(&records, &git_stats, DIFF_BUDGET_LINES);
        assert_ne!(r1.digest_sha256, r3.digest_sha256);
    }

    #[test]
    fn markdown_is_concise_and_json_has_expected_schema() -> Result<(), serde_json::Error> {
        let receipt = build_receipt(
            &sample_records(false),
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        let md = format_markdown(&receipt);
        assert!(
            md.lines().count() <= 35,
            "markdown too long ({} lines):\n{md}",
            md.lines().count()
        );
        assert!(md.contains("Assisted-by: ka (anthropic/claude-sonnet-4)"));
        assert!(md.contains("Ka-Receipt: sha256:"));
        assert!(md.contains("| `cargo test -p ka-harness` | PASS | yes |"));

        let json_str = serde_json::to_string_pretty(&receipt)?;
        let parsed: serde_json::Value = serde_json::from_str(&json_str)?;
        assert_eq!(parsed["schema"], "ka.receipt/v1");
        assert_eq!(parsed["strand_id"], "strand-receipt-01");
        assert_eq!(parsed["usage"]["turns"], 1);
        Ok(())
    }

    #[test]
    fn verify_run_falls_back_to_legacy_passed_and_exit_code_fields() {
        let custom = |data: serde_json::Value| Record::Custom {
            id: RecordId("rv".to_string()),
            ns: "x.ka.verify_run".to_string(),
            data,
        };

        let legacy_passed = build_receipt(
            &[custom(
                serde_json::json!({"command": "make test", "passed": true}),
            )],
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        assert!(legacy_passed.verifications[0].passed);
        assert_eq!(legacy_passed.retries_and_errors, 0);

        let legacy_exit_ok = build_receipt(
            &[custom(
                serde_json::json!({"command": "make test", "exit_code": 0}),
            )],
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        assert!(legacy_exit_ok.verifications[0].passed);

        let legacy_exit_fail = build_receipt(
            &[custom(
                serde_json::json!({"command": "make test", "exit_code": 2}),
            )],
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        assert!(!legacy_exit_fail.verifications[0].passed);
        assert_eq!(legacy_exit_fail.retries_and_errors, 1);

        // No status field at all: fail closed as FAILED.
        let unknown = build_receipt(
            &[custom(serde_json::json!({"command": "make test"}))],
            &GitDiffStats::default(),
            DIFF_BUDGET_LINES,
        );
        assert!(!unknown.verifications[0].passed);
        assert_eq!(unknown.retries_and_errors, 1);
    }

    /// Producer/consumer pinning: the receipt must consume real
    /// `VerifyTracker::verify_run_record` output (which writes `ok`), not
    /// only hand-synthesized records.
    #[test]
    fn engine_verify_run_record_reads_as_pass_and_fail() {
        let mut tracker = ka_engine::verify::VerifyTracker::default();
        tracker.record_mutation();
        let pass_ev = tracker.record_verify(
            "cargo test -p ka-harness",
            true,
            1_765_000_000_000,
            "test result: ok. 18 passed; 0 failed",
        );
        let pass_record = tracker.verify_run_record(&pass_ev);
        let fail_ev = tracker.record_verify(
            "cargo test -p ka-harness",
            false,
            1_765_000_100_000,
            "test result: FAILED. 1 of 18 failed",
        );
        let fail_record = tracker.verify_run_record(&fail_ev);

        // The producer must keep writing the namespace the consumer matches.
        let Record::Custom { ns, .. } = &pass_record else {
            panic!("verify_run_record must produce a Custom record");
        };
        assert_eq!(ns, "x.ka.verify_run");

        let passing = build_receipt(&[pass_record], &GitDiffStats::default(), DIFF_BUDGET_LINES);
        assert_eq!(passing.verifications.len(), 1);
        let entry = &passing.verifications[0];
        assert_eq!(entry.command, "cargo test -p ka-harness");
        assert_eq!(entry.source, "verify_run");
        assert!(entry.passed, "producer `ok: true` must read as PASS");
        assert!(entry.fresh_after_last_edit);
        assert_eq!(passing.retries_and_errors, 0);

        let failing = build_receipt(&[fail_record], &GitDiffStats::default(), DIFF_BUDGET_LINES);
        assert_eq!(failing.verifications.len(), 1);
        assert!(
            !failing.verifications[0].passed,
            "producer `ok: false` must read as FAIL"
        );
        assert_eq!(failing.retries_and_errors, 1);
    }
}
