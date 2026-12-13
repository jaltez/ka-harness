//! Structured Change Receipts (`ka receipt`) — concise, deterministic,
//! AER-1-aligned verification bundles generated from a strand and its
//! workspace diff.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::process::Command as ProcessCommand;

use ka_strand::{Record, Role};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Schema identifier for serialized change receipts.
pub const RECEIPT_SCHEMA: &str = "ka.receipt/v1";

/// Review-size budget threshold (added + removed lines).
pub const DIFF_BUDGET_LINES: usize = 400;

/// Maximum intent length in characters.
const MAX_INTENT_CHARS: usize = 240;

/// Maximum file rows rendered in Markdown before summarizing the remainder.
const MAX_MD_FILES: usize = 12;

/// Per-file summary included in a [`ChangeReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeSummary {
    /// Relative or recorded file path.
    pub path: String,
    /// Operations observed on this file (`read`, `edit`, `write`, `git`, ...).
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
    /// True when `added + removed > DIFF_BUDGET_LINES`.
    pub over_budget: bool,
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
    /// Total cost in USD.
    pub cost_usd: f64,
    /// Total input tokens.
    pub input_tokens: u64,
    /// Total output tokens.
    pub output_tokens: u64,
    /// Total cache-read tokens.
    pub cache_read_tokens: u64,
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

/// Live git diff statistics collected best-effort from the workspace.
#[derive(Debug, Clone, Default)]
pub struct GitDiffStats {
    /// Per-path `(added, removed)` line counts from `git diff --numstat`.
    pub numstat: BTreeMap<String, (usize, usize)>,
    /// Optional SHA-256 hex of the raw numstat output for binding into the digest.
    pub diff_hash: Option<String>,
}

/// Collect best-effort git diff stats in `cwd`. Returns empty stats if `cwd` is
/// not a git repository or `git` is unavailable.
pub fn collect_git_diff_stats(cwd: &Path) -> GitDiffStats {
    let raw = run_git_numstat(cwd, &["diff", "--numstat", "HEAD"])
        .or_else(|| run_git_numstat(cwd, &["diff", "--numstat"]));
    let Some(text) = raw else {
        return GitDiffStats::default();
    };
    let mut numstat = BTreeMap::new();
    for line in text.lines() {
        let mut parts = line.split('\t');
        let Some(added_s) = parts.next() else {
            continue;
        };
        let Some(removed_s) = parts.next() else {
            continue;
        };
        let Some(path) = parts.next() else {
            continue;
        };
        // Binary files report `-` for added/removed; treat as 0.
        let added = added_s.parse::<usize>().unwrap_or(0);
        let removed = removed_s.parse::<usize>().unwrap_or(0);
        if !path.is_empty() {
            numstat.insert(path.to_string(), (added, removed));
        }
    }
    let diff_hash = if text.trim().is_empty() {
        None
    } else {
        Some(sha256_hex(text.as_bytes()))
    };
    GitDiffStats { numstat, diff_hash }
}

fn run_git_numstat(cwd: &Path, args: &[&str]) -> Option<String> {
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

/// Build a [`ChangeReceipt`] from strand records and optional workspace git diff stats.
pub fn build_receipt(records: &[Record], git_stats: &GitDiffStats) -> ChangeReceipt {
    let mut strand_id = String::new();
    let mut created_ts = String::new();
    let mut cwd = String::new();
    let mut branch: Option<String> = None;
    let mut models_used: Vec<String> = Vec::new();
    let mut intent = String::new();
    let mut usage = ReceiptUsage::default();
    let mut retries_and_errors: usize = 0;

    // path -> set of ops
    let mut file_ops: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    // call_id -> (command, seq)
    let mut pending_bash: HashMap<String, (String, usize)> = HashMap::new();
    // (command, passed, seq, source)
    let mut raw_verifications: Vec<(String, bool, usize, String)> = Vec::new();

    let mut seq: usize = 0;
    let mut last_edit_seq: Option<usize> = None;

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
                ..
            } => {
                usage.turns += 1;
                usage.cost_usd += *cost;
                usage.input_tokens += *input;
                usage.output_tokens += *output;
                usage.cache_read_tokens += *cache_read;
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
                                file_ops
                                    .entry(path)
                                    .or_default()
                                    .insert(normalize_op(tool).to_string());
                            }
                            last_edit_seq = Some(seq);
                        } else if tool == "read" {
                            if let Some(path) = extract_path(&call.arguments) {
                                file_ops.entry(path).or_default().insert("read".to_string());
                            }
                        } else if matches!(tool, "bash" | "shell")
                            && let Some(cmd) = extract_command(&call.arguments)
                            && is_verification_command(&cmd)
                        {
                            pending_bash.insert(call.id.clone(), (cmd, seq));
                        }
                    }
                }
                if *role == Role::Tool {
                    for res in results {
                        if res.is_error {
                            retries_and_errors += 1;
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
            Record::Custom { ns, data, .. } if ns == "x.ka.verify_run" => {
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

    // Merge git diff numstat into file_ops.
    for path in git_stats.numstat.keys() {
        file_ops
            .entry(path.clone())
            .or_default()
            .insert("git".to_string());
    }

    let mut files_touched = Vec::with_capacity(file_ops.len());
    let mut modified_files: usize = 0;
    let mut total_added: usize = 0;
    let mut total_removed: usize = 0;

    for (path, ops_set) in file_ops {
        let ops: Vec<String> = ops_set.into_iter().collect();
        let (added_lines, removed_lines) = match git_stats.numstat.get(&path) {
            Some(&(a, r)) => {
                total_added += a;
                total_removed += r;
                (Some(a), Some(r))
            }
            None => (None, None),
        };
        let is_modified = added_lines.is_some()
            || ops
                .iter()
                .any(|o| matches!(o.as_str(), "edit" | "write" | "delete" | "git"));
        if is_modified {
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
        over_budget: total_added.saturating_add(total_removed) > DIFF_BUDGET_LINES,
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
        " — **WARNING: over 400-line review budget**"
    } else {
        ""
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

    out.push_str(&format!(
        "**Stats:** {} turns · ${:.4} · {} in / {} out ({} cached) · {} errors/retries\n\n",
        receipt.usage.turns,
        receipt.usage.cost_usd,
        receipt.usage.input_tokens,
        receipt.usage.output_tokens,
        receipt.usage.cache_read_tokens,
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

fn is_edit_tool(tool: &str) -> bool {
    matches!(
        tool,
        "edit" | "write" | "patch" | "multi_edit" | "delete" | "apply_patch"
    )
}

fn normalize_op(tool: &str) -> &'static str {
    match tool {
        "write" => "write",
        "delete" => "delete",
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

#[derive(Serialize)]
struct CanonicalDigestPayload<'a> {
    schema: &'static str,
    strand_id: &'a str,
    intent: &'a str,
    files_touched: &'a [FileChangeSummary],
    verifications: &'a [VerificationEntry],
    git_diff_hash: Option<&'a str>,
}

fn compute_digest(
    strand_id: &str,
    intent: &str,
    files_touched: &[FileChangeSummary],
    verifications: &[VerificationEntry],
    git_diff_hash: Option<&str>,
) -> String {
    let payload = CanonicalDigestPayload {
        schema: RECEIPT_SCHEMA,
        strand_id,
        intent,
        files_touched,
        verifications,
        git_diff_hash,
    };
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    sha256_hex(&bytes)
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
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
        let fresh = build_receipt(&sample_records(false), &GitDiffStats::default());
        assert_eq!(fresh.verifications.len(), 2);
        assert!(fresh.verifications.iter().all(|v| v.passed));
        assert!(fresh.verifications.iter().all(|v| v.fresh_after_last_edit));

        let stale = build_receipt(&sample_records(true), &GitDiffStats::default());
        assert_eq!(stale.verifications.len(), 2);
        assert!(stale.verifications.iter().all(|v| !v.fresh_after_last_edit));
    }

    #[test]
    fn digest_is_deterministic_and_sensitive_to_changes() {
        let records = sample_records(false);
        let r1 = build_receipt(&records, &GitDiffStats::default());
        let r2 = build_receipt(&records, &GitDiffStats::default());
        assert_eq!(r1.digest_sha256, r2.digest_sha256);
        assert_eq!(r1.digest_sha256.len(), 64);

        let mut git_stats = GitDiffStats::default();
        git_stats
            .numstat
            .insert("src/receipt.rs".to_string(), (120, 0));
        git_stats.diff_hash = Some("abc123".to_string());
        let r3 = build_receipt(&records, &git_stats);
        assert_ne!(r1.digest_sha256, r3.digest_sha256);
    }

    #[test]
    fn markdown_is_concise_and_json_has_expected_schema() -> Result<(), serde_json::Error> {
        let receipt = build_receipt(&sample_records(false), &GitDiffStats::default());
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
        );
        assert!(legacy_passed.verifications[0].passed);
        assert_eq!(legacy_passed.retries_and_errors, 0);

        let legacy_exit_ok = build_receipt(
            &[custom(
                serde_json::json!({"command": "make test", "exit_code": 0}),
            )],
            &GitDiffStats::default(),
        );
        assert!(legacy_exit_ok.verifications[0].passed);

        let legacy_exit_fail = build_receipt(
            &[custom(
                serde_json::json!({"command": "make test", "exit_code": 2}),
            )],
            &GitDiffStats::default(),
        );
        assert!(!legacy_exit_fail.verifications[0].passed);
        assert_eq!(legacy_exit_fail.retries_and_errors, 1);

        // No status field at all: fail closed as FAILED.
        let unknown = build_receipt(
            &[custom(serde_json::json!({"command": "make test"}))],
            &GitDiffStats::default(),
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

        let passing = build_receipt(&[pass_record], &GitDiffStats::default());
        assert_eq!(passing.verifications.len(), 1);
        let entry = &passing.verifications[0];
        assert_eq!(entry.command, "cargo test -p ka-harness");
        assert_eq!(entry.source, "verify_run");
        assert!(entry.passed, "producer `ok: true` must read as PASS");
        assert!(entry.fresh_after_last_edit);
        assert_eq!(passing.retries_and_errors, 0);

        let failing = build_receipt(&[fail_record], &GitDiffStats::default());
        assert_eq!(failing.verifications.len(), 1);
        assert!(
            !failing.verifications[0].passed,
            "producer `ok: false` must read as FAIL"
        );
        assert_eq!(failing.retries_and_errors, 1);
    }
}
