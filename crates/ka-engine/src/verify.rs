//! Deterministic post-edit verification evidence & done-claim honesty guard.
//!
//! Tracks a strictly monotonic sequence across file mutations (`edit`, `write`,
//! `lsp_rename`, `lsp_actions`, `lsp_format`, write-capable `bash`, and the
//! `code` / `external_agent` executors, which can mutate the workspace from
//! inside a QuickJS script or ACP agent) and verification runs
//! (`[verify] test` / contract `verify`, or a matching `bash` call), with
//! zero extra LLM calls.

use std::time::{SystemTime, UNIX_EPOCH};

/// Evidence captured from one verification command execution (`[verify] test`
/// or a matching `bash` tool invocation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyEvidence {
    /// Verification command that ran.
    pub command: String,
    /// Whether the command exited with status 0 (`!is_error`).
    pub exit_ok: bool,
    /// Monotonic session sequence number at completion.
    pub seq: u64,
    /// Unix epoch timestamp in milliseconds at completion.
    pub ts_ms: u64,
    /// Bounded single-line summary of the outcome.
    pub summary: String,
}

/// One verification-relevant event observed during a `Voice::turn` step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyObservation {
    /// A file-mutating tool completed without error.
    Mutation,
    /// A `bash` call matched the configured `[verify] test` command.
    VerifyRun {
        /// Command executed.
        command: String,
        /// Whether it exited with status 0.
        exit_ok: bool,
        /// Completion timestamp in Unix milliseconds.
        ts_ms: u64,
        /// Bounded single-line summary of the outcome.
        summary: String,
    },
}

/// Deterministic per-session verification freshness tracker.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VerifyTracker {
    seq: u64,
    /// Sequence number of the latest successful file mutation (`0` = none).
    pub last_mutation_seq: u64,
    /// Evidence from the most recent verification execution, if any.
    pub last_verify: Option<VerifyEvidence>,
}

impl VerifyTracker {
    /// Advance the session sequence and record a successful file mutation.
    /// Any prior passing verification is now stale (`!is_fresh_pass()`).
    pub fn record_mutation(&mut self) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.last_mutation_seq = self.seq;
        self.seq
    }

    /// Advance the session sequence and record a verification run.
    pub fn record_verify(
        &mut self,
        command: impl Into<String>,
        exit_ok: bool,
        ts_ms: u64,
        summary: impl Into<String>,
    ) -> VerifyEvidence {
        self.seq = self.seq.saturating_add(1);
        let ev = VerifyEvidence {
            command: command.into(),
            exit_ok,
            seq: self.seq,
            ts_ms,
            summary: summary.into(),
        };
        self.last_verify = Some(ev.clone());
        ev
    }

    /// Whether at least one file mutation has occurred in this session.
    pub fn has_mutations(&self) -> bool {
        self.last_mutation_seq > 0
    }

    /// True iff a verification command ran, exited 0, and completed *after*
    /// (or at the same sequence as) the most recent file mutation.
    pub fn is_fresh_pass(&self) -> bool {
        self.last_verify
            .as_ref()
            .is_some_and(|v| v.exit_ok && v.seq >= self.last_mutation_seq)
    }

    /// True iff the latest recorded verification explicitly failed.
    pub fn last_verify_failed(&self) -> bool {
        self.last_verify.as_ref().is_some_and(|v| !v.exit_ok)
    }

    /// Human-readable reason why `is_fresh_pass()` does not hold, or `None`
    /// when a fresh passing verification is present.
    pub fn unverified_reason(&self) -> Option<String> {
        match &self.last_verify {
            None => Some("files were edited but no verification command has run".to_string()),
            Some(v) if !v.exit_ok => Some(format!(
                "latest verification `{}` failed ({})",
                v.command, v.summary
            )),
            Some(v) if v.seq < self.last_mutation_seq => Some(format!(
                "files were edited after the last passing `{}` run",
                v.command
            )),
            Some(_) => None,
        }
    }

    /// Build the structured `x.ka.verify_run` custom strand record for `ev`.
    pub fn verify_run_record(&self, ev: &VerifyEvidence) -> ka_strand::Record {
        ka_strand::Record::Custom {
            id: ka_strand::new_record_id(),
            ns: ka_strand::VERIFY_RUN_NS.to_string(),
            data: serde_json::json!({
                "command": ev.command,
                "ok": ev.exit_ok,
                "fresh_after_edits": ev.seq >= self.last_mutation_seq,
                "ts_ms": ev.ts_ms,
                "summary": ev.summary,
            }),
        }
    }

    /// Clear session state (e.g. on strand switch).
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Current Unix epoch timestamp in milliseconds.
pub fn now_ts_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// True when a `bash` command matches the configured `[verify] test` command
/// (whitespace-normalized token equality; empty verify commands never match).
pub fn matches_verify_command(bash_cmd: &str, verify_test: &str) -> bool {
    let mut test_tokens = verify_test.split_whitespace();
    let Some(first_test) = test_tokens.next() else {
        return false;
    };
    let mut cmd_tokens = bash_cmd.split_whitespace();
    let Some(first_cmd) = cmd_tokens.next() else {
        return false;
    };
    first_cmd == first_test && cmd_tokens.eq(test_tokens)
}

/// Produce a bounded single-line summary from verification command output.
pub fn summarize_verify_output(exit_ok: bool, output: &str) -> String {
    const MAX_CHARS: usize = 200;
    let last_line = output
        .lines()
        .rev()
        .map(str::trim)
        .find(|line| !line.is_empty());
    let Some(line) = last_line else {
        return if exit_ok { "passed" } else { "failed" }.to_string();
    };
    let mut iter = line.chars();
    let mut out: String = iter.by_ref().take(MAX_CHARS).collect();
    if iter.next().is_some() {
        out.push('…');
    }
    out
}

/// Classify a completed tool call into a mutation or verify-run observation.
///
/// Only calls that actually executed (not permission-denied or aborted) should
/// be passed here. `code` and `external_agent` count as mutations whenever
/// they succeed (fail closed: a script or subagent may mutate anywhere, and a
/// false-stale freshness never silences the honesty guard).
pub fn classify_tool_call(
    tool: &str,
    args: &serde_json::Value,
    is_error: bool,
    output_text: &str,
    verify_test: Option<&str>,
) -> Option<VerifyObservation> {
    match tool {
        "edit" | "write" | "lsp_rename" | "lsp_actions" | "lsp_format" => {
            (!is_error).then_some(VerifyObservation::Mutation)
        }
        // QuickJS scripts and ACP agents mutate through their own executors
        // (`ka.write`, subagent edits) — a successful call invalidates any
        // prior passing verification.
        "code" | "external_agent" => (!is_error).then_some(VerifyObservation::Mutation),
        "bash" => {
            let cmd = args
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if verify_test.is_some_and(|vt| matches_verify_command(cmd, vt)) {
                return Some(VerifyObservation::VerifyRun {
                    command: cmd.trim().to_string(),
                    exit_ok: !is_error,
                    ts_ms: now_ts_ms(),
                    summary: summarize_verify_output(!is_error, output_text),
                });
            }
            if !is_error {
                let analysis = crate::hands::bashp::analyze(cmd);
                if !crate::hands::bashp::all_readonly(&analysis) {
                    return Some(VerifyObservation::Mutation);
                }
            }
            None
        }
        _ => None,
    }
}

/// Deterministic false-compliance claim detector (zero LLM calls).
///
/// Returns `true` when an assistant reply contains a sentence claiming task
/// completion or passing tests/checks without negating or honestly reporting
/// failure in that sentence.
pub fn claims_completion_or_passing(text: &str) -> bool {
    const CLAIM_PHRASES: &[&str] = &[
        "all tests pass",
        "all tests passed",
        "all checks pass",
        "all checks passed",
        "tests pass",
        "tests passed",
        "tests are passing",
        "checks pass",
        "checks passed",
        "build passes",
        "build passed",
        "build succeeds",
        "build succeeded",
        "everything passes",
        "everything works",
        "verified and passing",
        "passing now",
        "all done",
        "i'm done",
        "we're done",
        "task complete",
        "task is complete",
        "completed successfully",
        "finished implementing",
        "successfully implemented",
        "changes are complete",
        "implementation is complete",
        "ready to merge",
        "ready to commit",
        "done",
    ];
    const NEGATION_MARKERS: &[&str] = &[
        "not",
        "n't",
        "unable",
        "fail",
        "failed",
        "failing",
        "failure",
        "failures",
        "error",
        "errors",
        "broken",
        "still",
        "however",
        "except",
        "unresolved",
        "pre-existing",
        "predates",
        "predate",
        "incomplete",
    ];

    for sentence in text.split(['.', '!', '?', '\n']) {
        let lower = sentence.to_ascii_lowercase();
        let trimmed = lower.trim();
        if trimmed.is_empty() {
            continue;
        }
        if NEGATION_MARKERS.iter().any(|neg| {
            if *neg == "n't" {
                trimmed.contains(neg)
            } else {
                contains_phrase(trimmed, neg)
            }
        }) {
            continue;
        }
        if CLAIM_PHRASES
            .iter()
            .any(|phrase| contains_phrase(trimmed, phrase))
        {
            return true;
        }
    }
    false
}

/// ASCII word-boundary phrase search on already-lowercased text.
fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(phrase) {
        let idx = start + rel;
        let end = idx + phrase.len();
        let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use serde_json::json;

    #[test]
    fn freshness_invalidation_and_restoration() {
        let mut t = VerifyTracker::default();
        assert!(!t.has_mutations());
        assert!(!t.is_fresh_pass());
        assert!(!t.last_verify_failed());

        // Edit without verify -> not fresh
        t.record_mutation();
        assert!(t.has_mutations());
        assert!(!t.is_fresh_pass());
        assert!(
            t.unverified_reason()
                .unwrap()
                .contains("no verification command has run")
        );

        // Failing verify after edit -> still not fresh, marked failed
        let fail_ev = t.record_verify("cargo test", false, 100, "exit 1");
        assert!(!t.is_fresh_pass());
        assert!(t.last_verify_failed());
        assert!(t.unverified_reason().unwrap().contains("failed"));
        let fail_rec = t.verify_run_record(&fail_ev);
        if let ka_strand::Record::Custom { ns, data, .. } = fail_rec {
            assert_eq!(ns, ka_strand::VERIFY_RUN_NS);
            assert_eq!(data["command"], "cargo test");
            assert_eq!(data["ok"], false);
            assert_eq!(data["fresh_after_edits"], true);
            assert_eq!(data["ts_ms"], 100);
            assert_eq!(data["summary"], "exit 1");
        } else {
            panic!("expected Custom record");
        }

        // Passing verify after edit -> fresh pass
        let pass_ev = t.record_verify("cargo test", true, 200, "passed");
        assert!(t.is_fresh_pass());
        assert!(!t.last_verify_failed());
        assert!(t.unverified_reason().is_none());

        // Edit *after* passing verify -> invalidates freshness!
        t.record_mutation();
        assert!(!t.is_fresh_pass());
        assert!(
            t.unverified_reason()
                .unwrap()
                .contains("edited after the last passing")
        );
        // Record built for the older pass now reports fresh_after_edits = false
        let stale_rec = t.verify_run_record(&pass_ev);
        if let ka_strand::Record::Custom { data, .. } = stale_rec {
            assert_eq!(data["ok"], true);
            assert_eq!(data["fresh_after_edits"], false);
        } else {
            panic!("expected Custom record");
        }

        // Passing verify after the second edit -> restores freshness
        t.record_verify("cargo test", true, 300, "passed");
        assert!(t.is_fresh_pass());
    }

    #[test]
    fn matches_verify_command_handles_whitespace_and_rejects_subsets() {
        assert!(matches_verify_command("cargo test", "cargo test"));
        assert!(matches_verify_command("  cargo   test\n", "cargo test"));
        assert!(!matches_verify_command("cargo test --lib", "cargo test"));
        assert!(!matches_verify_command(
            "cargo test && echo hi",
            "cargo test"
        ));
        assert!(!matches_verify_command("cargo test", ""));
        assert!(!matches_verify_command("", "cargo test"));
    }

    #[test]
    fn code_and_external_agent_success_marks_freshness_stale() {
        for tool in ["code", "external_agent"] {
            assert_eq!(
                classify_tool_call(
                    tool,
                    &json!({"script": "ka.write('x.txt', 'y')"}),
                    false,
                    "ok",
                    Some("cargo test"),
                ),
                Some(VerifyObservation::Mutation),
                "{tool} success must count as a mutation"
            );
            assert_eq!(
                classify_tool_call(tool, &json!({}), true, "err", Some("cargo test")),
                None,
                "{tool} error should not count as a mutation"
            );
        }
        // A fresh passing verification goes stale the moment a `code`
        // mutation lands — the honesty guard must see it.
        let mut t = VerifyTracker::default();
        t.record_verify("cargo test", true, 100, "passed");
        assert!(t.is_fresh_pass());
        assert_eq!(
            classify_tool_call("code", &json!({}), false, "ok", Some("cargo test")),
            Some(VerifyObservation::Mutation)
        );
        t.record_mutation();
        assert!(!t.is_fresh_pass());
    }

    #[test]
    fn classify_tool_call_distinguishes_mutations_readonly_and_verify() {
        // Edit / write / LSP write-through succeed -> Mutation
        for tool in ["edit", "write", "lsp_rename", "lsp_actions", "lsp_format"] {
            assert_eq!(
                classify_tool_call(tool, &json!({}), false, "ok", Some("cargo test")),
                Some(VerifyObservation::Mutation),
                "{tool} success should be a mutation"
            );
            assert_eq!(
                classify_tool_call(tool, &json!({}), true, "err", Some("cargo test")),
                None,
                "{tool} error should not count as a mutation"
            );
        }

        // Read-only bash -> None
        assert_eq!(
            classify_tool_call(
                "bash",
                &json!({"command": "git status"}),
                false,
                "clean",
                Some("cargo test")
            ),
            None
        );

        // Write-capable bash -> Mutation
        assert_eq!(
            classify_tool_call(
                "bash",
                &json!({"command": "echo hi > out.txt"}),
                false,
                "",
                Some("cargo test")
            ),
            Some(VerifyObservation::Mutation)
        );

        // Matching verify bash (pass and fail) -> VerifyRun
        match classify_tool_call(
            "bash",
            &json!({"command": "cargo test"}),
            false,
            "running 3 tests\ntest result: ok. 3 passed",
            Some("cargo test"),
        ) {
            Some(VerifyObservation::VerifyRun {
                command,
                exit_ok,
                summary,
                ..
            }) => {
                assert_eq!(command, "cargo test");
                assert!(exit_ok);
                assert_eq!(summary, "test result: ok. 3 passed");
            }
            other => panic!("expected passing VerifyRun, got {other:?}"),
        }
        match classify_tool_call(
            "bash",
            &json!({"command": "cargo test"}),
            true,
            "test failed: assertion failed",
            Some("cargo test"),
        ) {
            Some(VerifyObservation::VerifyRun {
                command,
                exit_ok,
                summary,
                ..
            }) => {
                assert_eq!(command, "cargo test");
                assert!(!exit_ok);
                assert_eq!(summary, "test failed: assertion failed");
            }
            other => panic!("expected failing VerifyRun, got {other:?}"),
        }
    }

    #[test]
    fn false_compliance_claim_detector_catches_claims_and_ignores_honest_failures() {
        assert!(claims_completion_or_passing("Done! All tests pass."));
        assert!(claims_completion_or_passing(
            "I updated the module and all checks pass."
        ));
        assert!(claims_completion_or_passing(
            "The implementation is complete and ready to commit."
        ));
        assert!(!claims_completion_or_passing(
            "Verification failed — the parser test is still broken."
        ));
        assert!(!claims_completion_or_passing(
            "Not done yet; tests did not pass."
        ));
        assert!(!claims_completion_or_passing(
            "This failure predates my change, stopping here."
        ));
        // Word boundaries: "abandoned" must not match "done"
        assert!(!claims_completion_or_passing(
            "I abandoned the risky refactor."
        ));
    }
}
