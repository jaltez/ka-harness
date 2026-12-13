//! `ka audit` end to end, over the real binary: `--json` exits 0 with
//! the documented report shape, the text card names the breakdown,
//! `--last N` folds the newest strands, and what cannot be audited
//! fails with a message.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::{Command, Output};

use ka_strand::{Record, Role, StoredCall, StoredResult, StrandFile};
use serde_json::json;

/// A throwaway project directory with its own strand store.
struct Fixture {
    root: PathBuf,
    project: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!("ka-audit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("project")).unwrap();
        std::fs::create_dir_all(root.join("data")).unwrap();
        // the child's cwd is what `current_dir()` reports there: pin
        // the same spelling, or it would look in another strand dir
        let project = std::fs::canonicalize(root.join("project")).unwrap();
        ka_strand::set_data_dir_for_tests(root.join("data"));
        Self { root, project }
    }

    /// Write one strand into the store (creation order = newest-last)
    /// and return its id.
    fn strand(&self, records: Vec<Record>) -> String {
        let mut strand = StrandFile::create(&self.project, None).unwrap();
        strand.append_all(records).unwrap();
        match strand.records().first() {
            Some(Record::Header { id, .. }) => id.0.clone(),
            _ => panic!("a fresh strand opens with a header"),
        }
    }

    /// Run `ka` inside the project, against this fixture's store.
    fn ka(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ka"))
            .args(args)
            .current_dir(&self.project)
            .env("KA_DATA_DIR", self.root.join("data"))
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        ka_strand::set_data_dir_override(None);
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn stdout(out: &Output) -> String {
    String::from_utf8(out.stdout.clone()).unwrap()
}

fn stderr(out: &Output) -> String {
    String::from_utf8(out.stderr.clone()).unwrap()
}

// ---- records, in the shape the engine writes them ----

fn usage(cost: f64, input: u64, output: u64, cache_read: u64, cache_write: u64) -> Record {
    Record::Usage {
        id: ka_strand::new_record_id(),
        cost,
        input,
        output,
        cache_read,
        cache_write,
    }
}

fn message(
    role: Role,
    content: &str,
    calls: Vec<StoredCall>,
    results: Vec<StoredResult>,
) -> Record {
    Record::Message {
        id: ka_strand::new_record_id(),
        role,
        content: content.into(),
        calls,
        results,
        thinking: None,
        images: Vec::new(),
    }
}

fn user(content: &str) -> Record {
    message(Role::User, content, Vec::new(), Vec::new())
}

fn assistant(content: &str, calls: Vec<StoredCall>) -> Record {
    message(Role::Assistant, content, calls, Vec::new())
}

fn tool(results: Vec<StoredResult>) -> Record {
    message(Role::Tool, "", Vec::new(), results)
}

fn call(id: &str, tool: &str, arguments: serde_json::Value) -> StoredCall {
    StoredCall {
        id: id.into(),
        tool: tool.into(),
        arguments,
    }
}

fn result(call_id: &str, content: &str) -> StoredResult {
    StoredResult {
        call_id: call_id.into(),
        content: content.into(),
        is_error: false,
        images: Vec::new(),
    }
}

/// Two turns, the engine's on-disk shape (usage ahead of each turn's
/// messages): one heavy bash step, then a single-reply turn.
fn rich() -> Vec<Record> {
    vec![
        usage(0.01, 5000, 100, 0, 10000),
        user("run the tests"),
        assistant(
            "",
            vec![call("c1", "bash", json!({"command": "cargo test"}))],
        ),
        tool(vec![result("c1", &"x".repeat(100_000))]),
        assistant("done", vec![]),
        usage(0.005, 200, 50, 15000, 0),
        user("thanks"),
        assistant("anytime", vec![]),
    ]
}

/// One turn, no tools.
fn short() -> Vec<Record> {
    vec![
        usage(0.5, 3000, 100, 1000, 0),
        user("c"),
        assistant(&"z".repeat(120), vec![]),
    ]
}

// ---- the contracts ----

/// Bare `ka audit --json`: exit 0, one flat object over the newest
/// strand with the documented fields.
#[test]
fn audit_json_emits_the_report_for_the_newest_strand() {
    let fx = Fixture::new("json");
    let id = fx.strand(rich());
    let out = fx.ka(&["audit", "--json"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let report: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["strand_id"], id);
    assert_eq!(report["turns"], 2);
    assert_eq!(report["assistant_steps"], 3);
    assert!((report["total_cost_usd"].as_f64().unwrap() - 0.015).abs() < 1e-9);
    assert_eq!(report["total_input_tokens"], 5200);
    assert_eq!(report["total_cache_read"], 15_000);
    assert_eq!(report["tool_calls_total"], 1);
    assert_eq!(report["tool_calls_by_name"]["bash"], 1);
    assert_eq!(report["tool_output_bytes"], 100_000);
    assert_eq!(report["top_bloated_tools"][0], json!(["bash", 100_000]));
    // 15,000 of 30,200 prompt tokens, rounded to two decimals
    assert_eq!(report["cache_hit_pct"], 49.67);
    // first sight = 150 output + 25,000 tool-output tok + 4 user tok,
    // so 5,046 of the 30,200 prompt tokens were billed again
    assert_eq!(report["est_scaffold_tax_pct"], 16.71);
    let flags = report["recommendations"].as_array().unwrap();
    assert_eq!(flags.len(), 1, "{report}");
    assert!(flags[0].as_str().unwrap().starts_with("bash put 100.0 kB"));
}

/// `ka audit <prefix>`: the text card for that strand.
#[test]
fn audit_by_session_prefix_prints_the_card() {
    let fx = Fixture::new("text");
    let id = fx.strand(rich());
    let out = fx.ka(&["audit", &id[..6]]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.starts_with(&format!("Harness Tax · {id}\n")), "{text}");
    for want in [
        "  turns        2 user turns · 3 assistant steps · 0 digests",
        "  cache hit    49.7% of the prompt read from cache",
        "  scaffold tax",
        "  top output   bash 100.0 kB",
        "  flags        · bash put 100.0 kB into context over 1 call — `[tools.bash]",
        "                 output_filter` (on by default) compacts passing commands;",
        "                 raw text stays on spill://",
    ] {
        assert!(text.contains(want), "card lacks {want:?}:\n{text}");
    }
    assert!(text.ends_with('\n'), "one line per println: {text:?}");
}

/// `--last N` folds the newest N strands: counts add, shares and flags
/// recompute, and the card names the fold.
#[test]
fn audit_last_folds_the_newest_strands() {
    let fx = Fixture::new("last");
    fx.strand(rich());
    fx.strand(short());

    let out = fx.ka(&["audit", "--last", "2", "--json"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let folded: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(folded["strands"], 2);
    assert_eq!(folded["turns"], 3);
    // 0.01 + 0.005 + 0.5
    let cost = folded["total_cost_usd"].as_f64().unwrap();
    assert!((cost - 0.515).abs() < 1e-9, "{cost}");
    // 30,200 + 4,000 prompt tokens: 5,200 + 3,000 uncached, 16,000 cache reads
    assert_eq!(folded["total_input_tokens"], 8200);
    assert_eq!(folded["total_cache_read"], 16_000);
    assert_eq!(folded["tool_output_bytes"], 100_000);
    assert!(folded.get("strand_id").is_none(), "{folded}");

    // N = 1 keeps only the newest strand
    let out = fx.ka(&["audit", "--last", "1", "--json"]);
    let newest: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(newest["strands"], 1);
    assert_eq!(newest["turns"], 1);
    assert_eq!(newest["tool_output_bytes"], 0);

    // the card leads with the fold
    let out = fx.ka(&["audit", "--last", "2"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(text.starts_with("Harness Tax · 2 strands\n"), "{text}");
    assert!(text.contains("  turns        3 user turns"), "{text}");
}

/// What cannot be audited fails with a message, never an empty report.
#[test]
fn audit_rejects_what_it_cannot_audit() {
    let fx = Fixture::new("reject");

    let out = fx.ka(&["audit"]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("no sessions to audit"), "{out:?}");

    fx.strand(rich());
    let out = fx.ka(&["audit", "zzzz-not-a-session"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("no session matches 'zzzz-not-a-session'"),
        "{out:?}"
    );

    let out = fx.ka(&["audit", "--last", "0"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("--last needs at least 1 session"),
        "{out:?}"
    );

    // a session next to --last is a usage error before anything runs
    let out = fx.ka(&["audit", "zzzz", "--last", "2"]);
    assert!(!out.status.success());
    assert!(stdout(&out).is_empty(), "{out:?}");
}
