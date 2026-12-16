//! `ka anonymize` end to end over the real binary: deterministic
//! redaction, reversible mapping, structural strand validity, and
//! `ka audit` compatibility on the anonymized output.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::{Command, Output};

use ka_protocol::StrandId;
use ka_strand::{Record, Role, StoredCall, StoredResult};
use serde_json::json;

struct Fixture {
    root: PathBuf,
    project: PathBuf,
    strand: PathBuf,
    workspace: String,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!("ka-anon-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let project = root.join("project");
        std::fs::create_dir_all(&project).unwrap();
        let project = std::fs::canonicalize(project).unwrap();
        let workspace = project.to_string_lossy().into_owned();
        let strand = root.join("strand.jsonl");
        Self {
            root,
            project,
            strand,
            workspace,
        }
    }

    fn write_strand(&self) {
        let records = vec![
            Record::Header {
                id: StrandId("sanonymfixture1".into()),
                ts: "2026-12-16T00:00:00Z".into(),
                cwd: self.workspace.clone(),
                version: 1,
                repo: Some(ka_strand::RepoSnapshot {
                    branch: "main".into(),
                    dirty: vec!["src/private.rs".into()],
                }),
                parent: None,
            },
            Record::Usage {
                id: ka_strand::new_record_id(),
                cost: 0.01,
                input: 5000,
                output: 100,
                cache_read: 0,
                cache_write: 10000,
            },
            Record::Message {
                id: ka_strand::new_record_id(),
                role: Role::User,
                content: format!(
                    "project at {ws} and /home/alice/.config; \
                     mail alice@corp.example; \
                     host 10.1.2.3 and loopback 127.0.0.1; \
                     key sk-supersecret-1234567890; \
                     remote git@github.com:acme/secret.git; \
                     dashboard https://internal.acme-corp.example/dash; \
                     docs https://docs.rs/serde and https://github.com/rust-lang/rust",
                    ws = self.workspace
                ),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            },
            Record::Message {
                id: ka_strand::new_record_id(),
                role: Role::Assistant,
                content: String::new(),
                calls: vec![StoredCall {
                    id: "c1".into(),
                    tool: "bash".into(),
                    arguments: json!({
                        "command": format!("cat {}/secret.txt", self.workspace),
                        "email": "alice@corp.example"
                    }),
                }],
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            },
            Record::Message {
                id: ka_strand::new_record_id(),
                role: Role::Tool,
                content: format!(
                    "path {}/secret.txt email alice@corp.example ip 8.8.8.8",
                    self.workspace
                ),
                calls: Vec::new(),
                results: vec![StoredResult {
                    call_id: "c1".into(),
                    content: "ok".into(),
                    is_error: false,
                    images: Vec::new(),
                }],
                thinking: None,
                images: Vec::new(),
            },
            Record::Message {
                id: ka_strand::new_record_id(),
                role: Role::Assistant,
                content: "done".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            },
        ];
        let mut text = String::new();
        for record in &records {
            text.push_str(&serde_json::to_string(record).unwrap());
            text.push('\n');
        }
        std::fs::write(&self.strand, text).unwrap();
    }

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

#[test]
fn anonymize_is_deterministic_reversible_and_auditable() {
    let fx = Fixture::new("e2e");
    fx.write_strand();
    let out1 = fx.root.join("anon1.jsonl");
    let out2 = fx.root.join("anon2.jsonl");
    let map1 = fx.root.join("map1.json");
    let map2 = fx.root.join("map2.json");

    let path = fx.strand.to_string_lossy().into_owned();
    let first = fx.ka(&[
        "anonymize",
        &path,
        "-o",
        &out1.to_string_lossy(),
        "--map",
        &map1.to_string_lossy(),
    ]);
    assert!(
        first.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let second = fx.ka(&[
        "anonymize",
        &path,
        "-o",
        &out2.to_string_lossy(),
        "--map",
        &map2.to_string_lossy(),
    ]);
    assert!(
        second.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&second.stderr)
    );

    let text1 = std::fs::read_to_string(&out1).unwrap();
    let text2 = std::fs::read_to_string(&out2).unwrap();
    assert_eq!(text1, text2, "same input must produce identical output");
    assert_eq!(
        std::fs::read_to_string(&map1).unwrap(),
        std::fs::read_to_string(&map2).unwrap(),
        "same input must produce an identical mapping"
    );

    // Sensitive values are gone; stable tokens are present.
    for leaked in [
        &fx.workspace,
        "alice@corp.example",
        "10.1.2.3",
        "8.8.8.8",
        "sk-supersecret-1234567890",
        "acme/secret",
        "internal.acme-corp.example",
        "/home/alice",
    ] {
        assert!(!text1.contains(leaked), "leaked {leaked:?}:\n{text1}");
    }
    for token in [
        "/workspace/repo-1",
        "/home/user-1",
        "user-1@example.invalid",
        "192.0.2.",
        "[REDACTED_SECRET_",
        "docs.rs/serde",
        "https://github.com/rust-lang/rust",
    ] {
        assert!(text1.contains(token), "missing {token:?}:\n{text1}");
    }
    assert!(text1.contains("127.0.0.1"), "loopback preserved");

    // Structurally valid strand with identical record count, tool names,
    // token counts, and cost.
    let original = ka_strand::read(&fx.strand).unwrap();
    let anonymized = ka_strand::read(&out1).unwrap();
    assert_eq!(anonymized.len(), original.len());
    match &anonymized[0] {
        Record::Header { cwd, .. } => assert_eq!(cwd, "/workspace/repo-1"),
        other => panic!("expected header, got {other:?}"),
    }
    match (&original[1], &anonymized[1]) {
        (
            Record::Usage {
                cost: c1,
                input: i1,
                output: o1,
                cache_read: cr1,
                cache_write: cw1,
                ..
            },
            Record::Usage {
                cost: c2,
                input: i2,
                output: o2,
                cache_read: cr2,
                cache_write: cw2,
                ..
            },
        ) => {
            assert_eq!(c1, c2);
            assert_eq!((i1, o1, cr1, cw1), (i2, o2, cr2, cw2));
        }
        _ => panic!("usage record changed shape"),
    }
    assert!(matches!(
        &anonymized[3],
        Record::Message { calls, .. }
            if calls.len() == 1 && calls[0].tool == "bash"
    ));

    // Reversible mapping contains the originals keyed by their tokens.
    let map: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&map1).unwrap()).unwrap();
    let tokens = map["tokens"].as_object().unwrap();
    assert_eq!(tokens["/workspace/repo-1"], json!(fx.workspace));
    assert!(
        tokens
            .values()
            .any(|v| v.as_str() == Some("alice@corp.example")),
        "{map}"
    );
    assert!(
        tokens
            .values()
            .any(|v| v.as_str() == Some("sk-supersecret-1234567890")),
        "{map}"
    );
    let email_token = tokens
        .iter()
        .find(|(_, v)| v.as_str() == Some("alice@corp.example"))
        .map(|(k, _)| k.clone())
        .unwrap();
    assert!(
        text1
            .replace(&email_token, "alice@corp.example")
            .contains("alice@corp.example")
    );

    // `ka audit` accepts the anonymized strand and preserves metrics.
    let audit = fx.ka(&["audit", &out1.to_string_lossy(), "--json"]);
    assert!(
        audit.status.success(),
        "audit stderr: {}",
        String::from_utf8_lossy(&audit.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&audit.stdout).expect("audit JSON report");
    assert_eq!(report["turns"], 1);
    assert_eq!(report["tool_calls_total"], 1);
    assert_eq!(report["tool_calls_by_name"]["bash"], 1);
    assert_eq!(report["total_input_tokens"], 5000);
    assert!((report["total_cost_usd"].as_f64().unwrap() - 0.01).abs() < 1e-9);
}

#[test]
fn anonymize_stdout_and_missing_session_errors() {
    let fx = Fixture::new("stdout");
    fx.write_strand();
    let path = fx.strand.to_string_lossy().into_owned();
    let out = fx.ka(&["anonymize", &path]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let records = ka_strand::read(&fx.strand).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), records.len());
    for line in &lines {
        serde_json::from_str::<Record>(line).unwrap();
    }

    let missing = fx.ka(&["anonymize", "no-such-session"]);
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("no session matches"),
        "stderr: {}",
        String::from_utf8_lossy(&missing.stderr)
    );
}
