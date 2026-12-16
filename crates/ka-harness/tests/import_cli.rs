//! `ka import claude|codex|gemini` end to end over the real binary:
//! `--dry-run` prints the converted `[[rules]]` and writes nothing,
//! `--project` lands a strict-valid layer, `cursor` explains why its
//! prose rules are not permissions, and unknown formats name the set.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

static TEMP_SEQ: AtomicU32 = AtomicU32::new(0);

struct Fixture {
    root: PathBuf,
    project: PathBuf,
    home: PathBuf,
    xdg_config: PathBuf,
    data: PathBuf,
}

impl Fixture {
    fn new(tag: &str) -> Self {
        let n = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("ka-import-cli-{}-{n}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let project = root.join("project");
        let home = root.join("home");
        let xdg_config = root.join("config");
        let data = root.join("data");
        for dir in [&project, &home, &xdg_config, &data] {
            std::fs::create_dir_all(dir).unwrap();
        }
        Self {
            root,
            project,
            home,
            xdg_config,
            data,
        }
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let path = self.project.join(name);
        std::fs::write(&path, content).unwrap();
        path
    }

    fn ka(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_ka"))
            .args(args)
            .current_dir(&self.project)
            .env("HOME", &self.home)
            .env("XDG_CONFIG_HOME", &self.xdg_config)
            .env("KA_DATA_DIR", &self.data)
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

#[test]
fn dry_run_converts_claude_codex_and_gemini_without_writing() {
    let fx = Fixture::new("dryrun");
    let claude = fx.write(
        "claude-settings.json",
        r#"{
          "permissions": {
            "allow": ["Bash(cargo test:*)", "Edit(src/**)"],
            "ask": ["Bash(git push:*)"],
            "deny": ["Read(./secrets/*)"]
          }
        }"#,
    );
    let codex = fx.write(
        "codex-config.toml",
        r#"
default_permissions = "work"
[permissions.work.filesystem]
"/repo/**" = "write"
"/repo/.env" = "deny"
"#,
    );
    let gemini = fx.write(
        "gemini-settings.json",
        r#"{
          "tools": {
            "allowed": ["run_shell_command(git)", "read_file"],
            "confirmationRequired": ["run_shell_command(npm publish)"],
            "exclude": ["write_file"]
          }
        }"#,
    );

    let cases: [(&str, &PathBuf, &[&str]); 3] = [
        (
            "claude",
            &claude,
            &[
                "read(./secrets/*) = \"deny\"",
                "bash(git push*) = \"ask\"",
                "bash(cargo test*) = \"allow\"",
                "edit(src/**) = \"allow\"",
            ],
        ),
        (
            "codex",
            &codex,
            &[
                "read(/repo/.env) = \"deny\"",
                "write(/repo/.env) = \"deny\"",
                "edit(/repo/**) = \"allow\"",
                "write(/repo/**) = \"allow\"",
            ],
        ),
        (
            "gemini",
            &gemini,
            &[
                "write = \"deny\"",
                "bash(npm publish*) = \"ask\"",
                "bash(git*) = \"allow\"",
                "read = \"allow\"",
            ],
        ),
    ];
    for (format, path, expected_rules) in cases {
        let out = fx.ka(&["import", format, path.to_str().unwrap(), "--dry-run"]);
        assert!(
            out.status.success(),
            "{format} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("converted rules"),
            "{format} must print the conversion: {stdout}"
        );
        for needle in expected_rules {
            assert!(
                stdout.contains(needle),
                "{format} stdout missing {needle:?}: {stdout}"
            );
        }
        assert!(
            stdout.contains("(dry run — nothing written)"),
            "{format} dry run must say nothing was written: {stdout}"
        );
        assert!(
            !fx.project.join(".ka/ka.toml").exists(),
            "{format} dry run wrote the project layer"
        );
        assert!(
            !fx.xdg_config.join("ka/ka.toml").exists(),
            "{format} dry run wrote the user layer"
        );
    }
}

#[test]
fn project_import_writes_strict_toml_and_unsupported_formats_explain() {
    let fx = Fixture::new("write");
    let claude = fx.write(
        "claude-settings.json",
        r#"{
          "permissions": {
            "allow": ["Bash(cargo test:*)"],
            "deny": ["Read(./secrets/*)"]
          }
        }"#,
    );
    let source_before = std::fs::read_to_string(&claude).unwrap();
    let out = fx.ka(&["import", "claude", claude.to_str().unwrap(), "--project"]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let target = fx.project.join(".ka/ka.toml");
    assert!(target.is_file(), "--project must write .ka/ka.toml");
    let text = std::fs::read_to_string(&target).unwrap();
    assert!(
        text.contains("# imported from claude code settings.json"),
        "{text}"
    );
    let layer = ka_engine::config::Config::parse_layer(&text, "import-test").unwrap();
    assert!(
        layer.rules.iter().any(|r| {
            r.tool == "bash"
                && r.pattern.as_deref() == Some("cargo test*")
                && r.verdict == ka_engine::config::Verdict::Allow
        }),
        "{:?}",
        layer.rules
    );
    assert_eq!(
        std::fs::read_to_string(&claude).unwrap(),
        source_before,
        "the source config is never modified"
    );

    // cursor rules are instructions, not permissions: fail with guidance.
    let cursor = fx.ka(&["import", "cursor", claude.to_str().unwrap(), "--dry-run"]);
    assert!(!cursor.status.success());
    let err = String::from_utf8_lossy(&cursor.stderr);
    assert!(err.contains("instructions"), "{err}");
    assert!(err.contains("AGENTS.md"), "{err}");
    assert!(err.contains("project_doc_fallback_filenames"), "{err}");
    assert!(err.contains(".ka/rules/*.md"), "{err}");

    // unknown formats name every supported one.
    let unknown = fx.ka(&["import", "windsurf", claude.to_str().unwrap(), "--dry-run"]);
    assert!(!unknown.status.success());
    let err = String::from_utf8_lossy(&unknown.stderr);
    for format in ["claude", "codex", "gemini", "cursor"] {
        assert!(
            err.contains(format),
            "unknown-format error names {format}: {err}"
        );
    }
}
