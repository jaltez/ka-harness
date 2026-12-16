//! `ka config schema` / `ka config print` / `ka config get` end to end
//! over the real binary: the schema round-trips from `Config::schema_json`,
//! documented tables parse and print back, strict-TOML errors fail loudly,
//! and the old `[roles.<name>]` spelling is rejected.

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
            std::env::temp_dir().join(format!("ka-config-cli-{}-{n}-{tag}", std::process::id()));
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

const OVERLAY: &str = r#"
[roles]
default = "vendor/default@high"
fast = "vendor/fast@low"
extra.review = "vendor/review@high"

[pokes]
max = 2

[delegate]
team_max = 4

[code]
timeout_ms = 5000
memory_mb = 8
interactive_asks = true

[spec]
contract = "task.toml"

[routing]
explore_effort = "low"
edit_effort = "medium"
debug_effort = "high"

[routing.escalate]
to = "vendor/big@high"
on = ["doom_loop", "verify_fail_streak:2"]
return_on = "turn_end"
max_escalations = 2

[prompt]
identity_inline = "Be terse."

[keybindings]
"session.new" = "ctrl+n"

[history]
persistence = "none"
max_bytes = 1048576

[[model_pins]]
path = "projects/ka/*"
model = "vendor/pin@high"

[telemetry]
otlp_endpoint = "http://127.0.0.1:4318/v1/traces"
otlp_headers = [["X-Trace", "abc"]]
file = "/tmp/ka-trace.jsonl"
service_name = "ka-ci"
include_content = false

[metrics]
local_log = false

[[external_agents]]
name = "claude"
command = "claude"
args = ["acp"]
timeout_secs = 60
description = "External ACP agent"
allow_permissions = false

[workspace]
extra_dirs = ["vendor"]

[worktree]
base_ref = "fresh"

[tools.ast]
binary = "ast-grep"

[shell]
persistent = true

[tui]
osc_resume = false
theme = "essence-light"

[context]
max_active_tokens = 180000
prewalk = true
cache_firewall = false

[snapshots]
mode = "git"

[verify]
require_fresh_pass = true
max_honesty_retries = 2
"#;

#[test]
fn config_schema_is_stable_json_and_overlay_roundtrips() {
    let fx = Fixture::new("schema");
    let out = fx.ka(&["config", "schema"]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let schema_text = stdout.trim_end();
    assert_eq!(
        schema_text,
        ka_engine::config::Config::schema_json().unwrap(),
        "`ka config schema` must print Config::schema_json() verbatim"
    );
    let schema: serde_json::Value = serde_json::from_str(schema_text).unwrap();
    let props = schema
        .get("properties")
        .and_then(serde_json::Value::as_object)
        .or_else(|| {
            schema
                .pointer("/$defs/Config/properties")
                .and_then(serde_json::Value::as_object)
        })
        .or_else(|| {
            schema
                .pointer("/definitions/Config/properties")
                .and_then(serde_json::Value::as_object)
        })
        .expect("Config schema properties");
    for table in [
        "roles",
        "pokes",
        "delegate",
        "code",
        "spec",
        "routing",
        "prompt",
        "keybindings",
        "history",
        "model_pins",
        "project_doc_fallback_filenames",
        "telemetry",
        "metrics",
        "external_agents",
        "workspace",
        "worktree",
        "tools",
        "shell",
        "tui",
        "context",
        "snapshots",
        "verify",
    ] {
        assert!(props.contains_key(table), "schema lost table {table:?}");
    }

    let overlay = fx.project.join("overlay.toml");
    std::fs::write(&overlay, OVERLAY).unwrap();
    let overlay_arg = overlay.to_str().unwrap();
    let printed = fx.ka(&["config", "print", "--config", overlay_arg]);
    assert!(
        printed.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&printed.stderr)
    );
    let text = String::from_utf8(printed.stdout).unwrap();
    let doc: toml::Value = toml::from_str(&text).unwrap();
    assert_eq!(
        doc["roles"]["extra"]["review"].as_str(),
        Some("vendor/review@high")
    );
    assert_eq!(doc["pokes"]["max"].as_integer(), Some(2));
    assert_eq!(doc["delegate"]["team_max"].as_integer(), Some(4));
    assert_eq!(doc["code"]["timeout_ms"].as_integer(), Some(5000));
    assert_eq!(doc["code"]["memory_mb"].as_integer(), Some(8));
    assert_eq!(doc["code"]["interactive_asks"].as_bool(), Some(true));
    assert_eq!(doc["spec"]["contract"].as_str(), Some("task.toml"));
    assert_eq!(doc["routing"]["explore_effort"].as_str(), Some("low"));
    assert_eq!(doc["routing"]["edit_effort"].as_str(), Some("medium"));
    assert_eq!(doc["routing"]["debug_effort"].as_str(), Some("high"));
    assert_eq!(
        doc["routing"]["escalate"]["to"].as_str(),
        Some("vendor/big@high")
    );
    assert_eq!(
        doc["routing"]["escalate"]["on"].as_array().map(|a| a.len()),
        Some(2)
    );
    assert_eq!(
        doc["routing"]["escalate"]["return_on"].as_str(),
        Some("turn_end")
    );
    assert_eq!(
        doc["routing"]["escalate"]["max_escalations"].as_integer(),
        Some(2)
    );
    assert_eq!(doc["prompt"]["identity_inline"].as_str(), Some("Be terse."));
    assert_eq!(doc["keybindings"]["session.new"].as_str(), Some("ctrl+n"));
    assert_eq!(doc["history"]["persistence"].as_str(), Some("none"));
    assert_eq!(doc["history"]["max_bytes"].as_integer(), Some(1048576));
    assert_eq!(doc["model_pins"][0]["path"].as_str(), Some("projects/ka/*"));
    assert_eq!(
        doc["model_pins"][0]["model"].as_str(),
        Some("vendor/pin@high")
    );
    assert_eq!(
        doc["telemetry"]["otlp_endpoint"].as_str(),
        Some("http://127.0.0.1:4318/v1/traces")
    );
    assert_eq!(doc["telemetry"]["service_name"].as_str(), Some("ka-ci"));
    assert_eq!(doc["telemetry"]["include_content"].as_bool(), Some(false));
    assert_eq!(doc["metrics"]["local_log"].as_bool(), Some(false));
    assert_eq!(doc["external_agents"][0]["name"].as_str(), Some("claude"));
    assert_eq!(
        doc["external_agents"][0]["args"]
            .as_array()
            .map(|a| a.len()),
        Some(1)
    );
    assert_eq!(
        doc["workspace"]["extra_dirs"].as_array().map(|a| a.len()),
        Some(1)
    );
    assert_eq!(doc["worktree"]["base_ref"].as_str(), Some("fresh"));
    assert_eq!(doc["tools"]["ast"]["binary"].as_str(), Some("ast-grep"));
    assert_eq!(doc["shell"]["persistent"].as_bool(), Some(true));
    assert_eq!(doc["tui"]["osc_resume"].as_bool(), Some(false));
    assert_eq!(
        doc["context"]["max_active_tokens"].as_integer(),
        Some(180000)
    );
    assert_eq!(doc["snapshots"]["mode"].as_str(), Some("git"));
    assert_eq!(doc["verify"]["require_fresh_pass"].as_bool(), Some(true));
    assert_eq!(doc["verify"]["max_honesty_retries"].as_integer(), Some(2));

    // The printed TOML is itself valid input to the strict parser.
    ka_engine::config::Config::parse_layer(&text, "config print").unwrap();

    // `ka config get` sees the same chain.
    let get = fx.ka(&[
        "config",
        "get",
        "routing.edit_effort",
        "--config",
        overlay_arg,
    ]);
    assert!(
        get.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&get.stderr)
    );
    assert_eq!(String::from_utf8(get.stdout).unwrap().trim(), "medium");
}

#[test]
fn config_cli_rejects_strict_toml_and_removed_role_shapes() {
    let fx = Fixture::new("reject");

    let old_roles = fx.project.join("old-roles.toml");
    std::fs::write(&old_roles, "[roles]\nreview = \"vendor/r@high\"\n").unwrap();
    let out = fx.ka(&["config", "print", "--config", old_roles.to_str().unwrap()]);
    assert!(!out.status.success(), "old [roles.<name>] must fail");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("review"), "error names the bad key: {err}");

    let bad_routing = fx.project.join("bad-routing.toml");
    std::fs::write(&bad_routing, "[routing.escalate]\nreturn_on = \"later\"\n").unwrap();
    let out = fx.ka(&["config", "print", "--config", bad_routing.to_str().unwrap()]);
    assert!(!out.status.success(), "invalid routing value must fail");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("return_on"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let unknown_key = fx.project.join("unknown-key.toml");
    std::fs::write(&unknown_key, "[telemetry]\nendpoint = \"http://x\"\n").unwrap();
    let out = fx.ka(&["config", "print", "--config", unknown_key.to_str().unwrap()]);
    assert!(!out.status.success(), "unknown key must fail");
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("endpoint"),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
