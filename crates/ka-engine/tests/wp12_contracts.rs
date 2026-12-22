//! WP-12 contracts: multi-root workspace (`[workspace] extra_dirs` /
//! `--add-dir`) across read/edit/write/glob/grep/code_map, config shape.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ka_dialect::dialects::Catalog;
use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};
use ka_engine::config::Config;
use ka_engine::hands::{
    Clearance, Hand, HandContext, Ledger, Spill, edit::EditHand, glob::GlobHand, grep::GrepHand,
    map::CodeMapHand, read::ReadHand, write::WriteHand,
};
use ka_engine::voice::{GuardRuntime, Voice};
use ka_protocol::Mode;
use ka_protocol::{Command, Event};
use serde_json::json;

fn ctx(cwd: &Path, extra_dirs: Vec<PathBuf>) -> HandContext {
    HandContext {
        extra_dirs,
        cwd: cwd.to_path_buf(),
        ledger: Arc::new(parking_lot::Mutex::new(Ledger::default())),
        spill: Arc::new(Spill::new()),
        snapshots: Arc::new(parking_lot::Mutex::new(
            ka_engine::hands::snapshots::Snapshots::inert(),
        )),
        jobs: Arc::new(ka_engine::hands::jobs::JobTable::new()),
        bash_background_ms: 0,
        bash_output_filter: true,
        max_image_mb: 5,
        web_allow_private: false,
        sandbox: ka_sandbox::Policy::Off,
        shell_env: Default::default(),
    }
}

#[tokio::test]
async fn extra_dirs_are_authorized_roots_across_read_write_edit_glob_grep_code_map() {
    let root = std::env::temp_dir().join(format!("ka-wp12-multiroot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let cwd = root.join("main");
    let extra = root.join("extra");
    std::fs::create_dir_all(cwd.join("src")).unwrap();
    std::fs::create_dir_all(&extra).unwrap();
    std::fs::write(cwd.join("src/main.rs"), "fn main() {}\n").unwrap();
    let extra_file = extra.join("extra.rs");
    std::fs::write(&extra_file, "pub fn extra_symbol() {}\n").unwrap();

    let ctx = ctx(&cwd, vec![extra.clone()]);
    assert!(ctx.path_in_workspace(&extra_file));
    assert!(!ctx.path_in_workspace(&root.join("outside.txt")));

    // read / write / edit on an absolute path inside extra_dirs.
    let read = ReadHand.execute(&json!({"path": extra_file}), &ctx).await;
    assert!(!read.is_error, "{}", read.content);
    assert!(read.content.contains("extra_symbol"), "{}", read.content);

    let new_file = extra.join("more.txt");
    let write = WriteHand
        .execute(&json!({"path": new_file, "content": "old value\n"}), &ctx)
        .await;
    assert!(!write.is_error, "{}", write.content);
    assert_eq!(std::fs::read_to_string(&new_file).unwrap(), "old value\n");
    let edit = EditHand
        .execute(
            &json!({"path": new_file, "old": "old value", "new": "new value"}),
            &ctx,
        )
        .await;
    assert!(!edit.is_error, "{}", edit.content);
    assert_eq!(std::fs::read_to_string(&new_file).unwrap(), "new value\n");

    // glob searches cwd + extra_dirs when `path` is omitted.
    let glob = GlobHand.execute(&json!({"pattern": "**/*.rs"}), &ctx).await;
    assert!(!glob.is_error, "{}", glob.content);
    assert!(glob.content.contains("src/main.rs"), "{}", glob.content);
    assert!(glob.content.contains("extra.rs"), "{}", glob.content);

    // grep searches cwd + extra_dirs when `path` is omitted.
    let grep = GrepHand
        .execute(&json!({"pattern": "extra_symbol"}), &ctx)
        .await;
    assert!(!grep.is_error, "{}", grep.content);
    assert!(grep.content.contains("extra.rs:1:"), "{}", grep.content);
    assert!(grep.content.contains("extra_symbol"), "{}", grep.content);

    // code_map scans cwd + extra_dirs when `path` is omitted.
    let map = CodeMapHand::new().execute(&json!({}), &ctx).await;
    assert!(!map.is_error, "{}", map.content);
    assert!(map.content.contains("extra.rs"), "{}", map.content);
    assert!(map.content.contains("extra_symbol"), "{}", map.content);
    let map_symbol = CodeMapHand::new()
        .execute(&json!({"symbol": "extra_symbol"}), &ctx)
        .await;
    assert!(!map_symbol.is_error, "{}", map_symbol.content);
    assert!(
        map_symbol.content.contains("extra.rs"),
        "{}",
        map_symbol.content
    );

    // Explicit path scopes the search to that root only.
    let scoped = GlobHand
        .execute(&json!({"pattern": "**/*.rs", "path": cwd}), &ctx)
        .await;
    assert!(!scoped.is_error, "{}", scoped.content);
    assert!(scoped.content.contains("src/main.rs"), "{}", scoped.content);
    assert!(!scoped.content.contains("extra.rs"), "{}", scoped.content);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn workspace_config_parses_overlays_and_resolves_extra_dirs() {
    let base = std::env::temp_dir().join(format!("ka-wp12-cfg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir = base.join("one");
    std::fs::create_dir_all(&dir).unwrap();
    let extra_rel = "one";

    let cfg = Config::parse_layer(
        format!("[workspace]\nextra_dirs = [\"{extra_rel}\"]\n").as_str(),
        "user",
    )
    .unwrap();
    assert_eq!(cfg.workspace.extra_dirs, vec![extra_rel.to_string()]);
    let resolved = cfg.effective_workspace_extra_dirs(&base);
    assert_eq!(resolved, vec![std::fs::canonicalize(&dir).unwrap()]);

    // Overlay merges specific-first with dedupe.
    let mut merged = cfg;
    merged.overlay(
        Config::parse_layer("[workspace]\nextra_dirs = [\"two\", \"one\"]\n", "project").unwrap(),
    );
    assert_eq!(merged.workspace.extra_dirs, vec!["two", "one"]);

    // Unknown keys in [workspace] hard-error.
    assert!(Config::parse_layer("[workspace]\nextra = []\n", "u").is_err());
    // Schema carries the documented key.
    let schema = Config::schema_json().unwrap();
    assert!(schema.contains("\"workspace\""), "{schema}");
    assert!(schema.contains("\"extra_dirs\""), "{schema}");

    let _ = std::fs::remove_dir_all(&base);
}

struct Scripted {
    calls: parking_lot::Mutex<VecDeque<(&'static str, serde_json::Value)>>,
}

impl Speaker for Scripted {
    fn speak<'a>(
        &'a self,
        _req: SpeakRequest,
        out: tokio::sync::mpsc::Sender<StreamEvent>,
    ) -> SpeakFuture<'a> {
        Box::pin(async move {
            let next = self.calls.lock().pop_front();
            if let Some((tool, args)) = next {
                out.send(StreamEvent::Call(ToolCall {
                    id: "c1".into(),
                    tool: tool.into(),
                    arguments: args,
                }))
                .await
                .ok();
            } else {
                out.send(StreamEvent::Text("done".into())).await.ok();
            }
            out.send(StreamEvent::Finished {
                stop: ka_protocol::Stop::Done,
                usage: ka_protocol::Usage {
                    input: 1,
                    output: 1,
                    ..Default::default()
                },
            })
            .await
            .ok();
        })
    }
}

async fn run_turn(voice: &mut Voice, prompt: &str) -> Vec<Event> {
    voice.snapshot_sink().lock().set_strand("wp12-test");
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<Command>(16);
    let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel::<Event>(256);
    let mut steers = Vec::new();
    let mut queue = VecDeque::new();
    let mut guards = GuardRuntime::default();
    let fut = voice.turn(
        "test/m",
        prompt.to_string(),
        &mut cmd_rx,
        &evt_tx,
        &mut steers,
        &mut queue,
        &mut guards,
        None,
        Vec::new(),
    );
    tokio::pin!(fut);
    let mut events = Vec::new();
    loop {
        tokio::select! {
            biased;
            evt = evt_rx.recv() => match evt {
                Some(e) => {
                    if let Event::Ask { id, .. } = &e {
                        cmd_tx
                            .send(Command::Answer {
                                question: id.clone(),
                                choice: 0,
                                edited_args: None,
                            })
                            .await
                            .ok();
                    }
                    events.push(e);
                }
                None => break,
            },
            _ = &mut fut => {
                while let Ok(e) = evt_rx.try_recv() {
                    events.push(e);
                }
                break;
            }
        }
    }
    let _ = cmd_tx;
    events
}

fn catalog() -> Catalog {
    Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 1000000\n",
    )
    .unwrap()
}

fn git_ok(dir: &Path, args: &[&str]) {
    let out = std::process::Command::new("git")
        .args(args)
        .current_dir(dir)
        .env("GIT_AUTHOR_NAME", "ka")
        .env("GIT_AUTHOR_EMAIL", "ka@localhost")
        .env("GIT_COMMITTER_NAME", "ka")
        .env("GIT_COMMITTER_EMAIL", "ka@localhost")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test]
async fn worktree_enter_switches_session_cwd_and_exit_returns_to_repo_root() {
    let repo = std::env::temp_dir().join(format!("ka-wp12-wtvoice-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&repo);
    std::fs::create_dir_all(&repo).unwrap();
    git_ok(&repo, &["init", "-q", "-b", "main"]);
    std::fs::write(repo.join("README.md"), "hi\n").unwrap();
    git_ok(&repo, &["add", "."]);
    git_ok(&repo, &["commit", "-q", "-m", "init"]);

    let speaker = Arc::new(Scripted {
        calls: parking_lot::Mutex::new(VecDeque::from([
            ("worktree", json!({"action": "enter", "name": "sess"})),
            ("bash", json!({"command": "pwd"})),
            ("worktree", json!({"action": "exit"})),
            ("bash", json!({"command": "pwd"})),
        ])),
    });
    let mut voice = Voice::new(catalog(), repo.clone(), Mode::Allow, 10)
        .with_speaker(ka_dialect::Wire::OpenaiChat, speaker);
    let events = run_turn(&mut voice, "use a worktree").await;
    let outputs: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            Event::CallOutput {
                tool,
                excerpt,
                is_error,
                ..
            } if !*is_error => {
                if tool == "bash" {
                    Some(excerpt.as_str())
                } else {
                    None
                }
            }
            _ => None,
        })
        .collect();
    let wt = repo.join(".ka/worktrees/sess");
    assert!(!outputs.is_empty(), "events: {events:?}");
    assert!(
        outputs[0].contains(&wt.display().to_string()),
        "baseline bash after enter must run in the worktree: {}",
        outputs[0]
    );
    let last = outputs.last().copied().unwrap_or_default();
    assert!(
        last.contains(&repo.display().to_string()),
        "exit must return cwd to the repo root: {last}"
    );
    assert!(
        !last.contains(".ka/worktrees"),
        "post-exit cwd must not remain in the worktree: {last}"
    );
    assert!(!wt.exists(), "clean worktree is cleaned up on exit");
    let _ = std::fs::remove_dir_all(&repo);
}

#[tokio::test]
async fn worktree_transition_records_x_ka_worktree_marker_on_strand() {
    let repo = std::env::temp_dir().join(format!("ka-wp12-wtmark-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&repo);
    std::fs::create_dir_all(&repo).unwrap();
    git_ok(&repo, &["init", "-q", "-b", "main"]);
    std::fs::write(repo.join("README.md"), "hi\n").unwrap();
    git_ok(&repo, &["add", "."]);
    git_ok(&repo, &["commit", "-q", "-m", "init"]);
    let data = repo.join("data");
    ka_strand::set_data_dir_override(Some(data.clone()));

    let cfg = Config {
        cwd: Some(repo.to_string_lossy().into_owned()),
        model: Some("test/m".into()),
        mode: Some(Mode::Allow),
        ..Config::default()
    };
    let speaker = Arc::new(Scripted {
        calls: parking_lot::Mutex::new(VecDeque::from([(
            "worktree",
            json!({"action": "enter", "name": "marked"}),
        )])),
    });
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        speaker,
    );
    handle
        .commands
        .send(Command::Prompt {
            allowed_tools: None,
            model: None,
            text: "make a worktree".into(),
            schema: None,
            images: Vec::new(),
            skills: Vec::new(),
        })
        .await
        .unwrap();
    loop {
        match tokio::time::timeout(std::time::Duration::from_secs(15), handle.events.recv()).await {
            Ok(Some(Event::Idle)) => break,
            Ok(Some(_)) => continue,
            _ => panic!("engine ended before Idle"),
        }
    }
    drop(handle.commands);

    // The marker is persisted as an `x.ka.worktree` Custom record.
    let latest = ka_strand::latest(&repo).unwrap().expect("strand persisted");
    let records = ka_strand::read(&latest.path).unwrap();
    let marker = records
        .iter()
        .find_map(|r| match r {
            ka_strand::Record::Custom { ns, data, .. } if ns == "x.ka.worktree" => {
                Some(data.clone())
            }
            _ => None,
        })
        .expect("x.ka.worktree marker persisted");
    assert_eq!(marker["action"], "enter");
    assert_eq!(marker["name"], "marked");
    assert!(
        marker["path"]
            .as_str()
            .unwrap_or("")
            .contains(".ka/worktrees/marked")
    );
    assert!(repo.join(".ka/worktrees/marked").is_dir());

    ka_strand::set_data_dir_override(None);
    let _ = std::fs::remove_dir_all(&repo);
}

#[test]
fn registry_marks_new_hands_with_expected_clearances() {
    let reg = ka_engine::hands::registry();
    let def = |name: &str| {
        reg.iter()
            .find(|h| h.def().name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .def()
    };
    assert_eq!(def("ast_grep").clearance, Clearance::Read);
    assert!(def("ast_grep").read_only);
    assert_eq!(def("ast_edit").clearance, Clearance::Write);
    assert!(!def("ast_edit").read_only);
    let wt = reg
        .iter()
        .find(|h| h.def().name == "worktree")
        .expect("worktree registered");
    assert_eq!(
        wt.clearance_for(&json!({"action": "status"})),
        Clearance::Read
    );
    assert_eq!(
        wt.clearance_for(&json!({"action": "list"})),
        Clearance::Read
    );
    assert_eq!(
        wt.clearance_for(&json!({"action": "enter"})),
        Clearance::Exec
    );
    assert_eq!(
        wt.clearance_for(&json!({"action": "exit"})),
        Clearance::Exec
    );
}
