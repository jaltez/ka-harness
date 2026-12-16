//! WP-06 integration contracts: public tool-hand, hygiene, reader,
//! job, LSP, memory, verify and history surfaces exercised end to end.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;

use ka_dialect::Wire;
use ka_dialect::dialects::Catalog;
use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall, TurnMessage};
use ka_engine::hands::edit::EditHand;
use ka_engine::hands::fs_ops::{DeleteFileHand, MoveFileHand};
use ka_engine::hands::glob::GlobHand;
use ka_engine::hands::grep::GrepHand;
use ka_engine::hands::history::{HistoryHit, HistoryIndex};
use ka_engine::hands::jobs::{JobTable, JobsHand};
use ka_engine::hands::map::CodeMapHand;
use ka_engine::hands::memory::RememberHand;
use ka_engine::hands::read::ReadHand;
use ka_engine::hands::snapshots::Snapshots;
use ka_engine::hands::todo::TodoHand;
use ka_engine::hands::{
    BashHand, Clearance, Hand, HandContext, HandDef, Ledger, Spill, Tables, ToolOutput, pathfinder,
    registry_with_pathfinder, todo,
};
use ka_engine::voice::{GuardRuntime, Voice};
use ka_protocol::{Command, Event, Stop};

fn ctx_for(dir: &Path) -> HandContext {
    HandContext {
        extra_dirs: Vec::new(),
        cwd: dir.to_path_buf(),
        ledger: Arc::new(parking_lot::Mutex::new(Ledger::default())),
        spill: Arc::new(Spill::new()),
        snapshots: Arc::new(parking_lot::Mutex::new(Snapshots::inert())),
        jobs: Arc::new(JobTable::new()),
        bash_background_ms: 0,
        bash_output_filter: true,
        max_image_mb: 5,
        web_allow_private: false,
        sandbox: ka_sandbox::Policy::Off,
        shell_env: Default::default(),
    }
}

fn test_catalog() -> Catalog {
    Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 1000000\n",
    )
    .unwrap()
}

struct BigHand;

impl Hand for BigHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "mcp_call".to_string(),
            description: "test giant output hand".to_string(),
            parameters: json!({ "type": "object", "properties": {} }),
            clearance: Clearance::Read,
            read_only: true,
        }
    }

    fn execute<'a>(
        &'a self,
        _args: &'a serde_json::Value,
        _ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move { ToolOutput::ok(format!("HEAD-{}-TAIL", "x".repeat(100_000))) })
    }
}

struct CaptureSpeaker {
    step: AtomicUsize,
    seen: parking_lot::Mutex<Vec<Vec<TurnMessage>>>,
}

impl Speaker for CaptureSpeaker {
    fn speak<'a>(
        &'a self,
        req: SpeakRequest,
        out: tokio::sync::mpsc::Sender<StreamEvent>,
    ) -> SpeakFuture<'a> {
        self.seen.lock().push(req.messages);
        let n = self.step.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if n == 0 {
                let _ = out
                    .send(StreamEvent::Call(ToolCall {
                        id: "c1".into(),
                        tool: "mcp_call".into(),
                        arguments: json!({}),
                    }))
                    .await;
            } else {
                let _ = out.send(StreamEvent::Text("done".into())).await;
            }
            let _ = out
                .send(StreamEvent::Finished {
                    stop: Stop::Done,
                    usage: ka_protocol::Usage::default(),
                })
                .await;
        })
    }
}

async fn run_turn(voice: &mut Voice, prompt: &str) -> Vec<Event> {
    voice.snapshot_sink().lock().set_strand("wp06-integration");
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<Command>(16);
    let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel::<Event>(256);
    let mut steers = Vec::new();
    let mut queue = std::collections::VecDeque::new();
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
            evt = evt_rx.recv() => {
                if let Some(e) = evt {
                    events.push(e);
                }
            }
            _ = &mut fut => {
                while let Ok(e) = evt_rx.try_recv() {
                    events.push(e);
                }
                break;
            }
        }
    }
    drop(cmd_tx);
    events
}

#[tokio::test]
async fn voice_output_hygiene_spills_oversized_tool_result_end_to_end() {
    let dir = std::env::temp_dir().join(format!("ka-wp06-hygiene-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let speaker = Arc::new(CaptureSpeaker {
        step: AtomicUsize::new(0),
        seen: parking_lot::Mutex::new(Vec::new()),
    });
    let mut voice = Voice::new(test_catalog(), dir.clone(), ka_protocol::Mode::Allow, 5)
        .with_speaker(Wire::OpenaiChat, speaker.clone());
    voice.push_hand(Arc::new(BigHand));
    let events = run_turn(&mut voice, "call the big tool").await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, Event::CallOutput { spill: Some(_), .. })),
        "call output carries a spill pointer: {events:?}"
    );
    let seen = speaker.seen.lock();
    assert_eq!(seen.len(), 2, "two model rounds");
    let result = seen[1]
        .iter()
        .flat_map(|m| &m.results)
        .next()
        .expect("tool result in second request");
    assert!(result.content.contains("spill://"), "{}", result.content);
    assert!(result.content.len() < 100_000, "inline output is excerpted");
    assert!(result.content.contains("HEAD-"), "head kept");
    assert!(result.content.contains("TAIL"), "tail kept");
    let ptr = result
        .content
        .split("spill://")
        .nth(1)
        .and_then(|s| {
            s.split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
                .next()
        })
        .expect("spill pointer id");
    let file = ka_engine::hands::spills_root().join(ptr);
    let full = std::fs::read_to_string(&file).unwrap();
    assert!(full.starts_with("HEAD-") && full.ends_with("TAIL"));
    assert_eq!(full.len(), 100_000 + 10);
    let _ = std::fs::remove_file(&file);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn bash_background_wait_and_jobs_spill_pointer_contract() {
    let dir = std::env::temp_dir().join(format!("ka-wp06-bash-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ctx = ctx_for(&dir);
    let out = BashHand::default()
        .execute(
            &json!({"command": "echo bg-output; sleep 0.15", "background": true}),
            &ctx,
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    assert!(
        out.content.contains("backgrounded as job 1"),
        "{}",
        out.content
    );

    let jobs = JobsHand::new(ctx.jobs.clone());
    let listed = jobs.execute(&json!({"action": "list"}), &ctx).await;
    assert!(listed.content.contains("spill://"), "{}", listed.content);
    let waited = jobs
        .execute(
            &json!({"action": "wait", "id": 1, "timeout_ms": 5000}),
            &ctx,
        )
        .await;
    assert!(!waited.is_error, "{}", waited.content);
    assert!(
        waited.content.contains("job 1 exited 0"),
        "{}",
        waited.content
    );
    assert!(waited.content.contains("bg-output"), "{}", waited.content);

    let ansi = BashHand::default()
        .execute(
            &json!({"command": "printf '\\033[32mok\\033[0m\\nstep1\\rstep2\\n'"}),
            &ctx,
        )
        .await;
    assert!(!ansi.is_error, "{}", ansi.content);
    assert!(!ansi.content.contains('\x1b'));
    assert!(!ansi.content.contains('\r'));
    assert!(ansi.content.contains("ok") && ansi.content.contains("step2"));
    assert!(!ansi.content.lines().any(|l| l == "step1"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn edit_read_glob_grep_and_fs_ops_contract() {
    let dir = std::env::temp_dir().join(format!("ka-wp06-tools-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src/nested")).unwrap();
    std::fs::create_dir_all(dir.join(".hidden")).unwrap();
    std::fs::write(dir.join("src/a.rs"), "alpha\r\nbeta\r\n").unwrap();
    std::fs::write(dir.join("src/nested/b.rs"), "Needle Nested\n").unwrap();
    std::fs::write(dir.join(".hidden/h.txt"), "hidden needle\n").unwrap();
    std::fs::write(dir.join("data.csv"), "name,age\nAlice,30\n").unwrap();
    std::fs::write(dir.join(".kaignore"), "ignored.rs\n").unwrap();
    std::fs::write(dir.join("src/ignored.rs"), "needle ignored\n").unwrap();
    std::process::Command::new("git")
        .args(["init", "-q"])
        .current_dir(&dir)
        .output()
        .unwrap();
    let ctx = ctx_for(&dir);

    // read mints ledger, edit preserves CRLF even when old/new use LF
    let read = ReadHand.execute(&json!({"path": "src/a.rs"}), &ctx).await;
    assert!(!read.is_error, "{}", read.content);
    assert!(ctx.ledger.lock().is_tracked(&dir.join("src/a.rs")));
    let edit = EditHand
        .execute(
            &json!({"path": "src/a.rs", "old": "beta", "new": "BETA\ngamma"}),
            &ctx,
        )
        .await;
    assert!(!edit.is_error, "{}", edit.content);
    assert_eq!(
        std::fs::read_to_string(dir.join("src/a.rs")).unwrap(),
        "alpha\r\nBETA\r\ngamma\r\n"
    );

    // read rich formats + binary refusal
    let csv = ReadHand.execute(&json!({"path": "data.csv"}), &ctx).await;
    assert!(csv.content.contains("Alice") && csv.content.contains("2 rows total"));
    let bin_path = dir.join("blob.bin");
    std::fs::write(&bin_path, [0x7F, b'E', b'L', b'F', 0, 0, 0, 0]).unwrap();
    let bin = ReadHand.execute(&json!({"path": "blob.bin"}), &ctx).await;
    assert!(bin.is_error && bin.content.contains("binary"));
    assert!(!ctx.ledger.lock().is_tracked(&bin_path));

    // glob brace/hidden/kaignore; grep path glob + options
    let glob = GlobHand
        .execute(
            &json!({"pattern": "src/**/*.{rs,txt}", "include_hidden": true}),
            &ctx,
        )
        .await;
    assert!(glob.content.contains("src/a.rs"), "{}", glob.content);
    assert!(!glob.content.contains("ignored.rs"), "{}", glob.content);
    let glob_hidden = GlobHand
        .execute(
            &json!({"pattern": "**/*.txt", "include_hidden": true}),
            &ctx,
        )
        .await;
    assert!(glob_hidden.content.contains(".hidden/h.txt"));
    let grep = GrepHand
        .execute(
            &json!({
                "pattern": "needle",
                "glob": "src/**/*.rs",
                "case_insensitive": true,
                "context_lines": 0,
                "output_mode": "count"
            }),
            &ctx,
        )
        .await;
    assert!(
        grep.content.contains("src/nested/b.rs:1"),
        "{}",
        grep.content
    );
    assert!(!grep.content.contains("ignored.rs"), "{}", grep.content);
    let grep_hidden = GrepHand
        .execute(
            &json!({"pattern": "hidden needle", "include_hidden": true}),
            &ctx,
        )
        .await;
    assert!(
        grep_hidden.content.contains("h.txt"),
        "{}",
        grep_hidden.content
    );

    // dedicated delete_file / move_file hands
    let moved = MoveFileHand::new()
        .execute(&json!({"from": "src/a.rs", "to": "src/a2.rs"}), &ctx)
        .await;
    assert!(!moved.is_error, "{}", moved.content);
    assert!(dir.join("src/a2.rs").exists() && !dir.join("src/a.rs").exists());
    let deleted = DeleteFileHand
        .execute(&json!({"path": "src/a2.rs"}), &ctx)
        .await;
    assert!(!deleted.is_error, "{}", deleted.content);
    assert!(!dir.join("src/a2.rs").exists());
    let protected = DeleteFileHand
        .execute(&json!({"path": ".git/config"}), &ctx)
        .await;
    assert!(protected.is_error && protected.content.contains("protected"));
    let _ = std::fs::remove_dir_all(&dir);
}

struct FakeHistory;

impl HistoryIndex for FakeHistory {
    fn search(&self, _cwd: &Path, query: &str, limit: usize) -> Result<Vec<HistoryHit>, String> {
        Ok(vec![HistoryHit {
            session: "past-session".into(),
            ts: "2026-12-16".into(),
            role: "assistant".into(),
            snippet: format!("found {query}"),
        }]
        .into_iter()
        .take(limit)
        .collect())
    }
}

#[tokio::test]
async fn history_search_memory_verify_filters_and_todo_contract() {
    let dir = std::env::temp_dir().join(format!("ka-wp06-misc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ctx = ctx_for(&dir);

    let registry = registry_with_pathfinder(
        Arc::new(parking_lot::RwLock::new(
            pathfinder::PathfinderSource::default(),
        )),
        todo::slot(),
        Tables::new().with_history_index(Arc::new(FakeHistory)),
    );
    let history = registry
        .iter()
        .find(|h| h.def().name == "history_search")
        .expect("history_search registered with injected index");
    let out = history.execute(&json!({"query": "spill"}), &ctx).await;
    assert!(out.content.contains("past-session"), "{}", out.content);
    assert!(out.content.contains("found spill"), "{}", out.content);

    // memory remember / recall / forget
    let remembered = RememberHand
        .execute(&json!({"note": "prefer small diffs"}), &ctx)
        .await;
    assert!(!remembered.is_error, "{}", remembered.content);
    let recalled = RememberHand
        .execute(&json!({"action": "recall", "query": "small diffs"}), &ctx)
        .await;
    assert!(
        recalled.content.contains("prefer small diffs"),
        "{}",
        recalled.content
    );
    let forgot = RememberHand
        .execute(
            &json!({"action": "forget", "query": "prefer small diffs"}),
            &ctx,
        )
        .await;
    assert!(forgot.content.contains("forgot 1"), "{}", forgot.content);

    // verify matching accepts env/prefix extensions and multilingual claims
    assert!(ka_engine::verify::matches_verify_command(
        "RUST_LOG=info cargo test --workspace",
        "cargo test"
    ));
    assert!(!ka_engine::verify::matches_verify_command(
        "cargo test && rm x",
        "cargo test"
    ));
    assert!(ka_engine::verify::claims_completion_or_passing(
        "Todos los tests pasan y quedó verificado."
    ));
    assert_eq!(
        ka_engine::verify::classify_tool_call(
            "delete_file",
            &json!({"path": "x"}),
            false,
            "deleted",
            None
        ),
        Some(ka_engine::verify::VerifyObservation::Mutation)
    );

    // output filter profiles + && chain
    let mut raw = String::from("running 10 tests\n");
    for i in 0..40 {
        raw.push_str(&format!("✓ noise check {i}\n"));
    }
    raw.push_str("error: real failure kept\n");
    let comp = ka_engine::output_filter::compress("cd sub && tsc --noEmit", &raw)
        .expect("final command in simple && chain compresses");
    assert_eq!(comp.filter_name, "tsc_eslint_biome");
    assert!(
        comp.text.contains("error: real failure kept"),
        "{}",
        comp.text
    );

    // todo hand accepts in_progress / blocked alongside pending/done
    let slot = todo::slot();
    let hand = TodoHand::new(slot.clone());
    let out = hand
        .execute(
            &json!({"items": [
                {"text": "active", "state": "in_progress"},
                {"text": "blocked", "state": "blocked"},
                {"text": "done", "state": "done"}
            ]}),
            &ctx,
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    let held = slot.lock();
    assert_eq!(held[0].state, ka_protocol::TodoState::InProgress);
    assert_eq!(held[1].state, ka_protocol::TodoState::Blocked);
    drop(held);
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn lsp_hover_hand_and_crash_restart_contract() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("ka-wp06-lsp-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("x.rs");
    std::fs::write(&src, "fn main() {}\n").unwrap();
    let counter = dir.join("counter");
    let fake = dir.join("fake.py");
    let counter_lit = serde_json::to_string(&counter.to_string_lossy().to_string()).unwrap();
    let script = r#"import sys, json
counter = COUNTER
def read_msg():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1].strip())
    if length is None:
        return None
    return json.loads(sys.stdin.buffer.read(length))
def send(o):
    b = json.dumps(o).encode()
    sys.stdout.buffer.write(("Content-Length: %d\r\n\r\n" % len(b)).encode() + b)
    sys.stdout.buffer.flush()
try:
    c = int(open(counter).read())
except Exception:
    c = 0
c += 1
open(counter, "w").write(str(c))
while True:
    msg = read_msg()
    if msg is None:
        sys.exit(0)
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}})
        if c == 1:
            sys.exit(0)
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif method == "exit":
        sys.exit(0)
    elif method == "textDocument/hover":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"contents": {"kind": "markdown", "value": "HOVER-OK"}}})
    elif msg.get("id") is not None:
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
"#
    .replace("COUNTER", &counter_lit);
    std::fs::write(&fake, script).unwrap();
    let mut perms = std::fs::metadata(&fake).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&fake, perms).unwrap();
    let mgr = Arc::new(ka_engine::lsp::LspManager::new(
        &dir,
        &ka_engine::config::Lsp {
            enable: Some(true),
            commands: Some(
                [("rust".to_string(), format!("python3 {}", fake.display()))]
                    .into_iter()
                    .collect(),
            ),
            write_through: None,
        },
    ));
    mgr.start_all();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(6);
    let mut ready = false;
    while tokio::time::Instant::now() < deadline {
        let launches = std::fs::read_to_string(&counter)
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        if launches >= 2 && mgr.is_ready("rust") {
            ready = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(ready, "fake server restarted after first crash");
    let hands = ka_engine::hands::lsp_tools::hands(mgr.clone());
    let hand = hands
        .iter()
        .find(|h| h.def().name == "lsp")
        .expect("lsp hand registered");
    // resolve_position requires the symbol on the line; use "main"
    let out = hand
        .execute(
            &json!({"action": "hover", "file": "x.rs", "line": 1, "symbol": "main"}),
            &ctx_for(&dir),
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    assert!(out.content.contains("HOVER-OK"), "{}", out.content);
    mgr.close().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn code_map_respects_kaignore_and_skips_hidden() {
    let dir = std::env::temp_dir().join(format!("ka-wp06-map-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::create_dir_all(dir.join(".hidden")).unwrap();
    std::fs::write(dir.join("src/keep.rs"), "pub fn keep() {}\n").unwrap();
    std::fs::write(dir.join("src/ignored.rs"), "pub fn ignored() {}\n").unwrap();
    std::fs::write(dir.join(".hidden/hidden.rs"), "pub fn hidden() {}\n").unwrap();
    std::fs::write(dir.join(".kaignore"), "ignored.rs\n").unwrap();
    let ctx = ctx_for(&dir);
    let out = CodeMapHand::new().execute(&json!({}), &ctx).await;
    assert!(!out.is_error, "{}", out.content);
    assert!(out.content.contains("src/keep.rs"), "{}", out.content);
    assert!(!out.content.contains("ignored.rs"), "{}", out.content);
    assert!(!out.content.contains("hidden.rs"), "{}", out.content);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn output_hygiene_public_api_caps_and_cleans_up() {
    let spill = Spill::new();
    let mut out = ToolOutput::ok("z".repeat(80 * 1024));
    ka_engine::voice::apply_output_hygiene("web_fetch", &mut out, &spill);
    let ptr = out.spill.expect("oversized web output spills");
    assert!(out.content.contains(&ptr));
    let file = ka_engine::hands::spills_root().join(ptr.trim_start_matches("spill://"));
    assert_eq!(std::fs::read_to_string(&file).unwrap().len(), 80 * 1024);
    let _ = std::fs::remove_file(&file);
}
