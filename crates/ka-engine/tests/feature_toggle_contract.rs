//! Runtime feature-toggle contracts (`--disable`/`[features]`/`/features`
//! → `Command::SetFeature`/`SetSandbox`): disabling hides a capability
//! from the model's tool list AND rejects stray calls; enabling restores
//! it (spawning configured MCP servers when needed); every change lands
//! as a strand `Change` snapshot that resume restores. If one of these
//! breaks, a user-visible toggle broke — deliberate changes must update
//! this file and the docs together.

#![allow(clippy::unwrap_used, clippy::expect_used)]
use std::collections::VecDeque;
use std::time::Duration;

use ka_dialect::Catalog;
use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};
use ka_engine::trust;
use ka_protocol::{Command, Event};

fn test_catalog() -> ka_dialect::Catalog {
    Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 1000000\n",
    )
    .unwrap()
}

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ka-tgl-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A speaker that records every request's tool names and system prompt,
/// emits one scripted tool call per round (when the queue is non-empty —
/// tests can re-arm it), and otherwise replies with final text.
struct Rec {
    tool_names: parking_lot::Mutex<Vec<Vec<String>>>,
    systems: parking_lot::Mutex<Vec<String>>,
    calls: parking_lot::Mutex<VecDeque<(&'static str, serde_json::Value)>>,
}

impl Rec {
    fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            tool_names: parking_lot::Mutex::new(Vec::new()),
            systems: parking_lot::Mutex::new(Vec::new()),
            calls: parking_lot::Mutex::new(VecDeque::new()),
        })
    }

    fn arm(&self, calls: Vec<(&'static str, serde_json::Value)>) {
        *self.calls.lock() = calls.into();
    }
}

impl Speaker for Rec {
    fn speak<'a>(
        &'a self,
        req: SpeakRequest,
        out: tokio::sync::mpsc::Sender<StreamEvent>,
    ) -> SpeakFuture<'a> {
        Box::pin(async move {
            self.tool_names
                .lock()
                .push(req.tools.iter().map(|t| t.name.clone()).collect());
            self.systems.lock().push(req.system.clone());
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

/// Send a command and collect events until `done` matches, then drain
/// until the engine goes quiet (300 ms).
async fn settle(
    handle: &mut ka_engine::EngineHandle,
    cmd: Command,
    done: impl Fn(&Event) -> bool,
) -> Vec<Event> {
    handle.commands.send(cmd).await.expect("engine alive");
    let mut out = Vec::new();
    loop {
        match tokio::time::timeout(Duration::from_secs(15), handle.events.recv()).await {
            Ok(Some(e)) => {
                let complete = done(&e);
                out.push(e);
                if complete {
                    break;
                }
            }
            Ok(None) => return out,
            Err(_) => panic!("engine event did not arrive within 15s; got {out:?}"),
        }
    }
    loop {
        match tokio::time::timeout(Duration::from_millis(300), handle.events.recv()).await {
            Ok(Some(e)) => out.push(e),
            _ => return out,
        }
    }
}

fn on_idle(e: &Event) -> bool {
    matches!(e, Event::Idle)
}

fn prompt(text: &str) -> Command {
    Command::Prompt {
        text: text.into(),
        schema: None,
        images: Vec::new(),
        allowed_tools: None,
        model: Some("test/m".into()),
        skills: Vec::new(),
    }
}

fn set_feature(spec: &str, enabled: bool) -> Command {
    Command::SetFeature {
        spec: spec.parse().unwrap(),
        enabled,
    }
}

fn write_agent(dir: &std::path::Path) {
    std::fs::create_dir_all(dir.join(".ka/agents")).unwrap();
    std::fs::write(
        dir.join(".ka/agents/scout.md"),
        "---\ndescription: scouts\n---\nyou scout",
    )
    .unwrap();
}

fn engine(
    dir: &std::path::Path,
    speaker: std::sync::Arc<Rec>,
    strand: ka_engine::StrandChoice,
) -> ka_engine::EngineHandle {
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..Default::default()
    };
    ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        strand,
        ka_dialect::Wire::OpenaiChat,
        speaker,
    )
}

/// The whole agents arc: visible at start, hidden (and stray calls
/// rejected by name) after `SetFeature off`, restored after `on`, and
/// the whole thing survives a strand resume.
#[tokio::test]
async fn agents_toggle_hides_rejects_and_restores() {
    let dir = tmp_dir("agents");
    write_agent(&dir);
    // project agent dirs are trust-gated (same as rules/skills/hooks):
    // hold a redirected store open across the awaits, then approve
    let (_store, _guard) = trust::test_support::trust_guard();
    trust::approve(&dir);
    let rec = Rec::new();
    let mut handle = engine(&dir, rec.clone(), ka_engine::StrandChoice::New);

    // baseline: the delegate + tasks hands are offered
    settle(&mut handle, prompt("hi"), on_idle).await;
    assert!(
        rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"delegate".to_string()),
        "delegate offered at start: {:?}",
        rec.tool_names.lock()
    );

    // toggle off: announced once, inventory refreshed without the hands
    let events = settle(&mut handle, set_feature("agents", false), on_idle).await;
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, Event::FeaturesChanged { .. }))
            .count(),
        1,
        "one FeaturesChanged: {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::FeaturesChanged { disabled, .. } if disabled == &vec!["agents".to_string()]
        )),
        "snapshot names agents: {events:?}"
    );
    let inventory: Vec<&Event> = events
        .iter()
        .filter(|e| matches!(e, Event::Inventory { .. }))
        .collect();
    assert_eq!(inventory.len(), 1, "inventory re-emitted: {events:?}");
    match inventory[0] {
        Event::Inventory {
            tools, disabled, ..
        } => {
            assert!(!tools.contains(&"delegate".to_string()), "{tools:?}");
            assert!(!tools.contains(&"tasks".to_string()), "{tools:?}");
            assert_eq!(disabled, &vec!["agents".to_string()]);
        }
        _ => unreachable!(),
    }

    // next prompt: not offered, and a stray call is rejected naming the
    // toggle (fail closed against hallucinated names)
    rec.arm(vec![(
        "delegate",
        serde_json::json!({"agent": "scout", "task": "look around"}),
    )]);
    let events = settle(&mut handle, prompt("again"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().unwrap();
    assert!(!names.contains(&"delegate".to_string()), "{names:?}");
    assert!(!names.contains(&"tasks".to_string()), "{names:?}");
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("disabled by a session feature toggle")
        )),
        "stray delegate rejected naming the toggle: {events:?}"
    );

    // toggle back on: hands return
    settle(&mut handle, set_feature("agents", true), on_idle).await;
    settle(&mut handle, prompt("once more"), on_idle).await;
    assert!(
        rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"delegate".to_string()),
        "delegate back after re-enable"
    );

    // re-disable, drop the engine, resume the same strand: the recorded
    // snapshot restores the toggle at bootstrap
    settle(&mut handle, set_feature("agents", false), on_idle).await;
    let newest = ka_strand::list(&dir)
        .expect("strand list")
        .into_iter()
        .map(|s| s.path)
        .max()
        .expect("one strand for this cwd");
    let rec2 = Rec::new();
    let mut handle2 = engine(&dir, rec2.clone(), ka_engine::StrandChoice::Path(newest));
    let mut announced = false;
    while let Ok(Some(e)) =
        tokio::time::timeout(Duration::from_secs(5), handle2.events.recv()).await
    {
        if let Event::FeaturesChanged { disabled, .. } = &e {
            assert_eq!(disabled, &vec!["agents".to_string()]);
            announced = true;
        }
        if matches!(e, Event::Idle | Event::Replay { .. }) && announced {
            break;
        }
    }
    assert!(announced, "resume must announce the restored toggle");
    rec2.arm(vec![(
        "delegate",
        serde_json::json!({"agent": "scout", "task": "stray"}),
    )]);
    let events = settle(&mut handle2, prompt("resumed"), on_idle).await;
    assert!(
        !rec2
            .tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"delegate".to_string()),
        "resume keeps delegate hidden"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("disabled by a session feature toggle")
        )),
        "stray delegate rejected on resume: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `[features] disable` in the config baseline hides at startup.
#[tokio::test]
async fn config_disable_baseline_hides_at_startup() {
    let dir = tmp_dir("baseline");
    write_agent(&dir);
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        features: ka_engine::config::Features {
            disable: vec!["agents".to_string()],
            allow: Vec::new(),
        },
        ..Default::default()
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    let events = settle(&mut handle, prompt("hi"), on_idle).await;
    let inventory = events
        .iter()
        .find_map(|e| match e {
            Event::Inventory { tools, .. } => Some(tools.clone()),
            _ => None,
        })
        .expect("bootstrap inventory");
    assert!(
        !inventory.contains(&"delegate".to_string()),
        "config-disabled at startup: {inventory:?}"
    );
    assert!(
        !rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"delegate".to_string()),
        "model never sees delegate"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `[features] disable` / `--disable` with an unknown spec is a hard
/// startup error naming the spec (`parse_specs` runs first thing in the
/// engine bootstrap; engine startup errors go to stderr, so the
/// validation itself is the contract here).
#[test]
fn config_disable_rejects_unknown_specs() {
    let ok = ka_engine::features::parse_specs(&[
        "agents".to_string(),
        "mcp:github".to_string(),
        "skill:pdf".to_string(),
        "tool:bash".to_string(),
        "agent:reviewer".to_string(),
        // Lote 7 hands: cron / monitor / generate_image
        "cron".to_string(),
        "monitor".to_string(),
        "generate_image".to_string(),
    ]);
    assert_eq!(ok.expect("every grammar form parses").len(), 8);
    let err = ka_engine::features::parse_specs(&["bogus".to_string()])
        .expect_err("unknown specs must fail");
    assert!(err.contains("bogus"), "error names the spec: {err}");
    assert!(err.contains("agents"), "error carries the grammar: {err}");
}

/// The batch-7 specs hide exactly their hand when disabled and restore
/// it when re-enabled. `generate_image` has nothing to restore without
/// a `[generate_image]` provider — disabling is a no-op that must not
/// error, and no hand ever appears from nowhere.
#[tokio::test]
async fn batch7_feature_toggles_hide_their_hands() {
    let dir = tmp_dir("batch7");
    let rec = Rec::new();
    let mut handle = engine(&dir, rec.clone(), ka_engine::StrandChoice::New);
    settle(&mut handle, prompt("hi"), on_idle).await;
    let offered = || rec.tool_names.lock().last().cloned().unwrap_or_default();
    assert!(
        offered().contains(&"cron".to_string()) && offered().contains(&"monitor".to_string()),
        "cron + monitor offered at start: {:?}",
        offered()
    );
    assert!(
        !offered().contains(&"generate_image".to_string()),
        "generate_image stays unregistered without a provider: {:?}",
        offered()
    );
    for spec in ["cron", "monitor", "generate_image"] {
        settle(&mut handle, set_feature(spec, false), on_idle).await;
    }
    settle(&mut handle, prompt("again"), on_idle).await;
    assert!(
        !offered().contains(&"cron".to_string()),
        "cron hidden after disable: {:?}",
        offered()
    );
    assert!(
        !offered().contains(&"monitor".to_string()),
        "monitor hidden after disable: {:?}",
        offered()
    );
    settle(&mut handle, set_feature("cron", true), on_idle).await;
    settle(&mut handle, set_feature("monitor", true), on_idle).await;
    settle(&mut handle, prompt("third"), on_idle).await;
    assert!(
        offered().contains(&"cron".to_string()) && offered().contains(&"monitor".to_string()),
        "re-enable restores the hands: {:?}",
        offered()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `tool:<name>` hides one base tool; the model stops seeing it.
#[tokio::test]
async fn per_tool_toggle_hides_a_base_tool() {
    let dir = tmp_dir("tool");
    let rec = Rec::new();
    let mut handle = engine(&dir, rec.clone(), ka_engine::StrandChoice::New);
    settle(&mut handle, prompt("hi"), on_idle).await;
    assert!(
        rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"bash".to_string()),
        "bash offered at start"
    );
    settle(&mut handle, set_feature("tool:bash", false), on_idle).await;
    settle(&mut handle, prompt("again"), on_idle).await;
    assert!(
        !rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"bash".to_string()),
        "bash hidden after tool:bash off"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The `skills` toggle drops the skills block from the system prompt;
/// `skill:<name>` drops one skill. (Skills are project-trust-gated, so
/// this runs inside an isolated trust store.)
#[test]
fn skills_toggle_drops_the_prompt_block() {
    let dir = tmp_dir("skills");
    let skill = dir.join(".ka/skills/toggle-demo-skill");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\ndescription: a demo skill\n---\nbody",
    )
    .unwrap();
    trust::test_support::with_trust_file(|_| {
        trust::approve(&dir);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let rec = Rec::new();
            let mut handle = engine(&dir, rec.clone(), ka_engine::StrandChoice::New);
            settle(&mut handle, prompt("hi"), on_idle).await;
            assert!(
                rec.systems
                    .lock()
                    .last()
                    .unwrap()
                    .contains("toggle-demo-skill"),
                "skill offered at start"
            );

            // whole tier off
            settle(&mut handle, set_feature("skills", false), on_idle).await;
            settle(&mut handle, prompt("again"), on_idle).await;
            assert!(
                !rec.systems
                    .lock()
                    .last()
                    .unwrap()
                    .contains("Available skills"),
                "skills block gone with `skills` off"
            );

            // tier on, one skill off
            settle(&mut handle, set_feature("skills", true), on_idle).await;
            settle(
                &mut handle,
                set_feature("skill:toggle-demo-skill", false),
                on_idle,
            )
            .await;
            settle(&mut handle, prompt("once more"), on_idle).await;
            assert!(
                !rec.systems
                    .lock()
                    .last()
                    .unwrap()
                    .contains("toggle-demo-skill"),
                "named skill gone with skill:<name> off"
            );
        });
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// `/skill:<name>` explicit invocation: the SKILL.md body rides the
/// invoking turn's system prompt only (per-turn scope, like
/// `allowed-tools`), and a disabled or unknown skill refuses
/// fail-closed — a Note naming the toggle, no turn run.
#[test]
fn skill_invocation_injects_the_body_per_turn() {
    let dir = tmp_dir("skill-invoke");
    let skill = dir.join(".ka/skills/invoke-demo-skill");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\ndescription: a demo skill\n---\nBODY-MARKER instructions",
    )
    .unwrap();
    trust::test_support::with_trust_file(|_| {
        trust::approve(&dir);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let rec = Rec::new();
            let mut handle = engine(&dir, rec.clone(), ka_engine::StrandChoice::New);
            let invoke = |text: &str, skills: Vec<&str>| Command::Prompt {
                text: text.into(),
                schema: None,
                images: Vec::new(),
                allowed_tools: None,
                model: Some("test/m".into()),
                skills: skills.into_iter().map(str::to_string).collect(),
            };

            // explicit invocation: the body rides this turn's system
            // prompt, src-tagged like the scoped-rules blocks
            settle(&mut handle, invoke("go", vec!["invoke-demo-skill"]), on_idle).await;
            let invoked = rec.systems.lock().last().unwrap().clone();
            assert!(
                invoked.contains("BODY-MARKER"),
                "skill body rides the turn: {invoked}"
            );
            assert!(
                invoked.contains("<skill src="),
                "body is src-tagged: {invoked}"
            );

            // per-turn scope: the next plain turn drops the body (the
            // session default — the one-line listing — is untouched)
            settle(&mut handle, prompt("plain"), on_idle).await;
            let plain = rec.systems.lock().last().unwrap().clone();
            assert!(
                !plain.contains("BODY-MARKER"),
                "scope ends with the turn: {plain}"
            );
            assert!(
                plain.contains("invoke-demo-skill"),
                "the listing still offers the skill: {plain}"
            );

            // fail closed: a disabled skill names the toggle, runs nothing
            let before = rec.systems.lock().len();
            settle(&mut handle, set_feature("skill:invoke-demo-skill", false), on_idle).await;
            let events = settle(&mut handle, invoke("go", vec!["invoke-demo-skill"]), on_idle).await;
            let note = events
                .iter()
                .filter_map(|e| match e {
                    Event::Note { message } => Some(message.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(" | ");
            assert!(
                note.contains("skill:invoke-demo-skill"),
                "refusal names the toggle: {note}"
            );
            assert!(
                !events.iter().any(|e| matches!(e, Event::TurnStarted { .. })),
                "a refused invocation runs no turn: {events:?}"
            );
            assert_eq!(
                rec.systems.lock().len(),
                before,
                "no model call for a refused invocation"
            );

            // fail closed: an unknown skill refuses the same way
            settle(&mut handle, set_feature("skill:invoke-demo-skill", true), on_idle).await;
            let events = settle(&mut handle, invoke("go", vec!["ghost-skill"]), on_idle).await;
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    Event::Note { message } if message.contains("ghost-skill") && message.contains("not found")
                )),
                "unknown skill named in the refusal: {events:?}"
            );
        });
    });
    let _ = std::fs::remove_dir_all(&dir);
}
/// exits 2 blocks a read while hooks are on, and stops blocking once
/// `hooks` is toggled off. (Hooks run only in a trusted project.)
#[test]
fn hooks_toggle_silences_config_hooks() {
    let dir = tmp_dir("hooks");
    std::fs::write(dir.join("f.txt"), "x").unwrap();
    let parsed = ka_engine::Config::parse_layer(
        "[[hooks]]\nevent = \"pre_tool_use\"\ncommand = \"sh -c 'exit 2'\"\n",
        "project",
    )
    .unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    trust::test_support::with_trust_file(|_| {
        trust::approve(&dir);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let rec = Rec::new();
            let mut handle = ka_engine::spawn_with_speaker(
                cfg,
                test_catalog(),
                ka_engine::StrandChoice::New,
                ka_dialect::Wire::OpenaiChat,
                rec.clone(),
            );
            rec.arm(vec![("read", serde_json::json!({"path": "f.txt"}))]);
            let events = settle(&mut handle, prompt("read it"), on_idle).await;
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    Event::CallOutput { is_error: true, excerpt, .. }
                        if excerpt.contains("blocked by hook")
                )),
                "hook blocks while enabled: {events:?}"
            );

            // toggle hooks off: the same call goes through
            settle(&mut handle, set_feature("hooks", false), on_idle).await;
            rec.arm(vec![("read", serde_json::json!({"path": "f.txt"}))]);
            let events = settle(&mut handle, prompt("read it again"), on_idle).await;
            assert!(
                !events.iter().any(|e| matches!(
                    e,
                    Event::CallOutput { is_error: true, excerpt, .. }
                        if excerpt.contains("blocked by hook")
                )),
                "hook silenced by toggle: {events:?}"
            );
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    Event::CallOutput {
                        is_error: false,
                        ..
                    }
                )),
                "the read itself ran: {events:?}"
            );
        });
    });
    let _ = std::fs::remove_dir_all(&dir);
}

/// `/sandbox` swaps the live mode, records it on the strand, and
/// rejects unknown modes with a note.
#[tokio::test]
async fn sandbox_toggle_swaps_and_records() {
    let dir = tmp_dir("sandbox");
    let rec = Rec::new();
    let mut handle = engine(&dir, rec, ka_engine::StrandChoice::New);

    let events = settle(
        &mut handle,
        Command::SetSandbox { mode: "fs".into() },
        on_idle,
    )
    .await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::FeaturesChanged { sandbox: Some(s), .. } if s == "fs"
        )),
        "fs announced: {events:?}"
    );
    // unknown mode: refused with a note, state untouched
    let events = settle(
        &mut handle,
        Command::SetSandbox {
            mode: "bogus".into(),
        },
        on_idle,
    )
    .await;
    assert!(
        events.iter().any(
            |e| matches!(e, Event::Note { message } if message.contains("unknown sandbox mode"))
        ),
        "bogus mode refused: {events:?}"
    );
    let events = settle(
        &mut handle,
        Command::SetSandbox { mode: "off".into() },
        on_idle,
    )
    .await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::FeaturesChanged { sandbox: Some(s), .. } if s == "off"
        )),
        "off announced: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Enabling an MCP server disabled at startup attempts the spawn; the
/// toggle records regardless, and a failed spawn says so by name.
#[tokio::test]
async fn mcp_server_enable_attempts_spawn() {
    let dir = tmp_dir("mcp");
    let parsed = ka_engine::Config::parse_layer(
        "[[mcp]]\nname = \"ghost\"\ncommand = \"definitely-not-a-real-binary-ka-test\"\n\n[features]\ndisable = [\"mcp:ghost\"]\n",
        "project",
    )
    .unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec,
    );
    // bootstrap: ghost is listed but not spawned (ok = false), and the
    // disabled snapshot names it
    let mut bootstrap_disabled: Option<Vec<String>> = None;
    let mut bootstrap_mcp_ok: Option<bool> = None;
    while let Ok(Some(e)) = tokio::time::timeout(Duration::from_secs(5), handle.events.recv()).await
    {
        match &e {
            Event::Inventory { disabled, mcp, .. } => {
                bootstrap_disabled = Some(disabled.clone());
                bootstrap_mcp_ok = mcp.first().map(|s| s.ok);
            }
            Event::Idle | Event::Replay { .. } if bootstrap_disabled.is_some() => break,
            _ => {}
        }
    }
    assert_eq!(
        bootstrap_disabled,
        Some(vec!["mcp:ghost".to_string()]),
        "startup inventory names the disabled server"
    );
    assert_eq!(bootstrap_mcp_ok, Some(false), "ghost not spawned");

    // enable: the spawn is attempted and fails by name; the toggle lands
    let events = settle(&mut handle, set_feature("mcp:ghost", true), on_idle).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::Error { message, .. } if message.contains("ghost")
        )),
        "spawn failure names the server: {events:?}"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::FeaturesChanged { disabled, .. } if disabled.is_empty()
        )),
        "toggle recorded: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `[features] allow`: a positive allowlist gates the session — only
/// listed hands reach the model, everything else is invisible AND a
/// stray call is rejected by name (fail-closed, like disable).
#[tokio::test]
async fn allowlist_hides_unlisted_hands_and_rejects_strays() {
    let dir = tmp_dir("allow");
    let parsed =
        ka_engine::Config::parse_layer("[features]\nallow = [\"read\"]\n", "project").unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    let events = settle(&mut handle, prompt("hi"), on_idle).await;
    let inventory = events
        .iter()
        .find_map(|e| match e {
            Event::Inventory { tools, .. } => Some(tools.clone()),
            _ => None,
        })
        .expect("bootstrap inventory");
    assert!(
        inventory.contains(&"read".to_string()),
        "the listed hand is offered: {inventory:?}"
    );
    assert!(
        !inventory.contains(&"bash".to_string()),
        "unlisted hands are invisible: {inventory:?}"
    );
    assert!(
        !inventory.contains(&"edit".to_string()),
        "unlisted hands are invisible: {inventory:?}"
    );
    assert!(
        rec.tool_names
            .lock()
            .last()
            .is_some_and(|names| !names.is_empty()),
        "the model sees at least the listed hand"
    );
    assert!(
        rec.tool_names
            .lock()
            .last()
            .unwrap()
            .iter()
            .all(|t| t == "read"),
        "only the listed hand reaches the model: {:?}",
        rec.tool_names.lock().last().unwrap()
    );

    // stray call to an unlisted hand: rejected by name, fail-closed
    rec.arm(vec![("bash", serde_json::json!({"command": "echo hi"}))]);
    let events = settle(&mut handle, prompt("again"), on_idle).await;
    assert!(
        !rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"bash".to_string()),
        "bash stays hidden"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("bash") && excerpt.contains("[features] allow")
        )),
        "stray bash rejected naming the allowlist: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `disable` wins over `allow`: a hand in both lists stays hidden, and
/// the recorded snapshot carries the allowlist (`allow:<entry>` rows)
/// so a resume restores it — a re-enable via `/features` then shows
/// the hand again (runtime toggles and the allowlist coexist).
#[tokio::test]
async fn allow_and_disable_coexist_and_resume_restores_allow() {
    let dir = tmp_dir("allow-resume");
    let parsed = ka_engine::Config::parse_layer(
        "[features]\nallow = [\"read\", \"bash\"]\ndisable = [\"tool:bash\"]\n",
        "project",
    )
    .unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    let events = settle(&mut handle, prompt("hi"), on_idle).await;
    let inventory = events
        .iter()
        .find_map(|e| match e {
            Event::Inventory { tools, .. } => Some(tools.clone()),
            _ => None,
        })
        .expect("bootstrap inventory");
    assert!(
        inventory.contains(&"read".to_string()),
        "allowed+enabled hand shows: {inventory:?}"
    );
    assert!(
        !inventory.contains(&"bash".to_string()),
        "disable wins over allow: {inventory:?}"
    );
    assert!(
        !inventory.contains(&"edit".to_string()),
        "unlisted hands stay hidden: {inventory:?}"
    );
    // a stray bash call names the toggle (disable won the visibility
    // fight, so the disable guard fires, not the allowlist one)
    rec.arm(vec![("bash", serde_json::json!({"command": "echo hi"}))]);
    let events = settle(&mut handle, prompt("stray"), on_idle).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("disabled by a session feature toggle")
        )),
        "disable guard fires for allow∩disable: {events:?}"
    );

    // re-enable bash via /features (runtime toggle over the baseline):
    // now bash is allowed AND enabled → it shows up
    settle(&mut handle, set_feature("tool:bash", true), on_idle).await;
    settle(&mut handle, prompt("with bash"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().unwrap();
    assert!(
        names.contains(&"bash".to_string()),
        "re-enabled allowed hand shows: {names:?}"
    );
    assert!(
        names.iter().all(|t| t == "read" || t == "bash"),
        "the allowlist still gates everything else: {names:?}"
    );

    // resume the strand: the recorded snapshot restores the allowlist —
    // read + bash visible, edit invisible again
    let newest = ka_strand::list(&dir)
        .expect("strand list")
        .into_iter()
        .map(|s| s.path)
        .max()
        .expect("one strand for this cwd");
    let rec2 = Rec::new();
    let mut handle2 = ka_engine::spawn_with_speaker(
        ka_engine::Config {
            cwd: Some(dir.to_string_lossy().into_owned()),
            ..Default::default()
        },
        test_catalog(),
        ka_engine::StrandChoice::Path(newest),
        ka_dialect::Wire::OpenaiChat,
        rec2.clone(),
    );
    let mut inventory: Option<Vec<String>> = None;
    while let Ok(Some(e)) =
        tokio::time::timeout(Duration::from_secs(5), handle2.events.recv()).await
    {
        if let Event::Inventory { tools, .. } = &e {
            inventory = Some(tools.clone());
        }
        if matches!(e, Event::Idle | Event::Replay { .. }) && inventory.is_some() {
            break;
        }
    }
    let inventory = inventory.expect("resume inventory");
    assert!(
        inventory.contains(&"read".to_string()) && inventory.contains(&"bash".to_string()),
        "resume restores the allowlist over a config-less baseline: {inventory:?}"
    );
    assert!(
        !inventory.contains(&"edit".to_string()),
        "resume keeps unlisted hands hidden: {inventory:?}"
    );
    rec2.arm(vec![(
        "edit",
        serde_json::json!({"path": "x", "old": "a", "new": "b"}),
    )]);
    let events = settle(&mut handle2, prompt("post-resume"), on_idle).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("edit") && excerpt.contains("[features] allow")
        )),
        "stray edit rejected after resume: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `mcp:<server>` allow entries gate MCP traffic: base tools stay
/// hidden and stray calls are rejected by name. (The configured server
/// fails to spawn — a live server's `server__tool` hands inherit the
/// same gating through `tool_allowed`, covered at unit level; the
/// meta `mcp`/`mcp_call` hands only register once a server connects.)
#[tokio::test]
async fn allow_mcp_server_entry_gates_the_session() {
    let dir = tmp_dir("allow-mcp");
    let parsed = ka_engine::Config::parse_layer(
        "[[mcp]]\nname = \"ghost\"\ncommand = \"definitely-not-a-real-binary-ka-test\"\n\n[features]\nallow = [\"mcp:ghost\"]\n",
        "project",
    )
    .unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    let events = settle(&mut handle, prompt("hi"), on_idle).await;
    let inventory = events
        .iter()
        .find_map(|e| match e {
            Event::Inventory { tools, .. } => Some(tools.clone()),
            _ => None,
        })
        .expect("bootstrap inventory");
    assert!(
        !inventory.contains(&"read".to_string()) && !inventory.contains(&"bash".to_string()),
        "base tools stay hidden outside the allowlist: {inventory:?}"
    );
    rec.arm(vec![("read", serde_json::json!({"path": "x"}))]);
    let events = settle(&mut handle, prompt("again"), on_idle).await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("read") && excerpt.contains("[features] allow")
        )),
        "stray read rejected: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `posture = "minimal"` (README): core hands only — every offered tool
/// is one of `MINIMAL_CORE_HANDS`, and each of them is offered.
#[tokio::test]
async fn minimal_posture_offers_the_core_hands_only() {
    let dir = tmp_dir("posture-minimal");
    let parsed = ka_engine::Config::parse_layer("posture = \"minimal\"\n", "project").unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    settle(&mut handle, prompt("hi"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().expect("one request");
    let core = ka_engine::config::MINIMAL_CORE_HANDS;
    assert!(
        names.iter().all(|n| core.contains(&n.as_str())),
        "only core hands: {names:?}"
    );
    for hand in core {
        assert!(names.iter().any(|n| n == hand), "{hand} offered: {names:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `[tools.mcp] discovery = "cli"`: no MCP hand and no spawn — the
/// system prompt names the configured servers and the `ka mcp` commands.
#[tokio::test]
async fn cli_mcp_discovery_names_servers_without_loading_schemas() {
    let dir = tmp_dir("mcp-cli");
    let parsed = ka_engine::Config::parse_layer(
        "[[mcp]]\nname = \"ghost\"\ncommand = \"definitely-not-a-real-binary-ka-test\"\n\n[tools.mcp]\ndiscovery = \"cli\"\n",
        "project",
    )
    .unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    let events = settle(&mut handle, prompt("hi"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().expect("one request");
    assert!(
        names
            .iter()
            .all(|n| n != "mcp" && n != "mcp_call" && !n.starts_with("ghost__")),
        "no MCP schemas reach the model: {names:?}"
    );
    let system = rec.systems.lock().last().cloned().expect("one request");
    assert!(
        system.contains("Configured MCP servers")
            && system.contains("- ghost")
            && system.contains("ka mcp call"),
        "the prompt names the server and the CLI path: {system}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::Note { message } if message.contains("ghost"))),
        "nothing was spawned, so nothing failed: {events:?}"
    );
    // the inventory lists the server as available: CLI mode spawns
    // nothing, so "not connected" is not a failure
    let inventory = events
        .iter()
        .find_map(|e| match e {
            Event::Inventory { mcp, .. } => Some(mcp.clone()),
            _ => None,
        })
        .expect("bootstrap inventory");
    assert!(
        inventory
            .iter()
            .any(|s| s.name == "ghost" && s.ok && s.tools == 0),
        "a CLI-mode server is not a failed one: {inventory:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The posture's default hand list is config, not session state: a
/// strand records only an explicit allowlist, and a resume without one
/// keeps whatever list the session started with — in either direction.
#[tokio::test]
async fn posture_allowlist_follows_the_config_a_session_starts_with() {
    let dir = tmp_dir("posture-resume");
    let cwd = dir.to_string_lossy().into_owned();
    let core = ka_engine::config::MINIMAL_CORE_HANDS;
    let newest = || {
        ka_strand::list(&dir)
            .expect("strand list")
            .into_iter()
            .map(|s| s.path)
            .max()
            .expect("one strand for this cwd")
    };

    // a standard session records a toggle (no allow rows)
    let rec = Rec::new();
    let mut handle = engine(&dir, rec.clone(), ka_engine::StrandChoice::New);
    settle(&mut handle, prompt("hi"), on_idle).await;
    settle(&mut handle, set_feature("agents", false), on_idle).await;
    drop(handle);

    // resumed under minimal posture: the posture's core list stands
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        ka_engine::Config {
            cwd: Some(cwd.clone()),
            posture: Some(ka_engine::config::Posture::Minimal),
            ..Default::default()
        },
        test_catalog(),
        ka_engine::StrandChoice::Path(newest()),
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    settle(&mut handle, prompt("resumed"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().expect("one request");
    assert!(
        names.iter().all(|n| core.contains(&n.as_str())),
        "minimal posture narrows a resumed standard session: {names:?}"
    );
    // the minimal session records a toggle of its own
    settle(&mut handle, set_feature("lsp", false), on_idle).await;
    drop(handle);

    // resumed under standard posture: every hand is back
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        ka_engine::Config {
            cwd: Some(cwd.clone()),
            ..Default::default()
        },
        test_catalog(),
        ka_engine::StrandChoice::Path(newest()),
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    settle(&mut handle, prompt("again"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().expect("one request");
    assert!(
        names.contains(&"todo".to_string()) || names.contains(&"delegate".to_string()),
        "the posture default leaked into the strand: {names:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// README: `[context] model_meter = true` appends a one-line resource
/// meter (`step | ctx | cache | cost | elapsed`) to model-facing step
/// boundaries — on the wire only, never into the strand.
#[tokio::test]
async fn model_meter_rides_step_boundaries_on_the_wire_only() {
    use ka_dialect::speaker::{TurnMessage, TurnRole};
    struct Meter(parking_lot::Mutex<Vec<Vec<TurnMessage>>>);
    impl Speaker for Meter {
        fn speak<'a>(
            &'a self,
            req: SpeakRequest,
            out: tokio::sync::mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            let step = self.0.lock().len();
            self.0.lock().push(req.messages);
            Box::pin(async move {
                if step == 0 {
                    out.send(StreamEvent::Call(ToolCall {
                        id: "c1".into(),
                        tool: "read".into(),
                        arguments: serde_json::json!({"path": "no-such-file"}),
                    }))
                    .await
                    .ok();
                } else {
                    out.send(StreamEvent::Text("done".into())).await.ok();
                }
                out.send(StreamEvent::Finished {
                    stop: ka_protocol::Stop::Done,
                    usage: ka_protocol::Usage {
                        input: 1_000,
                        output: 50,
                        cache_read: 3_000,
                        ..Default::default()
                    },
                })
                .await
                .ok();
            })
        }
    }
    let dir = tmp_dir("meter");
    let parsed =
        ka_engine::Config::parse_layer("[context]\nmodel_meter = true\n", "project").unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let seen = std::sync::Arc::new(Meter(parking_lot::Mutex::new(Vec::new())));
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        seen.clone(),
    );
    settle(&mut handle, prompt("hi"), on_idle).await;
    let requests = seen.0.lock().clone();
    assert_eq!(requests.len(), 2, "a tool step, then the closing round");
    let tool = requests[1]
        .iter()
        .rev()
        .find(|m| m.role == TurnRole::Tool)
        .expect("the tool result rides the next request");
    let meter = tool
        .results
        .last()
        .and_then(|r| r.content.lines().last())
        .unwrap_or_default();
    assert!(meter.starts_with("[ka] step 1 | ctx "), "{meter}");
    assert!(
        meter.contains("| cache 75%") && meter.ends_with('s'),
        "cache rate and elapsed time: {meter}"
    );
    // none of it reaches the strand
    let newest = ka_strand::list(&dir)
        .expect("strand list")
        .into_iter()
        .map(|s| s.path)
        .max()
        .expect("one strand for this cwd");
    let records = ka_strand::read(&newest).expect("strand reads back");
    let serialized = serde_json::to_string(&records).expect("records serialize");
    assert!(
        !serialized.contains("[ka] step"),
        "the meter is an overlay, never persisted"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `tool:code` disabled at startup can be re-enabled mid-session via
/// `SetFeature`: the hand registers unconditionally (hidden by the
/// FeatureSlot) so enabling makes it visible and callable again.
#[cfg(feature = "code")]
#[tokio::test]
async fn code_hand_can_be_reenabled_mid_session() {
    let dir = tmp_dir("code-reenable");
    let rec = Rec::new();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        features: ka_engine::config::Features {
            disable: vec!["tool:code".to_string()],
            allow: Vec::new(),
        },
        ..Default::default()
    };
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    settle(&mut handle, prompt("hi"), on_idle).await;
    assert!(
        !rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"code".to_string()),
        "tool:code disabled at startup must be hidden: {:?}",
        rec.tool_names.lock()
    );
    settle(&mut handle, set_feature("tool:code", true), on_idle).await;
    rec.arm(vec![(
        "code",
        serde_json::json!({"script": "return 40 + 2"}),
    )]);
    let events = settle(&mut handle, prompt("run code"), on_idle).await;
    assert!(
        rec.tool_names
            .lock()
            .last()
            .unwrap()
            .contains(&"code".to_string()),
        "re-enabled code hand must be offered: {:?}",
        rec.tool_names.lock()
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { tool, is_error, excerpt, .. }
                if tool == "code" && !is_error && excerpt.contains("42")
        )),
        "re-enabled code hand must execute: {events:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `posture = "local"` core hands include jobs (bash auto-background
/// polling) and code_map at the model-facing surface.
#[tokio::test]
async fn local_posture_offers_jobs_and_code_map_core_hands() {
    let dir = tmp_dir("posture-local");
    let parsed = ka_engine::Config::parse_layer("posture = \"local\"\n", "project").unwrap();
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        ..parsed
    };
    let rec = Rec::new();
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        test_catalog(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        rec.clone(),
    );
    settle(&mut handle, prompt("hi"), on_idle).await;
    let names = rec.tool_names.lock().last().cloned().expect("one request");
    let core = ka_engine::config::LOCAL_CORE_HANDS;
    assert!(
        names.iter().all(|n| core.contains(&n.as_str())),
        "only local core hands: {names:?}"
    );
    for hand in core {
        assert!(names.iter().any(|n| n == hand), "{hand} offered: {names:?}");
    }
    assert!(names.iter().any(|n| n == "jobs"), "{names:?}");
    assert!(names.iter().any(|n| n == "code_map"), "{names:?}");
    let _ = std::fs::remove_dir_all(&dir);
}
