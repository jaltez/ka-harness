//! `ka acp`: Agent Client Protocol server over line-delimited JSON-RPC
//! 2.0 on stdin/stdout. One engine per session; events map to
//! `session/update` notifications; permission asks surface as
//! `session/request_permission` requests to the client (responses are
//! correlated by request id). Logging goes to stderr only.
//!
//! Method set: `initialize`, `session/new`, `session/load`,
//! `session/list`, `session/delete`, `session/set_mode`,
//! `session/set_model`, `session/prompt`, `session/cancel`.
//!
//! Turn boundaries: a prompt's response is sent on `Event::Idle` — the
//! engine's "turn + settling complete" marker — so post-turn notes
//! (stop hooks, verify results, auto-commit) land with the prompt they
//! belong to and never leak into the next one. Events queued before a
//! prompt (answers to `session/set_mode`, background notes) are
//! flushed ahead of it, so nothing older is ever read as part of the
//! new turn.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use ka_dialect::Catalog;
use ka_engine::config::Config;
use ka_engine::{EngineHandle, StrandChoice, spawn_full};
use ka_protocol::{Command, DeltaKind, Event, Mode, Stop};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::{Mutex, mpsc, oneshot};

/// Maximum incoming JSON-RPC line size (4 MiB) to prevent OOM DoS.
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Bounded outbound message queue capacity.
const OUT_CHANNEL_CAP: usize = 512;

/// Maximum concurrent active sessions per ACP process.
const MAX_SESSIONS: usize = 16;

/// Baseline ACP protocol version (v1 wire contract).
const ACP_PROTOCOL_V1: u64 = 1;

/// ACP v2 preview protocol version (fully v1-wire compatible).
const ACP_PROTOCOL_V2: u64 = 2;

/// How long `session/new` / `session/load` waits for the bootstrap
/// replay before answering anyway (a slow MCP spawn must not hang the
/// client; whatever lands later is flushed ahead of the first prompt).
const BOOTSTRAP_DEADLINE: Duration = Duration::from_secs(10);

/// Quiet period after the replay landed that ends a bootstrap drain.
const BOOTSTRAP_SETTLE: Duration = Duration::from_millis(250);

/// How long `session/set_mode` / `session/set_model` waits for the
/// engine's acknowledgement when no turn is running.
const SETTLE_DEADLINE: Duration = Duration::from_secs(5);

/// Bound on one session's teardown (telemetry flush) at exit.
const RELEASE_DEADLINE: Duration = Duration::from_secs(2);

/// Sent to a drive task parked on a permission ask when its turn was
/// cancelled underneath it: the engine already resolved the ask through
/// the Abort, so the drive task must NOT forward an `Answer` — the
/// engine would emit a spurious "no pending question to answer" error.
const CANCELLED: usize = usize::MAX;

/// The permission modes `session/set_mode` accepts: ka's `Mode` wire
/// names, advertised as ACP session modes.
const MODES: [(&str, &str, &str); 5] = [
    (
        "ask",
        "Ask",
        "Confirm exec-tier actions and non-allowlisted writes",
    ),
    (
        "accept_edits",
        "Accept edits",
        "Auto-apply file edits; commands still confirm",
    ),
    ("allow", "Allow", "Auto-approve everything except hardstops"),
    (
        "readonly",
        "Read-only",
        "Research mode: read-only except the plans directory",
    ),
    (
        "dont_ask",
        "Don't ask",
        "Deny-first: every ask-class action is refused",
    ),
];

/// Negotiate the ACP protocol version from `initialize` params.
/// Accepts `1` or `2` (clamping newer client versions to `2` and defaulting
/// omitted/invalid versions to `1` for full v1 backwards compatibility).
fn negotiate_protocol_version(params: &Value) -> u64 {
    match params.get("protocolVersion").and_then(Value::as_u64) {
        Some(v) if v >= ACP_PROTOCOL_V2 => ACP_PROTOCOL_V2,
        _ => ACP_PROTOCOL_V1,
    }
}

/// The advertised session modes (ACP `modes` capability shape).
fn modes_json() -> Value {
    Value::Array(
        MODES
            .iter()
            .map(|(id, name, description)| {
                json!({ "id": id, "name": name, "description": description })
            })
            .collect::<Vec<_>>(),
    )
}

/// Parse a `session/set_mode` `modeId` (the advertised ids plus ka's
/// legacy aliases).
fn parse_mode_id(raw: &str) -> Option<Mode> {
    crate::parse_mode(raw).ok()
}

/// Whether `session/set_model`'s selector is well-formed enough to hand
/// to the engine: a `vendor/model[@effort]` selector, an `@role`, or a
/// `virtual/<name>` router.
fn valid_model_selector(raw: &str) -> bool {
    raw.starts_with('@') || raw.starts_with("virtual/") || ka_dialect::parse_selector(raw).is_ok()
}

/// Map one engine ask-option label onto its ACP `PermissionOptionKind`.
/// Kinds follow the LABEL, never the position: ka poses three-option
/// asks (`allow` / `always` / `deny`) and two-option ones alike
/// (`continue` / `stop`, `allow once` / `deny`, `restore` / `cancel`),
/// and a positional table would label the second option of every
/// two-option ask `allow_always` — a persistent-allow button on a
/// "deny" choice. A label that names no known intent reads as a
/// rejection: the cautious rendering for a choice the agent cannot
/// classify.
fn option_kind(label: &str) -> &'static str {
    let lower = label.trim().to_ascii_lowercase();
    let says = |words: &[&str]| words.iter().any(|w| lower.contains(w));
    if says(&["always", "for session", "session"]) {
        "allow_always"
    } else if says(&[
        "deny", "reject", "stop", "cancel", "abort", "block", "never",
    ]) {
        "reject_once"
    } else if says(&[
        "allow", "approve", "yes", "continue", "restore", "proceed", "resume", "retry", "keep",
        "run",
    ]) {
        "allow_once"
    } else {
        "reject_once"
    }
}

/// Build the `session/request_permission` request for one engine ask.
/// The `"id"` is what lets a spec-compliant client answer at all — a
/// request without one cannot be correlated and parks the turn forever.
fn permission_request(
    req_id: u64,
    session: &str,
    ask_id: &str,
    question: Option<&ka_protocol::AskQuestion>,
) -> Value {
    let text = question.map_or("", |q| q.text.as_str());
    let mut tool_call = json!({ "toolCallId": ask_id, "title": text });
    if let Some(detail) = question
        .and_then(|q| q.detail.as_deref())
        .filter(|d| !d.is_empty())
    {
        tool_call["content"] = json!([{
            "type": "content",
            "content": { "type": "text", "text": detail }
        }]);
    }
    let labels: &[String] = question.map_or(&[], |q| q.options.as_slice());
    let options: Vec<Value> = labels
        .iter()
        .enumerate()
        .map(|(i, label)| {
            json!({ "optionId": i.to_string(), "name": label, "kind": option_kind(label) })
        })
        .collect();
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "session/request_permission",
        "params": {
            "sessionId": session,
            "toolCall": tool_call,
            "options": options,
        }
    })
}

/// The option index a client's reply names: the spec shape
/// (`result.outcome.optionId`) first, then the flat shapes older
/// clients send. `None` when the reply names none — a `cancelled`
/// outcome, a JSON-RPC error, or an absent/unparseable id.
fn client_option_id(msg: &Value) -> Option<usize> {
    let result = &msg["result"];
    let id = result
        .pointer("/outcome/optionId")
        .or_else(|| result.pointer("/option/optionId"))
        .or_else(|| result.get("optionId"))?;
    id.as_str()
        .and_then(|s| s.parse().ok())
        .or_else(|| id.as_u64().map(|n| n as usize))
}

/// The engine choice for a client's reply to a permission request: the
/// selected option when it is one of the ask's options, else the deny
/// option (the last one, by engine convention). An out-of-bounds index
/// never reaches the engine, and an absent or unparseable answer must
/// NEVER fall back to 1 (always-allow, persisted to `.ka/ka.toml`).
fn engine_choice(msg: &Value, option_count: usize) -> usize {
    client_option_id(msg)
        .filter(|&selected| selected < option_count)
        .unwrap_or(option_count.saturating_sub(1))
}

enum BoundedLine {
    Line(String),
    TooLong,
    Eof,
}

async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<BoundedLine, std::io::Error> {
    let mut buf = Vec::new();
    let mut oversized = false;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if oversized {
                return Ok(BoundedLine::TooLong);
            }
            if buf.is_empty() {
                return Ok(BoundedLine::Eof);
            }
            break;
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if !oversized && buf.len().saturating_add(pos) <= max_bytes {
                buf.extend_from_slice(&available[..pos]);
            } else {
                oversized = true;
            }
            reader.consume(pos + 1);
            if oversized {
                return Ok(BoundedLine::TooLong);
            }
            break;
        }
        let len = available.len();
        if !oversized && buf.len().saturating_add(len) <= max_bytes {
            buf.extend_from_slice(available);
        } else {
            oversized = true;
        }
        reader.consume(len);
    }
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    Ok(BoundedLine::Line(
        String::from_utf8_lossy(&buf).into_owned(),
    ))
}

/// One permission request waiting on the client.
struct PendingAsk {
    /// The ACP session the ask belongs to.
    session: String,
    /// How many options the engine posed (bounds the client's reply).
    option_count: usize,
    /// Wakes the drive task with the engine choice.
    tx: oneshot::Sender<usize>,
}

/// Pending client permission responses: rpc request id → the ask.
type Pending = Arc<Mutex<HashMap<u64, PendingAsk>>>;

/// One session's engine plus the per-session surfaces every event
/// feeds — the `ka board` live marker and the telemetry exporter —
/// behind one lock: a turn holds the lock for its whole drive, so these
/// ride the drive task's event loop and never miss an event.
struct SessionEngine {
    handle: EngineHandle,
    presence: crate::board::PresenceTracker,
    otel: Option<crate::otel::OtelExporter>,
}

type SharedEngine = Arc<Mutex<SessionEngine>>;

/// Sessions own their engine behind a lock (one turn at a time). The
/// command sender rides NEXT TO the locked engine: `session/cancel`
/// must reach the engine mid-turn, when the turn task holds that lock.
#[derive(Clone)]
struct SessionHandle {
    commands: mpsc::Sender<Command>,
    engine: SharedEngine,
    /// Working directory the session was opened in (`session/list`).
    cwd: String,
    /// Last announced title (`Event::Title`), for `session/list`.
    title: Arc<StdMutex<String>>,
}

/// Entry: run the ACP loop over stdin/stdout.
pub async fn run(
    configs: &[PathBuf],
    dialects: &[PathBuf],
    discovery: bool,
) -> Result<ExitCode, String> {
    let stdin = tokio::io::stdin();
    let stdout = tokio::io::stdout();
    run_loop(stdin, stdout, configs, dialects, discovery).await
}

async fn run_loop<R, W>(
    input: R,
    mut output: W,
    configs: &[PathBuf],
    dialects: &[PathBuf],
    discovery: bool,
) -> Result<ExitCode, String>
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
    W: tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    // the full catalog — embedded + `--dialects` overlays (+ local
    // discovery) — built once; a broken overlay fails the server up
    // front instead of every session silently defaulting
    let catalog = Arc::new(crate::build_catalog(dialects, discovery).await?);
    let (out_tx, mut out_rx) = mpsc::channel::<Value>(OUT_CHANNEL_CAP);
    // writer task: serialized stdout
    tokio::spawn(async move {
        while let Some(v) = out_rx.recv().await {
            let mut line = v.to_string();
            line.push('\n');
            output.write_all(line.as_bytes()).await.ok();
            output.flush().await.ok();
        }
    });

    let sessions: Arc<Mutex<HashMap<String, SessionHandle>>> = Arc::default();
    let pending: Pending = Arc::default();
    let counter = Arc::new(AtomicU64::new(0));
    // a counter, not map.len()+1: session ids stay unique even if
    // entries ever leave the map (same invariant as serve.rs)
    let mut session_counter = 0u64;

    let mut reader = BufReader::new(input);
    loop {
        let line = match read_bounded_line(&mut reader, MAX_LINE_BYTES)
            .await
            .map_err(|e| format!("stdin: {e}"))?
        {
            BoundedLine::Eof => break,
            BoundedLine::TooLong => {
                let _ = out_tx
                    .send(rpc_error(
                        Value::Null,
                        -32600,
                        "request exceeds 4 MiB line limit",
                    ))
                    .await;
                continue;
            }
            BoundedLine::Line(l) => l,
        };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            let _ = out_tx
                .send(rpc_error(Value::Null, -32700, "parse error"))
                .await;
            continue;
        };
        let id = msg.get("id").cloned().unwrap_or(Value::Null);
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
        let session_of = || params["sessionId"].as_str().unwrap_or_default().to_string();

        match msg.get("method").and_then(Value::as_str) {
            None => {
                // client response: resolve a pending permission request
                let Some(req_id) = id.as_u64() else {
                    continue;
                };
                let mut guard = pending.lock().await;
                if let Some(ask) = guard.remove(&req_id) {
                    // a cancelled reply, an error response, or an
                    // out-of-bounds option all deny — never persist a
                    // grant the user did not make
                    let _ = ask.tx.send(engine_choice(&msg, ask.option_count));
                }
            }
            Some("initialize") => {
                let negotiated = negotiate_protocol_version(&params);
                let _ = out_tx
                    .send(rpc_result(
                        id,
                        json!({
                            "protocolVersion": negotiated,
                            "supportedProtocolVersions": [ACP_PROTOCOL_V1, ACP_PROTOCOL_V2],
                            "agentInfo": {
                                "name": "ka",
                                "version": env!("CARGO_PKG_VERSION"),
                            },
                            "agentCapabilities": {
                                "loadSession": true,
                                "promptCapabilities": {
                                    "embeddedContext": false,
                                    "image": false,
                                    "audio": false,
                                },
                                "modes": modes_json(),
                                "acpV2Preview": {
                                    "supported": true,
                                    "harnessHosting": true,
                                },
                            },
                            "authMethods": [],
                        }),
                    ))
                    .await;
            }
            Some("session/new") => {
                if sessions.lock().await.len() >= MAX_SESSIONS {
                    let _ = out_tx.send(too_many_sessions(id)).await;
                    continue;
                }
                let cwd = params["cwd"]
                    .as_str()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
                let cfg = match surface_config(configs, &cwd) {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        let _ = out_tx
                            .send(rpc_error(id, -32603, format!("config: {e}")))
                            .await;
                        continue;
                    }
                };
                let mut guard = sessions.lock().await;
                if guard.len() >= MAX_SESSIONS {
                    drop(guard);
                    let _ = out_tx.send(too_many_sessions(id)).await;
                    continue;
                }
                session_counter += 1;
                let label = format!("s{session_counter}");
                let handle = spawn_session(&cfg, &catalog, StrandChoice::New, &label, &cwd);
                guard.insert(label.clone(), handle.clone());
                drop(guard);
                // the id goes out BEFORE any update that names it: the
                // client cannot route a notification for a session it
                // has not heard of yet
                let _ = out_tx
                    .send(rpc_result(
                        id,
                        json!({
                            "sessionId": label,
                            "modes": {
                                "currentModeId": cfg.effective_mode(),
                                "availableModes": modes_json(),
                            }
                        }),
                    ))
                    .await;
                bootstrap_drain(&handle, &label, &out_tx).await;
            }
            Some("session/load") => {
                let wanted = session_of();
                {
                    let sessions = sessions.lock().await;
                    // exact hit …
                    if sessions.contains_key(&wanted) {
                        drop(sessions);
                        let _ = out_tx.send(rpc_result(id, json!({}))).await;
                        continue;
                    }
                    // … or a prefix of an in-memory strand id: reuse that
                    // engine instead of double-attaching the same strand
                    if let Some(key) = sessions
                        .keys()
                        .find(|k| k.starts_with(&wanted) && wanted.len() >= 2)
                    {
                        let key = key.clone();
                        drop(sessions);
                        let _ = out_tx.send(rpc_result(id, json!({"sessionId": key}))).await;
                        continue;
                    }
                    if sessions.len() >= MAX_SESSIONS {
                        drop(sessions);
                        let _ = out_tx.send(too_many_sessions(id)).await;
                        continue;
                    }
                }
                // not in memory: try to resume a strand from disk (same
                // prefix resolution as `ka --session`) in the session's
                // cwd (falling back to this process's cwd)
                let cwd = params["cwd"]
                    .as_str()
                    .map(PathBuf::from)
                    .or_else(|| std::env::current_dir().ok())
                    .unwrap_or_default();
                let matched = match ka_strand::resolve_id(&cwd, &wanted) {
                    Ok(ka_strand::IdMatch::Unique(summary)) => Some(summary),
                    Ok(ka_strand::IdMatch::None) => {
                        // memorable session names resolve like
                        // `ka --session` (exact, then unique prefix)
                        match ka_strand::resolve_name(&cwd, &wanted) {
                            Ok(ka_strand::IdMatch::Unique(summary)) => Some(summary),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some(summary) = matched else {
                    let _ = out_tx
                        .send(rpc_error(id, -32602, format!("unknown session {wanted:?}")))
                        .await;
                    continue;
                };
                let cfg = match surface_config(configs, &cwd) {
                    Ok(cfg) => cfg,
                    Err(e) => {
                        let _ = out_tx
                            .send(rpc_error(id, -32603, format!("config: {e}")))
                            .await;
                        continue;
                    }
                };
                let handle = spawn_session(
                    &cfg,
                    &catalog,
                    StrandChoice::Path(summary.path.clone()),
                    &summary.id,
                    &cwd,
                );
                // the bootstrap replay (and every bootstrap note or
                // error around it) reaches the client before the load
                // is reported done
                bootstrap_drain(&handle, &summary.id, &out_tx).await;
                sessions.lock().await.insert(summary.id.clone(), handle);
                let _ = out_tx
                    .send(rpc_result(id, json!({"sessionId": summary.id})))
                    .await;
            }
            Some("session/list") => {
                // the in-memory sessions: the ones this client can
                // prompt, cancel, or delete right now (strands on disk
                // stay `session/load` / `ka sessions` territory)
                let filter = params["cwd"]
                    .as_str()
                    .map(str::trim)
                    .filter(|c| !c.is_empty());
                let rows: Vec<Value> = {
                    let guard = sessions.lock().await;
                    guard
                        .iter()
                        .filter(|(_, h)| filter.is_none_or(|c| Path::new(c) == Path::new(&h.cwd)))
                        .map(|(label, h)| {
                            let title = h.title.lock().map(|t| t.clone()).unwrap_or_default();
                            let mut row = json!({ "sessionId": label, "cwd": h.cwd });
                            if !title.is_empty() {
                                row["title"] = json!(title);
                            }
                            row
                        })
                        .collect()
                };
                let _ = out_tx
                    .send(rpc_result(id, json!({ "sessions": rows })))
                    .await;
            }
            Some("session/delete") => {
                let label = session_of();
                let Some(handle) = sessions.lock().await.remove(&label) else {
                    let _ = out_tx
                        .send(rpc_error(id, -32602, format!("unknown session {label:?}")))
                        .await;
                    continue;
                };
                // a turn in flight ends as cancelled: abort, then unblock
                // a drive task parked on a permission ask
                let _ = handle.commands.send(Command::Abort).await;
                deny_pending(&pending, &label).await;
                tokio::spawn(release_session(handle));
                let _ = out_tx.send(rpc_result(id, json!({}))).await;
            }
            Some("session/set_mode") => {
                let Some(mode) = params["modeId"].as_str().and_then(parse_mode_id) else {
                    let _ = out_tx
                        .send(rpc_error(
                            id,
                            -32602,
                            "session/set_mode: unknown modeId (expected one of the advertised \
                             modes: ask|accept_edits|allow|readonly|dont_ask)",
                        ))
                        .await;
                    continue;
                };
                let label = session_of();
                match forward_command(&sessions, &label, Command::SetMode { mode }).await {
                    Err(e) => {
                        let _ = out_tx.send(rpc_error(id, -32602, e)).await;
                    }
                    Ok(handle) => {
                        settle_command(&handle, &label, &out_tx).await;
                        let _ = out_tx.send(rpc_result(id, json!({}))).await;
                    }
                }
            }
            Some("session/set_model") => {
                let Some(model) = params["model"]
                    .as_str()
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                else {
                    let _ = out_tx
                        .send(rpc_error(
                            id,
                            -32602,
                            "session/set_model: missing \"model\" (vendor/model[@effort], \
                             @role, or virtual/<name>)",
                        ))
                        .await;
                    continue;
                };
                if !valid_model_selector(model) {
                    let _ = out_tx
                        .send(rpc_error(
                            id,
                            -32602,
                            format!(
                                "session/set_model: invalid model selector {model:?} \
                                 (expected vendor/model[@effort], @role, or virtual/<name>)"
                            ),
                        ))
                        .await;
                    continue;
                }
                let label = session_of();
                match forward_command(
                    &sessions,
                    &label,
                    Command::SetModel {
                        selector: model.to_string(),
                    },
                )
                .await
                {
                    Err(e) => {
                        let _ = out_tx.send(rpc_error(id, -32602, e)).await;
                    }
                    Ok(handle) => {
                        settle_command(&handle, &label, &out_tx).await;
                        let _ = out_tx.send(rpc_result(id, json!({}))).await;
                    }
                }
            }
            Some("session/prompt") => {
                let label = session_of();
                let Some(prompt) = prompt_text(&params["prompt"]) else {
                    let _ = out_tx
                        .send(rpc_error(id, -32602, "prompt: no text content".to_string()))
                        .await;
                    continue;
                };
                let Some(session) = sessions.lock().await.get(&label).cloned() else {
                    let _ = out_tx
                        .send(rpc_error(id, -32602, format!("unknown session {label:?}")))
                        .await;
                    continue;
                };
                // the drive task owns this request id: it emits
                // session/update notifications and finally the response
                tokio::spawn(drive_turn(
                    session,
                    label,
                    prompt,
                    id,
                    out_tx.clone(),
                    Arc::clone(&pending),
                    Arc::clone(&counter),
                ));
            }
            Some("session/cancel") => {
                let label = session_of();
                // clone the command sender and release the map lock before
                // sending: drive_turn holds the engine mutex for the whole
                // turn, so locking here would park the stdin loop until the
                // turn ends — making cancel a no-op
                let commands = {
                    let sessions = sessions.lock().await;
                    sessions.get(&label).map(|e| e.commands.clone())
                };
                if let Some(commands) = commands {
                    commands.send(Command::Abort).await.ok();
                }
                // the aborted turn's unanswered asks must not park the
                // drive task on the engine lock forever — deny them
                deny_pending(&pending, &label).await;
            }
            Some(other) => {
                let _ = out_tx
                    .send(rpc_error(id, -32601, format!("method not found: {other}")))
                    .await;
            }
        }
    }
    // stdin closed: flush every session's telemetry before the process
    // goes away (bounded — a turn parked on an ask must not hold the exit)
    for (_, handle) in sessions.lock().await.drain() {
        release_session(handle).await;
    }
    Ok(ExitCode::SUCCESS)
}

fn too_many_sessions(id: Value) -> Value {
    rpc_error(
        id,
        -32603,
        format!("too many active sessions (max {MAX_SESSIONS})"),
    )
}

/// The layered surface config (user < trusted project < `--config` <
/// env) for a session opened in `cwd`.
fn surface_config(configs: &[PathBuf], cwd: &Path) -> Result<Config, String> {
    crate::load_surface_config(configs, cwd).map(|cfg| Config {
        cwd: Some(cwd.display().to_string()),
        ..cfg
    })
}

/// Spawn one session's engine together with its live marker and
/// telemetry sink.
fn spawn_session(
    cfg: &Config,
    catalog: &Catalog,
    choice: StrandChoice,
    label: &str,
    cwd: &Path,
) -> SessionHandle {
    // the marker starts under the ACP label; the engine's bootstrap
    // `SessionInfo` migrates it to the real strand id
    let presence = crate::board::PresenceTracker::start(
        label.to_string(),
        cwd,
        String::new(),
        cfg.model.clone().unwrap_or_default(),
        None,
    );
    let otel =
        crate::otel::OtelExporter::from_config(&cfg.telemetry, cfg.model.as_deref(), false, false);
    let handle = spawn_full(cfg.clone(), catalog.clone(), choice);
    SessionHandle {
        commands: handle.commands.clone(),
        engine: Arc::new(Mutex::new(SessionEngine {
            handle,
            presence,
            otel,
        })),
        cwd: cwd.display().to_string(),
        title: Arc::new(StdMutex::new(String::new())),
    }
}

/// Hand `cmd` to a session's engine. `Err` = 400-class material (unknown
/// session, engine gone).
async fn forward_command(
    sessions: &Mutex<HashMap<String, SessionHandle>>,
    label: &str,
    cmd: Command,
) -> Result<SessionHandle, String> {
    let handle = sessions
        .lock()
        .await
        .get(label)
        .cloned()
        .ok_or_else(|| format!("unknown session {label:?}"))?;
    handle
        .commands
        .send(cmd)
        .await
        .map_err(|_| format!("session {label:?}: engine closed"))?;
    Ok(handle)
}

/// After a command sent while no turn runs (`session/set_mode`,
/// `session/set_model`): read the engine's acknowledgement through its
/// `Idle` and forward whatever it announced (`ModeChanged` becomes a
/// `current_mode_update`). When a turn holds the engine, the drive task
/// forwards the announcement instead.
async fn settle_command(handle: &SessionHandle, session: &str, out: &mpsc::Sender<Value>) {
    let Ok(mut engine) = handle.engine.try_lock() else {
        return;
    };
    let deadline = tokio::time::Instant::now() + SETTLE_DEADLINE;
    while let Ok(Some(evt)) = tokio::time::timeout_at(deadline, engine.handle.events.recv()).await {
        if let Flow::Idle = observe(&mut engine, &handle.title, out, session, &evt).await {
            return;
        }
    }
}

/// Session teardown (`session/delete`, stdin EOF): flush the session's
/// telemetry, then let the engine go — its command channel closes, the
/// engine runs `session_end`, and the live marker drops with it. The
/// strand stays on disk (`ka session delete` owns strand removal).
async fn release_session(handle: SessionHandle) {
    let shared = handle.engine.clone();
    drop(handle);
    let _ = tokio::time::timeout(RELEASE_DEADLINE, async {
        let mut engine = shared.lock().await;
        if let Some(exporter) = &mut engine.otel {
            exporter.finish().await;
        }
    })
    .await;
}

/// Resolve every pending permission request of `session` with the
/// cancel sentinel ([`CANCELLED`] = "the engine already resolved this
/// ask via the Abort"): a cancelled turn must not leave its drive task
/// parked on an answer that will never come while it holds the engine
/// lock, and the drive task must NOT forward an `Answer` for it — the
/// engine would emit a spurious "no pending question to answer" error.
async fn deny_pending(pending: &Pending, session: &str) {
    let stranded: Vec<PendingAsk> = {
        let mut guard = pending.lock().await;
        let ids: Vec<u64> = guard
            .iter()
            .filter(|(_, ask)| ask.session == session)
            .map(|(k, _)| *k)
            .collect();
        ids.into_iter().filter_map(|k| guard.remove(&k)).collect()
    };
    for ask in stranded {
        // a client answer can never produce usize::MAX: option ids are
        // small integers bounded by the ask's option count
        let _ = ask.tx.send(CANCELLED);
    }
}

/// What one engine event means to the loop reading it.
enum Flow {
    /// Keep reading.
    Continue,
    /// A turn finished with this stop reason (the drive loop remembers
    /// it; the response goes out on the trailing `Idle`).
    Finished(Stop),
    /// The engine settled — a prompt cycle is over.
    Idle,
}

/// Feed one event through the session's surfaces: the `ka board` live
/// marker, the telemetry exporter, and the listed title.
fn track(engine: &mut SessionEngine, title: &StdMutex<String>, evt: &Event) {
    engine.presence.on_event(evt);
    if let Some(exporter) = &mut engine.otel {
        exporter.on_event(evt);
    }
    if let Event::Title { title: announced } = evt
        && !announced.is_empty()
        && let Ok(mut slot) = title.lock()
    {
        *slot = announced.clone();
    }
}

/// Track one event (see [`track`]) and forward it to the client as its
/// `session/update` notifications. Permission asks take another path
/// (`ask_permission`): they become client requests.
async fn observe(
    engine: &mut SessionEngine,
    title: &StdMutex<String>,
    out: &mpsc::Sender<Value>,
    session: &str,
    evt: &Event,
) -> Flow {
    track(engine, title, evt);
    match evt {
        Event::Idle => Flow::Idle,
        Event::TurnFinished { stop, .. } => Flow::Finished(*stop),
        Event::Replay { messages } => {
            forward_replay(out, session, messages).await;
            Flow::Continue
        }
        other => {
            emit_event_updates(out, session, other).await;
            Flow::Continue
        }
    }
}

/// Drive one engine turn: translate events into session/update
/// notifications and finish with the prompt response. Permission asks
/// surface as `session/request_permission` requests; the main loop
/// resolves them and wakes the drive task through the pending map.
async fn drive_turn(
    session: SessionHandle,
    label: String,
    prompt: String,
    request_id: Value,
    out: mpsc::Sender<Value>,
    pending: Pending,
    counter: Arc<AtomicU64>,
) {
    let SessionHandle {
        commands,
        engine,
        title,
        ..
    } = session;
    let mut engine = engine.lock().await;
    // everything queued before this prompt belongs to an earlier cycle
    // or another method: flush it now, so a stale `Idle` (a background
    // turn that settled while nobody was reading) can never end this
    // prompt before it starts
    loop {
        let evt = match engine.handle.events.try_recv() {
            Ok(evt) => evt,
            Err(TryRecvError::Empty) => break,
            Err(TryRecvError::Disconnected) => {
                let _ = out.send(engine_closed(request_id)).await;
                return;
            }
        };
        if matches!(evt, Event::Ask { .. }) {
            // an ask queued while idle (an MCP elicitation, say) is
            // put to the client before the turn opens
            ask_permission(&mut engine, &title, &label, &evt, &out, &pending, &counter).await;
        } else {
            let _ = observe(&mut engine, &title, &out, &label, &evt).await;
        }
    }
    if let Some(exporter) = &mut engine.otel {
        exporter.record_prompt(&prompt);
    }
    if commands
        .send(Command::Prompt {
            allowed_tools: None,
            model: None,
            text: prompt,
            schema: None,
            images: Vec::new(),
            skills: Vec::new(),
        })
        .await
        .is_err()
    {
        let _ = out.send(engine_closed(request_id)).await;
        return;
    }
    let mut stop: Option<Stop> = None;
    let mut saw_error = false;
    let mut settled = false;
    while let Some(evt) = engine.handle.events.recv().await {
        if matches!(evt, Event::Ask { .. }) {
            ask_permission(&mut engine, &title, &label, &evt, &out, &pending, &counter).await;
            continue;
        }
        saw_error |= matches!(evt, Event::Error { .. });
        match observe(&mut engine, &title, &out, &label, &evt).await {
            Flow::Continue => {}
            Flow::Finished(s) => stop = Some(s),
            // the prompt cycle (turn + settling) is complete: the
            // response goes out here, so stop-hook notes, verify
            // results, and auto-commit lines land with THIS prompt
            Flow::Idle => {
                settled = true;
                break;
            }
        }
    }
    if !settled {
        // the engine died mid-turn
        let _ = out
            .send(rpc_error(
                request_id,
                -32603,
                String::from("engine closed mid-turn"),
            ))
            .await;
        return;
    }
    // a prompt the engine answered without opening a turn (a rejected
    // prompt, a refused tool) settles on the error it reported, if any
    let stop = stop.unwrap_or(if saw_error { Stop::Error } else { Stop::Done });
    let _ = out
        .send(rpc_result(
            request_id,
            json!({ "stopReason": stop_reason(stop) }),
        ))
        .await;
}

fn engine_closed(request_id: Value) -> Value {
    rpc_error(request_id, -32603, String::from("engine closed"))
}

/// Pose one engine ask to the client and wait for its answer. The
/// request carries a numeric `"id"`; the main loop matches the client's
/// response on it and wakes `rx` with the engine choice.
#[allow(clippy::too_many_arguments)]
async fn ask_permission(
    engine: &mut SessionEngine,
    title: &StdMutex<String>,
    session: &str,
    ask: &Event,
    out: &mpsc::Sender<Value>,
    pending: &Pending,
    counter: &AtomicU64,
) {
    track(engine, title, ask);
    let Event::Ask { id, questions, .. } = ask else {
        return;
    };
    // ids start above any client-chosen request id
    let req_id = counter.fetch_add(1, Ordering::Relaxed) + 10_000;
    let (tx, rx) = oneshot::channel();
    pending.lock().await.insert(
        req_id,
        PendingAsk {
            session: session.to_string(),
            option_count: questions.first().map_or(0, |q| q.options.len()),
            tx,
        },
    );
    if out
        .send(permission_request(
            req_id,
            session,
            &id.0,
            questions.first(),
        ))
        .await
        .is_err()
    {
        return;
    }
    // the main loop resolves us when the client responds; a vanished
    // entry (shutdown) denies
    let choice = rx.await.unwrap_or_else(|_| crate::deny_choice(questions));
    // CANCELLED: the engine already resolved the ask (the Abort
    // resolved pose_ask) — forwarding an Answer now would land in the
    // engine's "no pending question to answer" error path
    if choice != CANCELLED {
        let _ = engine
            .handle
            .commands
            .send(Command::Answer {
                question: id.clone(),
                choice,
                edited_args: None,
            })
            .await;
    }
}

fn stop_reason(stop: Stop) -> &'static str {
    match stop {
        Stop::Done => "end_turn",
        Stop::Length | Stop::MaxSteps => "max_tokens",
        Stop::Aborted => "cancelled",
        Stop::Error => "refusal",
    }
}

/// Forward one non-terminal engine event as its `session/update`
/// notifications. Engine commentary (errors, verify results,
/// auto-commit and reconnect notes) reaches the editor as message
/// chunks — without it the client only sees stopReason "refusal" with
/// no reason.
async fn emit_event_updates(out: &mpsc::Sender<Value>, session: &str, evt: &Event) {
    match evt {
        Event::Delta { kind } => match kind {
            DeltaKind::Text(t) => {
                session_update(
                    out,
                    session,
                    json!({
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": t}
                    }),
                )
                .await;
            }
            DeltaKind::Thought(t) => {
                session_update(
                    out,
                    session,
                    json!({
                        "sessionUpdate": "agent_thought_chunk",
                        "content": {"type": "text", "text": t}
                    }),
                )
                .await;
            }
            DeltaKind::Call { .. } => {}
        },
        Event::CallStarted { tool, id, detail } => {
            let content = if detail.is_empty() {
                Vec::<Value>::new()
            } else {
                vec![json!({
                    "type": "content",
                    "content": {"type": "text", "text": detail}
                })]
            };
            session_update(
                out,
                session,
                json!({
                    "sessionUpdate": "tool_call",
                    "toolCallId": id,
                    "title": tool,
                    "content": content,
                }),
            )
            .await;
        }
        Event::CallOutput {
            tool,
            id,
            excerpt,
            is_error,
            ..
        } => {
            session_update(
                out,
                session,
                json!({
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": id,
                    "title": tool,
                    "status": if *is_error { "failed" } else { "completed" },
                    "content": [{
                        "type": "content",
                        "content": {"type": "text", "text": excerpt}
                    }],
                }),
            )
            .await;
        }
        Event::ModeChanged { mode } => {
            session_update(
                out,
                session,
                json!({
                    "sessionUpdate": "current_mode_update",
                    "currentModeId": mode,
                }),
            )
            .await;
        }
        Event::Error { message, .. } | Event::Note { message } => {
            session_update(
                out,
                session,
                json!({
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": format!("{message}\n")}
                }),
            )
            .await;
        }
        _ => {}
    }
}

/// `session/new` / `session/load`: wait for the engine's bootstrap
/// replay and forward everything around it. Every bootstrap event is
/// delivered (errors and notes included — a config or MCP failure must
/// reach the client, not vanish), and the drain ends once the replay
/// landed and the engine went quiet. Whatever lands later is flushed
/// ahead of the first prompt (`drive_turn`).
async fn bootstrap_drain(handle: &SessionHandle, session: &str, out: &mpsc::Sender<Value>) {
    let mut engine = handle.engine.lock().await;
    let deadline = tokio::time::Instant::now() + BOOTSTRAP_DEADLINE;
    let mut replay_seen = false;
    loop {
        // before the replay: wait for the deadline; after it: stop at
        // the first quiet period
        let until = if replay_seen {
            (tokio::time::Instant::now() + BOOTSTRAP_SETTLE).min(deadline)
        } else {
            deadline
        };
        let evt = match tokio::time::timeout_at(until, engine.handle.events.recv()).await {
            Ok(Some(evt)) => evt,
            // replayed and quiet, out of time, or the engine closed
            Ok(None) | Err(_) => return,
        };
        replay_seen |= matches!(evt, Event::Replay { .. });
        if let Event::Ask { id, questions, .. } = &evt {
            // a recovery question at bootstrap: nobody is parked on the
            // client here, so refuse instead of stalling the engine
            let _ = engine
                .handle
                .commands
                .send(Command::Answer {
                    question: id.clone(),
                    choice: crate::deny_choice(questions),
                    edited_args: None,
                })
                .await;
            continue;
        }
        let _ = observe(&mut engine, &handle.title, out, session, &evt).await;
    }
}

async fn session_update(out: &mpsc::Sender<Value>, session: &str, update: Value) {
    let _ = out
        .send(json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session, "update": update}
        }))
        .await;
}

/// Map replayed messages (bootstrap or prompt-time) onto the client as
/// message-chunk updates; digest boundaries become divider rows.
async fn forward_replay(
    out: &mpsc::Sender<Value>,
    session: &str,
    messages: &[ka_protocol::ReplayedMessage],
) {
    for m in messages {
        let kind = match m.role.as_str() {
            "user" => "user_message_chunk",
            _ => "agent_message_chunk",
        };
        let text = if m.digest {
            "— context digest boundary —".to_string()
        } else {
            m.content.clone()
        };
        session_update(
            out,
            session,
            json!({
                "sessionUpdate": kind,
                "content": {"type": "text", "text": text}
            }),
        )
        .await;
    }
}

/// Extract the concatenated text of a prompt content array (or a bare
/// string).
fn prompt_text(v: &Value) -> Option<String> {
    if let Some(text) = v.as_str() {
        return Some(text.to_string());
    }
    let parts = v.as_array()?;
    let mut out = String::new();
    for part in parts {
        if let Some(t) = part["text"].as_str() {
            out.push_str(t);
        }
    }
    (!out.is_empty()).then_some(out)
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn rpc_error(id: Value, code: i32, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message.into() }
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    // NOTE: session creation loads the standard config chain (user <
    // project < --config < env). CI has no user config, but locally a
    // broken or feature-restricting ~/.config/ka/ka.toml can change
    // these tests' outcomes. There is no safe env override to isolate
    // them: `std::env::set_var` is unsafe in edition 2024 and racy
    // across parallel tests in one process.

    use super::*;
    use ka_protocol::AskQuestion;

    /// Generous bound on one wait: the scripted engine answers in
    /// milliseconds, so a timeout means a parked turn (the deadlock
    /// class these tests exist for).
    const PATIENCE: u64 = 30;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-acp-{tag}-{}-{}",
            std::process::id(),
            ka_strand::now_rfc3339().replace(':', "")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn question(text: &str, options: &[&str], detail: Option<&str>) -> AskQuestion {
        AskQuestion {
            text: text.to_string(),
            options: options.iter().map(|o| o.to_string()).collect(),
            detail: detail.map(str::to_string),
            args: None,
        }
    }

    #[test]
    fn permission_request_carries_an_id_and_the_ask_detail() {
        let q = question(
            "run `rm -rf build`?",
            &["allow", "always", "deny"],
            Some("--- a/x\n+++ b/x\n"),
        );
        let req = permission_request(10_001, "s1", "ask-7", Some(&q));
        // the id is a NUMBER the client echoes back — a request without
        // one cannot be answered, and the turn parks forever
        assert_eq!(req["id"], json!(10_001));
        assert_eq!(req["jsonrpc"], "2.0");
        assert_eq!(req["method"], "session/request_permission");
        assert_eq!(req["params"]["sessionId"], "s1");
        assert_eq!(req["params"]["toolCall"]["toolCallId"], "ask-7");
        assert_eq!(req["params"]["toolCall"]["title"], "run `rm -rf build`?");
        // the diff rides along, so the user approves the real change
        assert!(
            req["params"]["toolCall"]["content"][0]["content"]["text"]
                .as_str()
                .unwrap()
                .contains("+++ b/x"),
            "{req}"
        );
        let options = req["params"]["options"].as_array().unwrap();
        let kinds: Vec<&str> = options
            .iter()
            .map(|o| o["kind"].as_str().unwrap())
            .collect();
        assert_eq!(kinds, ["allow_once", "allow_always", "reject_once"]);
        assert_eq!(options[1]["optionId"], "1");
        assert_eq!(options[1]["name"], "always");

        // no detail → no content block; no options → an empty list
        let bare = question("continue?", &[], None);
        let req = permission_request(1, "s", "a", Some(&bare));
        assert!(req["params"]["toolCall"].get("content").is_none(), "{req}");
        assert_eq!(req["params"]["options"], json!([]));
        let req = permission_request(1, "s", "a", None);
        assert_eq!(req["params"]["toolCall"]["title"], "");
    }

    #[test]
    fn option_kinds_follow_the_label_not_the_position() {
        // the three-option permission ask
        assert_eq!(option_kind("allow"), "allow_once");
        assert_eq!(option_kind("always"), "allow_always");
        assert_eq!(option_kind("deny"), "reject_once");
        // two-option asks: position 1 used to read as allow_always
        assert_eq!(option_kind("continue"), "allow_once");
        assert_eq!(option_kind("stop"), "reject_once");
        assert_eq!(option_kind("allow once"), "allow_once");
        assert_eq!(option_kind("restore"), "allow_once");
        assert_eq!(option_kind("cancel"), "reject_once");
        // elicitation-style labels: the cautious rendering
        assert_eq!(option_kind("Option B"), "reject_once");
        assert_eq!(option_kind("Approve for session"), "allow_always");
    }

    #[test]
    fn client_replies_resolve_to_in_bounds_choices_only() {
        let selected = |shape: Value| engine_choice(&shape, 3);
        // the spec shape
        assert_eq!(
            selected(json!({"result": {"outcome": {"outcome": "selected", "optionId": "1"}}})),
            1
        );
        // legacy flat shapes
        assert_eq!(
            selected(json!({"result": {"option": {"optionId": "0"}}})),
            0
        );
        assert_eq!(selected(json!({"result": {"optionId": "2"}})), 2);
        // out of bounds: the deny option, never an index the engine
        // does not have
        assert_eq!(
            selected(json!({"result": {"outcome": {"optionId": "9"}}})),
            2
        );
        assert_eq!(
            engine_choice(
                &json!({"result": {"outcome": {"outcome": "selected", "optionId": "7"}}}),
                2
            ),
            1,
            "a two-option ask denies on its last option"
        );
        // cancelled outcome, JSON-RPC error, absent and garbage ids all
        // deny — never the always-allow slot
        assert_eq!(
            selected(json!({"result": {"outcome": {"outcome": "cancelled"}}})),
            2
        );
        assert_eq!(selected(json!({"error": {"code": -32601}})), 2);
        assert_eq!(selected(json!({"result": {}})), 2);
        assert_eq!(selected(json!({"result": {"optionId": "allow"}})), 2);
        assert_eq!(
            engine_choice(&json!({}), 0),
            0,
            "no options: nothing to pick"
        );
        assert_eq!(
            client_option_id(&json!({"result": {"optionId": 1}})),
            Some(1),
            "a numeric option id parses too"
        );
    }

    #[test]
    fn mode_and_model_parameters_validate() {
        assert_eq!(parse_mode_id("ask"), Some(Mode::Ask));
        assert_eq!(parse_mode_id("dont_ask"), Some(Mode::DontAsk));
        assert_eq!(
            parse_mode_id("plan"),
            Some(Mode::Readonly),
            "legacy aliases parse"
        );
        assert_eq!(parse_mode_id("yolo"), None);
        for id in MODES.iter().map(|(id, _, _)| *id) {
            assert!(
                parse_mode_id(id).is_some(),
                "every advertised mode is settable: {id}"
            );
        }
        assert!(valid_model_selector("anthropic/claude-sonnet-5@high"));
        assert!(valid_model_selector("@fast"));
        assert!(valid_model_selector("virtual/rover"));
        assert!(!valid_model_selector("claude"));
        assert!(!valid_model_selector(""));
    }

    #[tokio::test]
    async fn cancel_denies_stranded_permission_asks() {
        let pending: Pending = Arc::default();
        let (tx, rx) = oneshot::channel();
        pending.lock().await.insert(
            10_001,
            PendingAsk {
                session: "s1".into(),
                option_count: 3,
                tx,
            },
        );
        // a different session's ask must survive
        let (tx2, mut rx2) = oneshot::channel();
        pending.lock().await.insert(
            10_002,
            PendingAsk {
                session: "s2".into(),
                option_count: 3,
                tx: tx2,
            },
        );
        deny_pending(&pending, "s1").await;
        assert_eq!(
            pending.lock().await.len(),
            1,
            "only the cancelled session's asks drain"
        );
        assert_eq!(
            rx.await.unwrap(),
            CANCELLED,
            "cancel sends the no-forward sentinel"
        );
        assert!(rx2.try_recv().is_err(), "other sessions keep waiting");
    }

    /// An in-memory ACP client over the server's stdin/stdout.
    struct Pipe {
        to_server: tokio::io::WriteHalf<tokio::io::DuplexStream>,
        from_server: tokio::io::Lines<BufReader<tokio::io::ReadHalf<tokio::io::DuplexStream>>>,
    }

    impl Pipe {
        async fn open(configs: Vec<PathBuf>, dialects: Vec<PathBuf>) -> Self {
            let (client, server) = tokio::io::duplex(256 * 1024);
            let (server_read, server_write) = tokio::io::split(server);
            tokio::spawn(async move {
                let _ = run_loop(server_read, server_write, &configs, &dialects, false).await;
            });
            let (client_read, client_write) = tokio::io::split(client);
            Self {
                to_server: client_write,
                from_server: BufReader::new(client_read).lines(),
            }
        }

        async fn send(&mut self, msg: &Value) {
            let mut line = msg.to_string();
            line.push('\n');
            self.to_server.write_all(line.as_bytes()).await.unwrap();
            self.to_server.flush().await.unwrap();
        }

        /// Next wire message, or `None` when `secs` pass in silence.
        async fn recv(&mut self, secs: u64) -> Option<Value> {
            let line =
                tokio::time::timeout(Duration::from_secs(secs), self.from_server.next_line())
                    .await
                    .ok()?
                    .ok()??;
            serde_json::from_str(&line).ok()
        }

        /// Read until the response to request `id` arrives and return it
        /// with every message that came first. `on_message` sees each
        /// of those (a server request, a notification) and may return a
        /// message to send back. Panics on a long silence — a parked
        /// turn is exactly what these tests must not let through.
        async fn response(
            &mut self,
            id: u64,
            mut on_message: impl FnMut(&Value) -> Option<Value>,
        ) -> (Value, Vec<Value>) {
            let mut before = Vec::new();
            loop {
                let msg = self
                    .recv(PATIENCE)
                    .await
                    .unwrap_or_else(|| panic!("no response to request {id}"));
                let is_response = msg.get("method").is_none() && msg["id"] == json!(id);
                if is_response {
                    return (msg, before);
                }
                if let Some(reply) = on_message(&msg) {
                    self.send(&reply).await;
                }
                before.push(msg);
            }
        }
    }

    async fn new_session(pipe: &mut Pipe, cwd: &Path) -> String {
        pipe.send(&json!({
            "jsonrpc":"2.0","id":2,"method":"session/new",
            "params":{"cwd": cwd.display().to_string()}
        }))
        .await;
        let (reply, _) = pipe.response(2, |_| None).await;
        assert!(reply.get("error").is_none(), "{reply}");
        reply["result"]["sessionId"].as_str().unwrap().to_string()
    }

    /// A session against a scripted model whose first reply is a `bash`
    /// tool call — under `mode = "ask"` that is a real permission ask.
    async fn ask_scene(tag: &str) -> (Pipe, String, PathBuf) {
        let dir = temp_dir(tag);
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let fake = crate::fake_model::bash_then_text("mkdir -p .acp-ran-dir && echo acp-ran").await;
        let overlay = dir.join("dialects.toml");
        std::fs::write(&overlay, &fake.overlay).unwrap();
        let cfg = dir.join("ka.toml");
        std::fs::write(&cfg, "model = \"test/m\"\nmode = \"ask\"\n").unwrap();
        let mut pipe = Pipe::open(vec![cfg], vec![overlay]).await;
        let session = new_session(&mut pipe, &dir).await;
        (pipe, session, dir)
    }

    fn prompt(session: &str, id: u64) -> Value {
        json!({
            "jsonrpc":"2.0","id":id,"method":"session/prompt",
            "params":{"sessionId": session, "prompt": "run it"}
        })
    }

    /// The permission request out of a message stream, panicking when
    /// it is malformed.
    fn expect_permission_request(msg: &Value) -> Value {
        assert_eq!(
            msg["method"], "session/request_permission",
            "expected the permission request, got {msg}"
        );
        let id = msg["id"].as_u64().unwrap_or_else(|| panic!("no id: {msg}"));
        let options = msg["params"]["options"].as_array().unwrap();
        let kinds: Vec<&str> = options
            .iter()
            .map(|o| o["kind"].as_str().unwrap())
            .collect();
        assert_eq!(
            kinds,
            ["allow_once", "allow_always", "allow_always", "reject_once"]
        );
        json!({"jsonrpc":"2.0","id":id,"result":{"outcome":{"outcome":"selected","optionId":"0"}}})
    }

    fn ran_tool(msg: &Value) -> bool {
        let update = &msg["params"]["update"];
        update["sessionUpdate"] == "tool_call_update"
            && update["content"][0]["content"]["text"]
                .as_str()
                .is_some_and(|t| t.contains("acp-ran"))
    }

    /// The P0 deadlock: `session/request_permission` without an `"id"`
    /// could never be answered, and the turn parked on the reply while
    /// holding the engine — every later prompt queued behind it forever.
    #[tokio::test]
    async fn permission_ask_carries_an_id_and_a_client_reply_unblocks_the_turn() {
        let (mut pipe, session, dir) = ask_scene("ask").await;
        pipe.send(&prompt(&session, 3)).await;
        let asked = std::cell::Cell::new(false);
        let ran = std::cell::Cell::new(false);
        let (reply, before) = pipe
            .response(3, |msg| {
                if msg["method"] == "session/request_permission" {
                    asked.set(true);
                    assert_eq!(msg["params"]["sessionId"], session);
                    return Some(expect_permission_request(msg));
                }
                ran.set(ran.get() || ran_tool(msg));
                None
            })
            .await;
        assert!(
            asked.get(),
            "the exec ask must reach the client: {before:?}"
        );
        assert!(ran.get(), "allowing the ask runs the tool: {before:?}");
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");

        // the turn answered, the engine still answers the next prompt
        pipe.send(&prompt(&session, 4)).await;
        let (reply, _) = pipe.response(4, |_| None).await;
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// An out-of-bounds option id (or a cancelled outcome) denies; it
    /// never reaches the engine as a bogus index and never deadlocks.
    #[tokio::test]
    async fn out_of_bounds_and_cancelled_replies_deny_without_deadlocking() {
        let (mut pipe, session, dir) = ask_scene("deny").await;
        pipe.send(&prompt(&session, 3)).await;
        let ran = std::cell::Cell::new(false);
        let (reply, _) = pipe
            .response(3, |msg| {
                if msg["method"] == "session/request_permission" {
                    expect_permission_request(msg);
                    let id = msg["id"].clone();
                    // index 9 of a three-option ask
                    return Some(json!({"jsonrpc":"2.0","id":id,"result":{"outcome":{"outcome":"selected","optionId":"9"}}}));
                }
                ran.set(ran.get() || ran_tool(msg));
                None
            })
            .await;
        assert!(!ran.get(), "an out-of-bounds reply must deny the tool");
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");

        // the spec's cancelled outcome denies the same way
        pipe.send(&prompt(&session, 4)).await;
        let ran = std::cell::Cell::new(false);
        let (reply, _) = pipe
            .response(4, |msg| {
                if msg["method"] == "session/request_permission" {
                    let id = msg["id"].clone();
                    return Some(json!({"jsonrpc":"2.0","id":id,"result":{"outcome":{"outcome":"cancelled"}}}));
                }
                ran.set(ran.get() || ran_tool(msg));
                None
            })
            .await;
        assert!(!ran.get(), "a cancelled outcome must deny the tool");
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `session/cancel` while the turn is parked on an ask: the ask is
    /// resolved locally (no `Answer` is forwarded) and the prompt
    /// answers `cancelled`.
    #[tokio::test]
    async fn cancel_unblocks_a_turn_parked_on_an_ask() {
        let (mut pipe, session, dir) = ask_scene("cancel").await;
        pipe.send(&prompt(&session, 3)).await;
        let ran = std::cell::Cell::new(false);
        let (reply, before) = pipe
            .response(3, |msg| {
                if msg["method"] == "session/request_permission" {
                    expect_permission_request(msg);
                    return Some(json!({
                        "jsonrpc":"2.0","method":"session/cancel",
                        "params":{"sessionId": session}
                    }));
                }
                ran.set(ran.get() || ran_tool(msg));
                None
            })
            .await;
        assert!(
            !ran.get(),
            "a cancelled ask never runs the tool: {before:?}"
        );
        assert!(
            before.iter().any(|m| m.to_string().contains("aborted")),
            "cancel must abort the parked ask: {before:?}"
        );
        assert!(
            matches!(
                reply["result"]["stopReason"].as_str(),
                Some("cancelled" | "end_turn")
            ),
            "{reply}"
        );
        assert!(
            !before
                .iter()
                .any(|m| m.to_string().contains("no pending question")),
            "cancel must not forward an Answer for the aborted ask: {before:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// The response goes out on `Idle`, so a stop-hook note emitted
    /// after `TurnFinished` lands with its own prompt instead of
    /// leaking into the next one.
    #[tokio::test]
    async fn post_turn_note_lands_with_its_own_prompt() {
        let dir = temp_dir("stop-hook");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let fake = crate::fake_model::start(&[
            crate::fake_model::text("first"),
            crate::fake_model::text("second"),
        ])
        .await;
        let overlay = dir.join("dialects.toml");
        std::fs::write(&overlay, &fake.overlay).unwrap();
        let cfg = dir.join("ka.toml");
        std::fs::write(
            &cfg,
            "model = \"test/m\"\n[[hooks]]\nevent = \"stop\"\ncommand = \"echo '{\\\"note\\\":\\\"acp-stop-note\\\"}'\"\n",
        )
        .unwrap();
        let mut pipe = Pipe::open(vec![cfg], vec![overlay]).await;
        let session = new_session(&mut pipe, &dir).await;
        pipe.send(&prompt(&session, 3)).await;
        let (reply, before) = pipe.response(3, |_| None).await;
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
        let notes: Vec<&str> = before
            .iter()
            .filter(|m| m["method"] == "session/update")
            .filter_map(|m| m["params"]["update"]["content"]["text"].as_str())
            .collect();
        assert!(
            notes.iter().any(|t| t.contains("acp-stop-note")),
            "the stop-hook note belongs to the prompt that fired it: {before:?}"
        );
        // and nothing of that turn trails into the next prompt
        pipe.send(&prompt(&session, 4)).await;
        let (reply, before) = pipe.response(4, |_| None).await;
        assert_eq!(reply["result"]["stopReason"], "end_turn", "{reply}");
        assert_eq!(
            before
                .iter()
                .filter(|m| m.to_string().contains("acp-stop-note"))
                .count(),
            1,
            "only the second turn's own stop note: {before:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// Drive the loop over in-memory duplexes: initialize → session/new
    /// → session/prompt; collect output until the prompt response
    /// arrives and assert session/update notifications were streamed.
    #[tokio::test]
    async fn acp_loop_serves_prompt_over_pipe() {
        let dir = temp_dir("pipe");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let fake = crate::fake_model::start(&[crate::fake_model::text("hello from pipe")]).await;
        let overlay = dir.join("dialects.toml");
        std::fs::write(&overlay, &fake.overlay).unwrap();
        let cfg = dir.join("ka.toml");
        std::fs::write(&cfg, "model = \"test/m\"\n").unwrap();
        let mut pipe = Pipe::open(vec![cfg], vec![overlay]).await;
        pipe.send(&json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}))
            .await;
        let (init, _) = pipe.response(1, |_| None).await;
        assert_eq!(
            init["result"]["agentCapabilities"]["modes"]
                .as_array()
                .unwrap()
                .len(),
            5
        );

        // the canned engine (no model configured)
        let session = new_session(&mut pipe, &dir).await;
        pipe.send(&prompt(&session, 3)).await;
        let (reply, before) = pipe.response(3, |_| None).await;
        assert!(
            before.iter().any(|m| m["method"] == "session/update"),
            "updates must stream: {before:?}"
        );
        assert!(
            matches!(
                reply["result"]["stopReason"].as_str(),
                Some("end_turn") | Some("refusal")
            ),
            "{reply}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// A session shows up on `ka board` under its real strand id, and
    /// `session/delete` releases it (marker gone, slot freed).
    #[tokio::test]
    async fn session_set_mode_set_model_list_and_delete_round_trip() {
        let dir = temp_dir("methods");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let mut pipe = Pipe::open(Vec::new(), Vec::new()).await;
        let session = new_session(&mut pipe, &dir).await;
        assert_eq!(session, "s1");

        // live marker: migrated off the label onto the real strand id
        let live = crate::board::collect_sessions(&ka_strand::presence::live_dir(), false).unwrap();
        assert_eq!(live.len(), 1, "{live:?}");
        assert_eq!(live[0].pid, std::process::id());
        assert_ne!(
            live[0].strand_id, "s1",
            "the marker names the strand, not the label"
        );
        assert_eq!(live[0].cwd, dir.display().to_string());

        // set_mode: acknowledged, and the change is announced
        pipe.send(&json!({"jsonrpc":"2.0","id":3,"method":"session/set_mode",
            "params":{"sessionId": session, "modeId": "accept_edits"}}))
            .await;
        let (reply, before) = pipe.response(3, |_| None).await;
        assert_eq!(reply["result"], json!({}), "{reply}");
        assert!(
            before.iter().any(
                |m| m["params"]["update"]["sessionUpdate"] == "current_mode_update"
                    && m["params"]["update"]["currentModeId"] == "accept_edits"
            ),
            "{before:?}"
        );
        // unknown mode / unknown session / bad selector are parameter errors
        for (id, method, params) in [
            (
                4,
                "session/set_mode",
                json!({"sessionId": session, "modeId": "yolo"}),
            ),
            (
                5,
                "session/set_mode",
                json!({"sessionId": "nope", "modeId": "ask"}),
            ),
            (
                6,
                "session/set_model",
                json!({"sessionId": session, "model": "claude"}),
            ),
            (7, "session/set_model", json!({"sessionId": session})),
        ] {
            pipe.send(&json!({"jsonrpc":"2.0","id":id,"method":method,"params":params}))
                .await;
            let (reply, _) = pipe.response(id, |_| None).await;
            assert_eq!(reply["error"]["code"], -32602, "{reply}");
        }

        // set_model: a well-formed selector is applied
        pipe.send(&json!({"jsonrpc":"2.0","id":8,"method":"session/set_model",
            "params":{"sessionId": session, "model": "test/m@high"}}))
            .await;
        let (reply, _) = pipe.response(8, |_| None).await;
        assert_eq!(reply["result"], json!({}), "{reply}");

        // list: the in-memory session with its cwd
        pipe.send(&json!({"jsonrpc":"2.0","id":9,"method":"session/list","params":{}}))
            .await;
        let (reply, _) = pipe.response(9, |_| None).await;
        assert_eq!(
            reply["result"]["sessions"],
            json!([{"sessionId": "s1", "cwd": dir.display().to_string()}]),
            "{reply}"
        );
        // cwd filter
        pipe.send(&json!({"jsonrpc":"2.0","id":10,"method":"session/list",
            "params":{"cwd": "/definitely/not/here"}}))
            .await;
        let (reply, _) = pipe.response(10, |_| None).await;
        assert_eq!(reply["result"]["sessions"], json!([]), "{reply}");

        // delete: gone from the list, its id no longer promptable, the
        // live marker released
        pipe.send(&json!({"jsonrpc":"2.0","id":11,"method":"session/delete",
            "params":{"sessionId": session}}))
            .await;
        let (reply, _) = pipe.response(11, |_| None).await;
        assert_eq!(reply["result"], json!({}), "{reply}");
        pipe.send(&json!({"jsonrpc":"2.0","id":12,"method":"session/list","params":{}}))
            .await;
        let (reply, _) = pipe.response(12, |_| None).await;
        assert_eq!(reply["result"]["sessions"], json!([]), "{reply}");
        pipe.send(&prompt(&session, 13)).await;
        let (reply, _) = pipe.response(13, |_| None).await;
        assert_eq!(reply["error"]["code"], -32602, "{reply}");
        let live_dir = ka_strand::presence::live_dir();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            if crate::board::collect_sessions(&live_dir, false)
                .unwrap()
                .is_empty()
            {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "session/delete must release the live marker"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `session/load` resumes a strand from disk: the bootstrap replay
    /// reaches the client before the load answers, and the session is
    /// listed with its title.
    #[tokio::test]
    async fn session_load_replays_history_and_lists_the_session() {
        let dir = temp_dir("load");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let mut strand = ka_strand::StrandFile::create(&dir, None).unwrap();
        strand
            .append(ka_strand::Record::Message {
                id: ka_strand::new_record_id(),
                role: ka_strand::Role::User,
                content: "the earlier question".to_string(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            })
            .unwrap();
        let summary = ka_strand::list(&dir).unwrap().remove(0);
        let prefix = summary.id.chars().take(4).collect::<String>();

        let mut pipe = Pipe::open(Vec::new(), Vec::new()).await;
        pipe.send(&json!({"jsonrpc":"2.0","id":2,"method":"session/load",
            "params":{"sessionId": prefix, "cwd": dir.display().to_string()}}))
            .await;
        let (reply, before) = pipe.response(2, |_| None).await;
        assert!(reply.get("error").is_none(), "{reply}");
        assert_eq!(reply["result"]["sessionId"], summary.id, "{reply}");
        assert!(
            before.iter().any(
                |m| m["params"]["update"]["sessionUpdate"] == "user_message_chunk"
                    && m["params"]["update"]["content"]["text"] == "the earlier question"
            ),
            "the replay precedes the load response: {before:?}"
        );

        pipe.send(&json!({"jsonrpc":"2.0","id":3,"method":"session/list","params":{}}))
            .await;
        let (reply, _) = pipe.response(3, |_| None).await;
        assert_eq!(
            reply["result"]["sessions"],
            json!([{
                "sessionId": summary.id,
                "cwd": dir.display().to_string(),
                "title": "the earlier question",
            }]),
            "{reply}"
        );
        // a second load of the same strand reuses the engine
        pipe.send(&json!({"jsonrpc":"2.0","id":4,"method":"session/load",
            "params":{"sessionId": prefix, "cwd": dir.display().to_string()}}))
            .await;
        let (reply, _) = pipe.response(4, |_| None).await;
        assert_eq!(reply["result"]["sessionId"], summary.id, "{reply}");

        // unknown strand
        pipe.send(&json!({"jsonrpc":"2.0","id":5,"method":"session/load",
            "params":{"sessionId": "zzzz-nope", "cwd": dir.display().to_string()}}))
            .await;
        let (reply, _) = pipe.response(5, |_| None).await;
        assert_eq!(reply["error"]["code"], -32602, "{reply}");
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// A broken --config surfaces as an rpc error on session/new instead
    /// of a silently defaulted engine.
    #[tokio::test]
    async fn bad_config_errors_session_new() {
        let dir = temp_dir("cfg");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("bad.toml");
        std::fs::write(&bad, "[tui]\nunknown_key = 1\n").unwrap();
        let mut pipe = Pipe::open(vec![bad], Vec::new()).await;
        pipe.send(&json!({"jsonrpc":"2.0","id":2,"method":"session/new","params":{}}))
            .await;
        let (reply, _) = pipe.response(2, |_| None).await;
        assert!(
            reply["error"]["message"]
                .as_str()
                .unwrap()
                .contains("config"),
            "{reply}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A broken `--dialects` overlay fails the server up front instead
    /// of silently falling back to the embedded catalog.
    #[tokio::test]
    async fn broken_catalog_overlay_fails_the_server() {
        let dir = temp_dir("overlay");
        let bad = dir.join("dialects.toml");
        std::fs::write(&bad, "[dialect]\n\"test/m\" = {}\n").unwrap();
        let err = run_loop(
            tokio::io::empty(),
            tokio::io::sink(),
            &[],
            std::slice::from_ref(&bad),
            false,
        )
        .await
        .unwrap_err();
        assert!(err.contains("catalog overlay failed"), "{err}");
        assert!(err.contains("dialects.toml"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A server never trusts a project implicitly: an untrusted
    /// project's .ka/ka.toml must not load. A strict-TOML error in it
    /// would otherwise fail session/new — success proves it was skipped.
    #[tokio::test]
    async fn untrusted_project_config_is_skipped() {
        let dir = temp_dir("trust");
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::create_dir_all(dir.join(".ka")).unwrap();
        std::fs::write(dir.join(".ka/ka.toml"), "[tui]\nunknown_key = 1\n").unwrap();
        let mut pipe = Pipe::open(Vec::new(), Vec::new()).await;
        let session = new_session(&mut pipe, &dir).await;
        assert!(!session.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// ACP `initialize` negotiates both `protocolVersion: 1` and
    /// `protocolVersion: 2` gracefully while advertising v1 + v2 preview
    /// capabilities and keeping v1 wire compatibility intact.
    #[tokio::test]
    async fn initialize_accepts_protocol_v1_and_v2() {
        let (mut to_server, server_stdin) = tokio::io::duplex(64 * 1024);
        let (from_server, server_stdout) = tokio::io::duplex(64 * 1024);
        tokio::spawn(async move {
            let _ = run_loop(server_stdin, server_stdout, &[], &[], false).await;
        });
        let mut reader = BufReader::new(from_server);
        let mut line = String::new();

        // v1 request
        to_server
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":1}}\n",
            )
            .await
            .unwrap();
        to_server.flush().await.unwrap();
        line.clear();
        reader.read_line(&mut line).await.unwrap();
        let v1: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v1["id"], json!(1));
        assert_eq!(v1["result"]["protocolVersion"], json!(1));
        assert_eq!(v1["result"]["supportedProtocolVersions"], json!([1, 2]));
        assert_eq!(
            v1["result"]["agentCapabilities"]["loadSession"],
            json!(true)
        );
        assert_eq!(
            v1["result"]["agentCapabilities"]["acpV2Preview"]["supported"],
            json!(true)
        );

        // v2 request
        to_server
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"initialize\",\"params\":{\"protocolVersion\":2}}\n",
            )
            .await
            .unwrap();
        to_server.flush().await.unwrap();
        line.clear();
        reader.read_line(&mut line).await.unwrap();
        let v2: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v2["id"], json!(2));
        assert_eq!(v2["result"]["protocolVersion"], json!(2));
        assert_eq!(v2["result"]["supportedProtocolVersions"], json!([1, 2]));
        assert_eq!(
            v2["result"]["agentCapabilities"]["acpV2Preview"]["harnessHosting"],
            json!(true)
        );
    }
}
