//! `ka serve`: HTTP/SSE server mode. Hand-rolled HTTP/1.1 on a tokio
//! TcpListener (request line + headers + Content-Length body, one
//! connection per request). Routes:
//!
//! - `GET /health` → `{"ok":true}`
//! - `POST /sessions` → spawn an engine → `{"id":"<32 hex chars>"}`;
//!   optional body `{"resume":"latest"}` or `{"resume":"<strand id/prefix/name>"}`
//!   attaches to a strand on disk (replayed over SSE)
//! - `GET /sessions` → `[{"id","busy","attached","title","name",
//!   "strand_id","pending_ask"}, …]`
//! - `GET /sessions/{id}` → `{"id","busy","attached","title","name",
//!   "strand_id","pending_ask"}` — `pending_ask` is the permission
//!   ask the engine is parked on (`{"id","questions"}`), or `null`
//! - `POST /sessions/{id}/prompt` `{"text":...,"schema":...}` → queues
//!   the turn → `{"ok":true}` (the single writer path — observers have
//!   no write route)
//! - `POST /sessions/{id}/answer` `{"id":"<ask id>","choice":<usize>}`
//!   (or `{"id":...,"answer":"allow"}`) → answers the pending ask →
//!   `{"ok":true}`; 409 when nothing is pending or the id is stale,
//!   400 for an out-of-bounds choice or unknown answer. An optional
//!   `"edited_args"` object replaces the call's arguments before an
//!   approving answer runs (the engine re-validates them fail-closed);
//!   the parked ask's questions carry the current arguments as `args`
//! - `POST /sessions/{id}/steer` `{"text":...}` → queues the text for
//!   the next tool-batch boundary (`Command::Steer`) → `{"ok":true}`
//! - `POST /sessions/{id}/abort` → aborts the turn → `{"ok":true}`
//! - `DELETE /sessions/{id}` → retires an idle session (409 while a
//!   turn runs): the engine ends, subscribers drop, and the
//!   `MAX_SESSIONS` slot is free again
//! - `GET /sessions/{id}/events` → SSE stream of ka events as
//!   `data:` NDJSON lines, each with an `id:` sequence number. Up to
//!   `MAX_SUBSCRIBERS_PER_SESSION` concurrent subscribers per session
//!   (roadmap 9.6: observe-only multi-client); `Last-Event-ID` replays
//!   the per-session ring buffer from the next event. Presence changes
//!   broadcast a `{"type":"presence", ...}` event so attached clients
//!   (and the attach UI) can show `busy · N attached`.
//!
//! Every POST body must carry `Content-Type: application/json`
//! (415 otherwise) — the header is what forces a CORS preflight, so a
//! web page cannot drive the loopback server. `Host`, `Origin`, and
//! `Content-Length` may appear at most once (400 otherwise): two of
//! any of them is a request-smuggling shape. Session creation is
//! capped at `MAX_SESSIONS` (429) and concurrent connections at
//! `MAX_CONCURRENT_CONNECTIONS` (503).
//!
//! Every session registers a `ka board` live marker carrying its
//! `serve_url`, so `ka board` lists serve sessions and Enter attaches
//! to them read-only.
//!
//! `--token T` enables bearer-token auth on every route; without it the
//! server binds loopback only (refused otherwise). Both ends honor the
//! `KA_SERVE_TOKEN` env var as the token fallback.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use ka_dialect::Catalog;
use ka_engine::{StrandChoice, spawn_full};
use ka_protocol::{AskId, AskQuestion, Command, ErrorClass, Event};
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;
use tokio::sync::{Mutex, mpsc};

/// How many recent engine events each session keeps for late
/// subscribers / reconnects. The startup `Event::Replay` is pinned in
/// addition to this cap (never evicted), so a fresh attach always sees
/// full history no matter how busy the session has been.
const RING_CAP: usize = 512;

/// Maximum concurrent TCP connections accepted by `ka serve`.
const MAX_CONCURRENT_CONNECTIONS: usize = 64;

/// Maximum live sessions kept in memory.
const MAX_SESSIONS: usize = 32;

/// Maximum concurrent SSE subscribers per session.
const MAX_SUBSCRIBERS_PER_SESSION: usize = 16;

/// Monotonic session creation order (for stable `GET /sessions` sorting);
/// session IDs themselves are CSPRNG hex strings, never sequential.
static SESSION_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a 128-bit random hex session ID (32 lowercase hex chars)
/// from the OS CSPRNG — on every platform, Windows included (the old
/// fallback hashed `RandomState`, which is not a CSPRNG). `None` when
/// the OS refuses entropy: a session id must never be predictable, so
/// creation fails instead.
fn new_session_id() -> Option<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).ok()?;
    Some(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Constant-time byte slice equality (prevents timing leaks on bearer tokens).
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// True iff `host` (with optional `:port`) is a loopback host (`127.0.0.1`,
/// `localhost`, or `[::1]`).
fn is_loopback_host(host: &str) -> bool {
    let host = host.trim();
    if let Some(rest) = host.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if addr != "::1" {
            return false;
        }
        return match after.strip_prefix(':') {
            None => after.is_empty(),
            Some(port) => !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()),
        };
    }
    let (name, port) = match host.split_once(':') {
        Some((n, p)) => (n, Some(p)),
        None => (host, None),
    };
    if let Some(p) = port {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1"
}

/// True iff `origin` is an `http://` or `https://` origin whose authority
/// host is loopback (`127.0.0.1`, `localhost`, `[::1]`). Rejects `null`,
/// `file://`, userinfo (`@`), and any non-loopback host.
fn is_loopback_origin(origin: &str) -> bool {
    let rest = origin
        .trim()
        .strip_prefix("http://")
        .or_else(|| origin.trim().strip_prefix("https://"));
    let Some(rest) = rest else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    if authority.contains('@') {
        return false;
    }
    is_loopback_host(authority)
}

/// True iff `ip` is a loopback address (including IPv4-mapped IPv6
/// loopback `::ffff:127.0.0.0/8`).
fn is_loopback_peer(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_loopback(),
        std::net::IpAddr::V6(v6) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    }
}

/// Validate an unauthenticated loopback request: verify the actual TCP peer
/// IP first (so forged `Host: 127.0.0.1` from non-loopback peers is rejected
/// with 403), then enforce `Host` (DNS rebinding) and `Origin` (CSRF) checks.
fn check_unauth_loopback_request(
    peer_ip: std::net::IpAddr,
    host: Option<&str>,
    origin: Option<&str>,
) -> Result<(), &'static str> {
    if !is_loopback_peer(peer_ip) {
        return Err(r#"{"error":"forbidden peer"}"#);
    }
    if host.is_some_and(|h| !is_loopback_host(h)) {
        return Err(r#"{"error":"forbidden host"}"#);
    }
    if origin.is_some_and(|o| !is_loopback_origin(o)) {
        return Err(r#"{"error":"forbidden origin"}"#);
    }
    Ok(())
}

/// The permission ask a session's engine is parked on.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct PendingAsk {
    /// Engine ask id — what `POST /sessions/{id}/answer` must echo.
    id: String,
    /// The questions posed (options are index-referenced by `choice`).
    questions: Vec<AskQuestion>,
}

struct Session {
    created_order: u64,
    /// The engine's command sender. `None` once the session was
    /// deleted: the channel closes when the last in-flight handler
    /// drops its clone, and the engine ends with it.
    commands: Mutex<Option<mpsc::Sender<Command>>>,
    /// Fan-out to every SSE subscriber (plus the ring buffer writer);
    /// each payload carries the event's own seq.
    broadcast: tokio::sync::broadcast::Sender<(u64, Event)>,
    /// (seq, event) ring of recent events for replay.
    ring: Mutex<Vec<(u64, Event)>>,
    /// Highest sequence number emitted for this session.
    seq: AtomicU64,
    /// Live SSE subscribers right now (presence).
    attached: AtomicUsize,
    /// A turn is in flight (TurnStarted seen, Idle not yet).
    busy: AtomicBool,
    /// Last known title (for `GET /sessions` listings).
    title: Mutex<String>,
    /// Memorable strand name (`ka --session <name>`), when the session
    /// resumed a named strand.
    name: String,
    /// Strand id the engine announced at bootstrap (`Event::SessionInfo`).
    strand_id: Mutex<String>,
    /// The ask the engine is parked on, if any.
    pending_ask: Mutex<Option<PendingAsk>>,
    /// Prompts accepted since the forwarder's last poll → `record_prompt`.
    prompts: mpsc::UnboundedSender<String>,
    /// Set by `DELETE`: subscribers drop after the next event.
    closed: AtomicBool,
}

impl Session {
    fn snapshot(&self) -> (bool, usize) {
        (
            self.busy.load(Ordering::Relaxed),
            self.attached.load(Ordering::Relaxed),
        )
    }

    /// A clone of the engine's command sender; `None` once the session
    /// was deleted.
    async fn commands(&self) -> Option<mpsc::Sender<Command>> {
        self.commands.lock().await.clone()
    }

    /// The public view of one session (`GET /sessions` items and
    /// `GET /sessions/{id}`).
    async fn info(&self, id: &str) -> Value {
        json!({
            "id": id,
            "busy": self.busy.load(Ordering::Relaxed),
            "attached": self.attached.load(Ordering::Relaxed),
            "title": *self.title.lock().await,
            "name": self.name,
            "strand_id": *self.strand_id.lock().await,
            "pending_ask": *self.pending_ask.lock().await,
        })
    }

    fn broadcast_presence(&self) {
        let (busy, attached) = self.snapshot();
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let _ = self.broadcast.send((seq, presence_event(busy, attached)));
    }

    /// Engine stream closed mid-turn: `/sessions` must not report
    /// busy forever — clear and publish one last presence.
    fn close_fixup(&self) {
        if self.busy.swap(false, Ordering::Relaxed) {
            self.broadcast_presence();
        }
    }

    /// `DELETE /sessions/{id}`: close the engine's command channel (the
    /// engine runs `session_end` and its event stream ends, which ends
    /// the forwarder and drops the live marker), then tell every
    /// subscriber to drop after this last event.
    async fn retire(&self) {
        self.commands.lock().await.take();
        self.closed.store(true, Ordering::Relaxed);
        let seq = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let _ = self.broadcast.send((
            seq,
            Event::Error {
                class: ErrorClass::Internal,
                retryable: false,
                message: "session deleted".to_string(),
            },
        ));
    }
}

/// The synthetic presence event (roadmap 9.6). Additive on the wire;
/// surfaces that predate it ignore it.
fn presence_event(busy: bool, attached: usize) -> Event {
    Event::Presence { busy, attached }
}

/// Entry: bind and serve until the process is stopped.
pub async fn run(
    addr: &str,
    token: Option<String>,
    configs: &[PathBuf],
    dialects: &[PathBuf],
    discovery: bool,
) -> Result<ExitCode, String> {
    // env fallback, mirroring `ka attach` so KA_SERVE_TOKEN works on
    // both ends of the connection
    let token = token.or_else(|| {
        std::env::var("KA_SERVE_TOKEN")
            .ok()
            .filter(|t| !t.is_empty())
    });
    // doc-enforced invariant: an unauthenticated server may only bind
    // a loopback address
    if token.is_none() && !binds_loopback(addr)? {
        return Err(format!(
            "refusing to bind {addr} without a token: pass --token \
             (or set KA_SERVE_TOKEN) to serve on a non-loopback address"
        ));
    }
    // the full catalog — embedded + `--dialects` overlays (+ local
    // discovery) — built before binding: a broken overlay fails the
    // command instead of every session silently defaulting
    let catalog = crate::build_catalog(dialects, discovery).await?;
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .map_err(|e| format!("bind {addr}: {e}"))?;
    if let Ok(local) = listener.local_addr() {
        ka_sandbox::register_control_port(local.port());
    }
    eprintln!("ka serve listening on {addr}");
    serve(listener, token, configs.to_vec(), Arc::new(catalog), None).await;
    Ok(ExitCode::SUCCESS)
}

/// Does every address `host:port` resolves to lie on loopback?
fn binds_loopback(addr: &str) -> Result<bool, String> {
    use std::net::ToSocketAddrs;
    let addrs: Vec<_> = addr
        .to_socket_addrs()
        .map_err(|e| format!("resolve {addr}: {e}"))?
        .collect();
    Ok(!addrs.is_empty() && addrs.iter().all(|sa| sa.ip().is_loopback()))
}

async fn serve(
    listener: tokio::net::TcpListener,
    token: Option<String>,
    configs: Vec<PathBuf>,
    catalog: Arc<Catalog>,
    base: Option<ka_engine::config::Config>,
) {
    // CVE-2026-82533: record the bound control-plane port so sandboxed
    // bash children cannot curl loopback to drive this server.
    if let Ok(local) = listener.local_addr() {
        ka_sandbox::register_control_port(local.port());
    }
    // what `ka board` attaches to: the live markers carry this URL
    let serve_url = listener
        .local_addr()
        .map(|local| format!("http://{local}"))
        .ok();
    let serve_url = Arc::new(serve_url);
    let configs = Arc::new(configs);
    let base = Arc::new(base);
    let sessions: Arc<Mutex<std::collections::HashMap<String, Arc<Session>>>> = Arc::default();
    let conn_sem = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNECTIONS));
    let mut next_id = 0u64;
    loop {
        let Ok((socket, peer_addr)) = listener.accept().await else {
            return;
        };
        let Ok(permit) = conn_sem.clone().try_acquire_owned() else {
            // answer instead of dropping: a silent close looks like a hang
            tokio::spawn(async move {
                let mut socket = socket;
                let body = r#"{"error":"too many connections"}"#;
                let resp = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                    body.len()
                );
                let _ = socket.write_all(resp.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
            continue;
        };
        next_id += 1;
        tokio::spawn(handle_connection(
            socket,
            peer_addr,
            Arc::clone(&sessions),
            token.clone(),
            Arc::clone(&configs),
            Arc::clone(&catalog),
            Arc::clone(&base),
            Arc::clone(&serve_url),
            next_id,
            permit,
        ));
    }
}

struct Request {
    method: String,
    path: String,
    last_event_id: Option<u64>,
    bearer: Option<String>,
    origin: Option<String>,
    host: Option<String>,
    content_type: Option<String>,
    body: Vec<u8>,
}

/// Why a request was refused before routing.
enum Refused {
    /// The peer went away, stalled, or sent an unreadable request:
    /// nothing to answer.
    Drop,
    /// A readable request this server will not parse leniently:
    /// answer 400 with the reason.
    BadRequest(&'static str),
}

/// Case-insensitive RFC 9110 header lookup in the request head (skipping
/// the request line): the value of the FIRST matching line.
fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case(name).then(|| v.trim())
    })
}

/// How many header lines carry `name` (case-insensitive).
fn header_count(head: &str, name: &str) -> usize {
    head.lines()
        .skip(1)
        .filter(|l| {
            l.split_once(':')
                .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case(name))
        })
        .count()
}

/// The headers a request may carry at most once. Two `Host`s, two
/// `Origin`s, or two `Content-Length`s are request-smuggling shapes: a
/// front proxy and this server could disagree on which one applies, so
/// the request is refused whole rather than parsed first-match.
fn duplicated_header(head: &str) -> Option<&'static str> {
    ["Host", "Origin", "Content-Length"]
        .into_iter()
        .find(|name| header_count(head, name) > 1)
}

/// Read one request: bounded (1 MB), total-deadline-guarded (15 s across
/// all reads), UTF-8 tolerant in the body, Content-Length parsed from
/// the head only, duplicate `Host`/`Origin`/`Content-Length` refused.
async fn read_request(socket: &mut tokio::net::TcpStream) -> Result<Request, Refused> {
    use tokio::io::AsyncReadExt;
    /// One request (headers + body) may not exceed this.
    const MAX_REQUEST: usize = 1024 * 1024;
    /// Total time allowed to receive the entire request (slowloris bound).
    const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

    let deadline = tokio::time::Instant::now() + READ_TIMEOUT;
    // byte-exact head boundary hoisted out of the loop: lossy-converted
    // head text must never be used to index the raw buffer
    let mut head_end;
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 8192];
    loop {
        if buf.len() > MAX_REQUEST {
            return Err(Refused::Drop);
        }
        let n = match tokio::time::timeout_at(deadline, socket.read(&mut tmp)).await {
            Err(_) => return Err(Refused::Drop), // total read deadline exceeded
            Ok(Ok(0)) | Ok(Err(_)) => return Err(Refused::Drop),
            Ok(Ok(n)) => n,
        };
        buf.extend_from_slice(&tmp[..n]);
        // the head boundary is a BYTE pattern: the body may be non-UTF8
        let Some(end) = find_subslice(&buf, b"\r\n\r\n") else {
            continue;
        };
        head_end = end;
        // Content-Length is taken from the HEAD only — a body line
        // containing `content-length:` must not stall the read
        let head = String::from_utf8_lossy(&buf[..head_end]);
        if let Some(name) = duplicated_header(&head) {
            return Err(Refused::BadRequest(match name {
                "Host" => "duplicate Host header",
                "Origin" => "duplicate Origin header",
                _ => "duplicate Content-Length header",
            }));
        }
        let cl = header_value(&head, "content-length")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        if cl > MAX_REQUEST {
            return Err(Refused::Drop);
        }
        if buf.len() >= head_end + 4 + cl {
            break;
        }
    }
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let body = buf[head_end + 4..].to_vec();
    let mut lines = head.lines();
    let Some(request_line) = lines.next() else {
        return Err(Refused::Drop);
    };
    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(path)) = (parts.next(), parts.next()) else {
        return Err(Refused::Drop);
    };
    let last_event_id = header_value(&head, "last-event-id").and_then(|v| v.parse::<u64>().ok());
    let bearer = header_value(&head, "authorization").and_then(|v| {
        let (scheme, tok) = v.split_once(char::is_whitespace)?;
        scheme
            .eq_ignore_ascii_case("bearer")
            .then(|| tok.trim().to_string())
    });
    let origin = header_value(&head, "origin").map(str::to_string);
    let host = header_value(&head, "host").map(str::to_string);
    let content_type = header_value(&head, "content-type").map(str::to_string);
    Ok(Request {
        method: method.to_string(),
        path: path.to_string(),
        last_event_id,
        bearer,
        origin,
        host,
        content_type,
        body,
    })
}

#[allow(clippy::too_many_arguments)]
async fn handle_connection(
    mut socket: tokio::net::TcpStream,
    peer_addr: std::net::SocketAddr,
    sessions: Arc<Mutex<std::collections::HashMap<String, Arc<Session>>>>,
    token: Option<String>,
    configs: Arc<Vec<PathBuf>>,
    catalog: Arc<Catalog>,
    base: Arc<Option<ka_engine::config::Config>>,
    serve_url: Arc<Option<String>>,
    _conn_id: u64,
    _permit: tokio::sync::OwnedSemaphorePermit,
) {
    let req = match read_request(&mut socket).await {
        Ok(req) => req,
        Err(Refused::Drop) => return,
        Err(Refused::BadRequest(reason)) => {
            respond(&mut socket, 400, &json!({ "error": reason }).to_string()).await;
            return;
        }
    };

    // bearer token gate (constant-time comparison)
    if let Some(expected) = &token {
        let ok = req
            .bearer
            .as_deref()
            .is_some_and(|got| ct_eq(got.as_bytes(), expected.as_bytes()));
        if !ok {
            respond(&mut socket, 401, r#"{"error":"unauthorized"}"#).await;
            return;
        }
    } else {
        // Unauthenticated loopback mode: verify the actual TCP peer IP
        // (not just the Host header) and defend against DNS rebinding
        // (Host) and cross-origin browser-to-localhost CSRF (Origin).
        if let Err(body) = check_unauth_loopback_request(
            peer_addr.ip(),
            req.host.as_deref(),
            req.origin.as_deref(),
        ) {
            respond(&mut socket, 403, body).await;
            return;
        }
    }

    let json_ok = req.content_type.as_deref().is_some_and(|ct| {
        ct.trim()
            .to_ascii_lowercase()
            .starts_with("application/json")
    });

    if req.path == "/sessions" {
        match req.method.as_str() {
            "POST" if json_ok => {
                create_session(
                    &mut socket,
                    &sessions,
                    &req.body,
                    &configs,
                    &catalog,
                    &base,
                    &serve_url,
                )
                .await;
            }
            "POST" => {
                respond(
                    &mut socket,
                    415,
                    r#"{"error":"content-type must be application/json"}"#,
                )
                .await;
            }
            "GET" => list_sessions(&mut socket, &sessions).await,
            _ => respond(&mut socket, 404, r#"{"error":"not found"}"#).await,
        }
        return;
    }
    if let Some(rest) = req.path.strip_prefix("/sessions/") {
        let (id, action) = rest.split_once('/').unwrap_or((rest, ""));
        let session = sessions.lock().await.get(id).cloned();
        let Some(session) = session else {
            respond(&mut socket, 404, r#"{"error":"no such session"}"#).await;
            return;
        };
        match (req.method.as_str(), action) {
            ("POST", "prompt" | "answer" | "steer" | "abort") if !json_ok => {
                respond(
                    &mut socket,
                    415,
                    r#"{"error":"content-type must be application/json"}"#,
                )
                .await;
            }
            ("POST", "prompt") => prompt(&mut socket, &session, &req.body).await,
            ("POST", "answer") => answer(&mut socket, &session, &req.body).await,
            ("POST", "steer") => steer(&mut socket, &session, &req.body).await,
            ("POST", "abort") => abort(&mut socket, &session).await,
            ("DELETE", "") => delete(&mut socket, &sessions, id, &session).await,
            ("GET", "events") => stream_events(socket, &session, req.last_event_id).await,
            ("GET", "") => {
                let body = session.info(id).await.to_string();
                respond(&mut socket, 200, &body).await;
            }
            _ => respond(&mut socket, 404, r#"{"error":"not found"}"#).await,
        }
        return;
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => respond(&mut socket, 200, r#"{"ok":true}"#).await,
        _ => respond(&mut socket, 404, r#"{"error":"not found"}"#).await,
    }
}

/// `POST /sessions`: spawn an engine, start the forwarder, respond id.
#[allow(clippy::too_many_arguments)]
async fn create_session(
    socket: &mut tokio::net::TcpStream,
    sessions: &Arc<Mutex<std::collections::HashMap<String, Arc<Session>>>>,
    body: &[u8],
    configs: &[PathBuf],
    catalog: &Catalog,
    base: &Option<ka_engine::config::Config>,
    serve_url: &Option<String>,
) {
    // optional body: {"resume": "latest" | "<strand id/prefix/name>"}
    // (absent = fresh session, today's behavior)
    let resume = std::str::from_utf8(body)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(t).ok())
        .and_then(|v| {
            v.get("resume").map(|r| match r.as_str() {
                Some(s) => Ok(s.to_string()),
                None => Err("resume must be a string".to_string()),
            })
        })
        .transpose();
    let resume = match resume {
        Ok(r) => r,
        Err(e) => {
            respond(socket, 400, &json!({ "error": e }).to_string()).await;
            return;
        }
    };
    let (choice, name) = match resume.as_deref() {
        None => (StrandChoice::New, None),
        Some("latest") => {
            let name = std::env::current_dir()
                .ok()
                .and_then(|cwd| ka_strand::latest(&cwd).ok().flatten())
                .and_then(|s| s.name);
            (StrandChoice::Latest, name)
        }
        Some(id) => match resolve_strand(id) {
            Ok(resolved) => resolved,
            Err(e) => {
                respond(socket, 400, &json!({ "error": e }).to_string()).await;
                return;
            }
        },
    };
    let cfg = match base {
        // forced base (tests): hermetic — the machine's own
        // ~/.config/ka (model, keys, mode) must never reach a test
        // session, or "canned engine" turns become real network calls
        Some(base) => base.clone(),
        None => {
            match crate::load_surface_config(configs, &std::env::current_dir().unwrap_or_default())
            {
                Ok(cfg) => cfg,
                Err(e) => {
                    respond(
                        socket,
                        500,
                        &json!({"error": format!("config: {e}")}).to_string(),
                    )
                    .await;
                    return;
                }
            }
        }
    };
    if sessions.lock().await.len() >= MAX_SESSIONS {
        respond(socket, 429, r#"{"error":"too many sessions"}"#).await;
        return;
    }
    let Some(id) = new_session_id() else {
        respond(socket, 503, r#"{"error":"entropy unavailable"}"#).await;
        return;
    };
    let mut otel =
        crate::otel::OtelExporter::from_config(&cfg.telemetry, cfg.model.as_deref(), false, false);
    let presence_model = cfg.model.clone().unwrap_or_default();
    let ka_engine::EngineHandle {
        commands, events, ..
    } = spawn_full(cfg, catalog.clone(), choice);
    let (broadcast, _) = tokio::sync::broadcast::channel::<(u64, Event)>(256);
    let (prompts, prompts_rx) = mpsc::unbounded_channel::<String>();
    let mut sessions = sessions.lock().await;
    if sessions.len() >= MAX_SESSIONS {
        drop(sessions);
        respond(socket, 429, r#"{"error":"too many sessions"}"#).await;
        return;
    }
    let order = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    let presence_title = name.clone().unwrap_or_default();
    let session = Arc::new(Session {
        created_order: order,
        commands: Mutex::new(Some(commands)),
        broadcast: broadcast.clone(),
        ring: Mutex::new(Vec::new()),
        seq: AtomicU64::new(0),
        attached: AtomicUsize::new(0),
        busy: AtomicBool::new(false),
        title: Mutex::new(String::new()),
        name: name.unwrap_or_default(),
        strand_id: Mutex::new(String::new()),
        pending_ask: Mutex::new(None),
        prompts,
        closed: AtomicBool::new(false),
    });
    sessions.insert(id.clone(), session.clone());
    drop(sessions);
    // forwarder: engine mpsc → (ring buffer + broadcast + busy/title/
    // pending-ask tracking + live marker + telemetry). Runs until the
    // engine's event stream closes.
    let presence_cwd = std::env::current_dir().unwrap_or_default();
    let presence_url = serve_url.clone();
    let presence_id = id.clone();
    tokio::spawn(async move {
        // the `ka board` marker starts under the session id; the
        // engine's bootstrap `SessionInfo` migrates it to the strand id
        let mut presence = crate::board::PresenceTracker::start(
            presence_id,
            &presence_cwd,
            presence_title,
            presence_model,
            presence_url,
        );
        let mut events = events;
        let mut prompts = prompts_rx;
        loop {
            let evt = tokio::select! {
                biased;
                Some(prompt) = prompts.recv() => {
                    if let Some(exporter) = &mut otel {
                        exporter.record_prompt(&prompt);
                    }
                    continue;
                }
                evt = events.recv() => match evt {
                    Some(evt) => evt,
                    None => break,
                },
            };
            while let Ok(prompt) = prompts.try_recv() {
                if let Some(exporter) = &mut otel {
                    exporter.record_prompt(&prompt);
                }
            }
            presence.on_event(&evt);
            if let Some(exporter) = &mut otel {
                exporter.on_event(&evt);
            }
            match &evt {
                Event::TurnStarted { .. } => {
                    session.busy.store(true, Ordering::Relaxed);
                    *session.pending_ask.lock().await = None;
                }
                Event::Idle => {
                    session.busy.store(false, Ordering::Relaxed);
                    *session.pending_ask.lock().await = None;
                }
                Event::Title { title } => {
                    *session.title.lock().await = title.clone();
                }
                Event::SessionInfo { id } if !id.is_empty() => {
                    *session.strand_id.lock().await = id.clone();
                }
                Event::Ask { id, questions } => {
                    *session.pending_ask.lock().await = Some(PendingAsk {
                        id: id.0.clone(),
                        questions: questions.clone(),
                    });
                }
                _ => {}
            }
            let seq = session.seq.fetch_add(1, Ordering::Relaxed) + 1;
            let mut ring = session.ring.lock().await;
            // the bootstrap Replay entry is pinned — the only
            // full-history event, it never counts against RING_CAP
            // and is never drained
            let pinned = usize::from(matches!(ring.first(), Some((_, Event::Replay { .. }))));
            if ring.len() - pinned >= RING_CAP {
                // amortized trim: drop the oldest half of the live entries
                let keep = RING_CAP / 2;
                ring.drain(pinned..pinned + keep);
            }
            ring.push((seq, evt.clone()));
            drop(ring);
            // no subscribers is fine — the ring keeps the history
            let _ = broadcast.send((seq, evt));
        }
        if let Some(exporter) = &mut otel {
            exporter.finish().await;
        }
        // engine death must not wedge /sessions busy forever — the
        // stream never delivered the trailing Idle
        session.close_fixup();
    });
    let body = json!({"id": id}).to_string();
    respond(socket, 200, &body).await;
}

/// `GET /sessions`: every live session with presence + title.
async fn list_sessions(
    socket: &mut tokio::net::TcpStream,
    sessions: &Arc<Mutex<std::collections::HashMap<String, Arc<Session>>>>,
) {
    let mut rows: Vec<(u64, serde_json::Value)> = Vec::new();
    {
        let sessions = sessions.lock().await;
        for (id, s) in sessions.iter() {
            rows.push((s.created_order, s.info(id).await));
        }
    }
    rows.sort_by_key(|(order, _)| *order);
    let values: Vec<serde_json::Value> = rows.into_iter().map(|(_, v)| v).collect();
    let body = serde_json::to_string(&values).unwrap_or_else(|_| "[]".to_string());
    respond(socket, 200, &body).await;
}

/// `POST /sessions/{id}/prompt` — the single writer path.
async fn prompt(socket: &mut tokio::net::TcpStream, session: &Session, body: &[u8]) {
    let (text, schema) = match parse_prompt(body) {
        Ok(parsed) => parsed,
        Err(status) => {
            respond(
                socket,
                status,
                match status {
                    400 => r#"{"error":"bad body"}"#,
                    _ => r#"{"error":"bad JSON"}"#,
                },
            )
            .await;
            return;
        }
    };
    let Some(commands) = session.commands().await else {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    };
    // telemetry: record before dispatching to the engine so a fast echo
    // turn never emits TurnFinished ahead of the prompt text
    let _ = session.prompts.send(text.clone());
    if commands
        .send(Command::Prompt {
            allowed_tools: None,
            model: None,
            text,
            schema,
            images: Vec::new(),
            skills: Vec::new(),
        })
        .await
        .is_err()
    {
        // the engine task is gone (crashed or shut down); a 200 here
        // would silently drop the turn
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    }
    respond(socket, 200, r#"{"ok":true}"#).await;
}

/// `{"text": "...", "schema": {...}}` → `(text, schema)`; `Err(status)`.
fn parse_prompt(body: &[u8]) -> Result<(String, Option<Value>), u16> {
    let text = std::str::from_utf8(body).map_err(|_| 400u16)?;
    let v: Value = serde_json::from_str(text).map_err(|_| 400u16)?;
    let prompt = v["text"].as_str().unwrap_or_default().to_string();
    Ok((prompt, v.get("schema").cloned()))
}

/// `POST /sessions/{id}/answer`: answer the ask the engine is parked on.
/// Body `{"id":"<ask id>","choice":<usize>}` or
/// `{"id":"<ask id>","answer":"<option label>"}`.
async fn answer(socket: &mut tokio::net::TcpStream, session: &Session, body: &[u8]) {
    let Some(v) = parse_json_object(body) else {
        respond(socket, 400, r#"{"error":"bad body"}"#).await;
        return;
    };
    let Some(ask_id) = v.get("id").and_then(Value::as_str).map(str::to_string) else {
        respond(socket, 400, r#"{"error":"answer needs the ask \"id\""}"#).await;
        return;
    };
    let pending = session.pending_ask.lock().await.clone();
    let Some(ask) = pending else {
        respond(socket, 409, r#"{"error":"no pending ask"}"#).await;
        return;
    };
    if ask.id != ask_id {
        let body = json!({ "error": format!("ask {ask_id:?} is no longer pending") }).to_string();
        respond(socket, 409, &body).await;
        return;
    }
    let options = ask
        .questions
        .first()
        .map(|q| q.options.as_slice())
        .unwrap_or(&[]);
    let choice = match (
        v.get("choice").and_then(Value::as_u64),
        v.get("answer").and_then(Value::as_str),
    ) {
        (Some(choice), _) => choice as usize,
        (None, Some(label)) => match options
            .iter()
            .position(|option| option.eq_ignore_ascii_case(label.trim()))
        {
            Some(index) => index,
            None => {
                let body = json!({ "error": format!("unknown answer {label:?}") }).to_string();
                respond(socket, 400, &body).await;
                return;
            }
        },
        (None, None) => {
            respond(
                socket,
                400,
                r#"{"error":"answer needs \"choice\" or \"answer\""}"#,
            )
            .await;
            return;
        }
    };
    if choice >= options.len() {
        let body = json!({ "error": format!("choice {choice} out of bounds ({} options)", options.len()) })
            .to_string();
        respond(socket, 400, &body).await;
        return;
    }
    let Some(commands) = session.commands().await else {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    };
    // edited tool arguments ride an approving answer; `null` and absent
    // mean "run the call as asked", anything but an object is refused
    let edited_args = match v.get("edited_args") {
        None | Some(Value::Null) => None,
        Some(value) if value.is_object() => Some(value.clone()),
        Some(_) => {
            respond(
                socket,
                400,
                r#"{"error":"edited_args must be a JSON object"}"#,
            )
            .await;
            return;
        }
    };
    if commands
        .send(Command::Answer {
            question: AskId(ask_id),
            choice,
            edited_args,
        })
        .await
        .is_err()
    {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    }
    *session.pending_ask.lock().await = None;
    respond(socket, 200, r#"{"ok":true}"#).await;
}

/// `POST /sessions/{id}/steer`: text for the next tool-batch boundary.
async fn steer(socket: &mut tokio::net::TcpStream, session: &Session, body: &[u8]) {
    let Some(text) = parse_json_object(body)
        .and_then(|v| v.get("text").and_then(Value::as_str).map(str::to_string))
        .filter(|t| !t.trim().is_empty())
    else {
        respond(socket, 400, r#"{"error":"steer needs non-empty \"text\""}"#).await;
        return;
    };
    let Some(commands) = session.commands().await else {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    };
    if commands.send(Command::Steer { text }).await.is_err() {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    }
    respond(socket, 200, r#"{"ok":true}"#).await;
}

/// `POST /sessions/{id}/abort`: abort the running turn.
async fn abort(socket: &mut tokio::net::TcpStream, session: &Session) {
    let Some(commands) = session.commands().await else {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    };
    if commands.send(Command::Abort).await.is_err() {
        respond(socket, 503, r#"{"error":"engine closed"}"#).await;
        return;
    }
    respond(socket, 200, r#"{"ok":true}"#).await;
}

/// `DELETE /sessions/{id}`: retire an idle session. A running turn is
/// refused (abort it first): dropping a busy engine would strand the
/// prompt that is waiting on its response.
async fn delete(
    socket: &mut tokio::net::TcpStream,
    sessions: &Arc<Mutex<std::collections::HashMap<String, Arc<Session>>>>,
    id: &str,
    session: &Session,
) {
    if session.busy.load(Ordering::Relaxed) {
        respond(socket, 409, r#"{"error":"session busy — abort it first"}"#).await;
        return;
    }
    sessions.lock().await.remove(id);
    session.retire().await;
    respond(socket, 200, r#"{"ok":true}"#).await;
}

/// A JSON object body, or `None`.
fn parse_json_object(body: &[u8]) -> Option<Value> {
    let v: Value = serde_json::from_slice(body).ok()?;
    v.is_object().then_some(v)
}

/// Resolve a strand reference (id, prefix, or memorable name) against
/// the server's cwd, exactly like `ka --session`, to the engine's
/// strand choice plus the strand's memorable name when it has one.
/// `Err` = 400 material.
fn resolve_strand(id: &str) -> Result<(StrandChoice, Option<String>), String> {
    let cwd = std::env::current_dir().unwrap_or_default();
    let matched =
        match ka_strand::resolve_id(&cwd, id).map_err(|e| format!("session lookup: {e}"))? {
            ka_strand::IdMatch::None => {
                ka_strand::resolve_name(&cwd, id).map_err(|e| format!("session lookup: {e}"))?
            }
            other => other,
        };
    match matched {
        ka_strand::IdMatch::Unique(summary) => {
            let name = summary.name.clone();
            Ok((StrandChoice::Path(summary.path), name))
        }
        ka_strand::IdMatch::None => Err(format!("no session matches '{id}'")),
        ka_strand::IdMatch::Ambiguous(candidates) => {
            let ids: Vec<String> = candidates.iter().map(|c| c.id.clone()).collect();
            Err(format!("ambiguous session '{id}': {}", ids.join(", ")))
        }
    }
}

async fn respond(socket: &mut tokio::net::TcpStream, status: u16, body: &str) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        410 => "Gone",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    socket.write_all(resp.as_bytes()).await.ok();
    socket.flush().await.ok();
}

/// Max time one SSE socket write may take: beyond this the subscriber
/// is considered stalled and dropped (it can reconnect with
/// Last-Event-ID).
const SSE_WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// One bounded SSE write (write + flush). `false` = error or 15 s
/// stall: caller drops the subscriber.
async fn sse_write(socket: &mut tokio::net::tcp::OwnedWriteHalf, bytes: &[u8]) -> bool {
    matches!(
        tokio::time::timeout(SSE_WRITE_TIMEOUT, async {
            socket.write_all(bytes).await.is_ok() && socket.flush().await.is_ok()
        })
        .await,
        Ok(true)
    )
}

/// Stream session events as SSE. Every subscriber: ring-buffer backlog
/// (skipping at/below `Last-Event-ID`), then the live broadcast; a
/// presence guard bumps the attached count and broadcasts presence on
/// arrive/leave. A comment ping keeps idle proxies from dropping the
/// stream mid-turn. A deleted session tells its subscribers to leave
/// with one final `session deleted` event.
async fn stream_events(
    mut socket: tokio::net::TcpStream,
    session: &Arc<Session>,
    last_event_id: Option<u64>,
) {
    use tokio::io::AsyncReadExt;
    if session.closed.load(Ordering::Relaxed) {
        respond(&mut socket, 410, r#"{"error":"session deleted"}"#).await;
        return;
    }
    if session.attached.load(Ordering::Relaxed) >= MAX_SUBSCRIBERS_PER_SESSION {
        respond(&mut socket, 429, r#"{"error":"too many subscribers"}"#).await;
        return;
    }
    let (mut read_half, mut socket) = socket.into_split();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if !sse_write(&mut socket, head.as_bytes()).await {
        return;
    }

    let mut live = session.broadcast.subscribe();
    // backlog first, so ordering is seq-stable per client. Snapshot the
    // ring and drop the lock before touching the socket — a slow client
    // must never stall the forwarder.
    let snapshot = session.ring.lock().await.clone();
    // every event this subscriber has already observed (backlog plus
    // anything the client brings via Last-Event-ID): live entries with
    // these seqs — queued on the broadcast between `subscribe()` and
    // the snapshot — are skipped below so nothing is delivered twice
    let mut replayed: std::collections::HashSet<u64> = snapshot.iter().map(|(s, _)| *s).collect();
    // `Last-Event-ID` handling is by COMPARISON, never enumeration: a
    // client-supplied huge id must not materialize 0..=id (the set
    // stays bounded by ring size). Live entries at/below the id were
    // already seen and are skipped.
    // the last seq this subscriber actually observed — used as the id
    // of the lag hint so a Last-Event-ID reconnect replays the gap
    let mut last_seen = last_event_id;
    for (seq, evt) in &snapshot {
        if Some(*seq) <= last_event_id {
            continue;
        }
        let line = sse_line(Some(*seq), &serde_json::to_string(evt).unwrap_or_default());
        if !sse_write(&mut socket, line.as_bytes()).await {
            return;
        }
        last_seen = Some(*seq);
    }

    // presence: this subscriber counts and everyone hears about it
    session.attached.fetch_add(1, Ordering::Relaxed);
    session.broadcast_presence();
    struct PresenceGuard<'a>(&'a Session);
    impl Drop for PresenceGuard<'_> {
        fn drop(&mut self) {
            self.0.attached.fetch_sub(1, Ordering::Relaxed);
            self.0.broadcast_presence();
        }
    }
    let _guard = PresenceGuard(session);

    let mut keepalive = tokio::time::interval(std::time::Duration::from_secs(15));
    keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    keepalive.tick().await; // the first tick fires immediately — consume it

    // a discard buffer for the client→server direction: SSE clients
    // send nothing, so any read completing (EOF or error) means the
    // subscriber is gone — without this arm, presence only updates on
    // the next keepalive write failure (up to 15 s late)
    let mut discard = [0u8; 64];
    loop {
        tokio::select! {
            gone = read_half.read(&mut discard) => {
                if gone.is_err() || gone.is_ok_and(|n| n == 0) {
                    break;
                }
            }
            _ = keepalive.tick() => {
                // SSE comment frame: invisible to clients, keeps idle
                // proxies/timeouts from dropping a mid-turn stream
                if !sse_write(&mut socket, b": keepalive\r\n\r\n").await {
                    break;
                }
            }
            evt = live.recv() => {
                match evt {
                    Ok((seq, _evt)) if Some(seq) <= last_event_id || replayed.remove(&seq) => {}
                    Ok((seq, evt)) => {
                        let line = sse_line(Some(seq), &serde_json::to_string(&evt).unwrap_or_default());
                        if !sse_write(&mut socket, line.as_bytes()).await {
                            break;
                        }
                        last_seen = Some(seq);
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        // this subscriber fell behind the broadcast
                        // window; the ring buffer has the gap — tell the
                        // client to reconnect from the last seq it
                        // actually saw, so the gap is replayed
                        let hint = Event::Error {
                            class: ErrorClass::Network,
                            retryable: true,
                            message: "stream lagged — reconnect with Last-Event-ID".to_string(),
                        };
                        let line =
                            sse_line(last_seen, &serde_json::to_string(&hint).unwrap_or_default());
                        if !sse_write(&mut socket, line.as_bytes()).await {
                            break;
                        }
                    }
                    // unreachable in practice: every subscriber holds a
                    // Session Arc, whose sender keeps the channel open
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
                // a deleted session: the event just sent was the last
                if session.closed.load(Ordering::Relaxed) {
                    break;
                }
            }
        }
    }
}

fn sse_line(id: Option<u64>, data: &str) -> String {
    let id_part = id.map(|i| format!("id: {i}\r\n")).unwrap_or_default();
    format!("{id_part}data: {data}\r\n\r\n")
}

/// First index of `needle` in `hay` (byte-exact; used for the
/// `\r\n\r\n` head boundary, which must survive a non-UTF8 body).
fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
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
    use ka_engine::config::{Config, TelemetryConfig};
    use ka_protocol::Mode;
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn embedded() -> Arc<Catalog> {
        Arc::new(Catalog::embedded())
    }

    /// One raw HTTP/1.1 request over a fresh connection: `headers` are
    /// appended verbatim after `Host` (extra or duplicated headers).
    async fn http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<&str>,
        headers: &str,
    ) -> (u16, String) {
        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        let auth = token
            .map(|t| format!("Authorization: Bearer {t}\r\n"))
            .unwrap_or_default();
        let (content, body) = match body {
            Some(body) => (
                format!(
                    "Content-Type: application/json\r\nContent-Length: {}\r\n",
                    body.len()
                ),
                body.to_string(),
            ),
            None => (String::new(), String::new()),
        };
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}{content}{headers}Connection: close\r\n\r\n{body}"
        );
        sock.write_all(req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        sock.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf).into_owned();
        let status: u16 = text
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let body = text
            .split("\r\n\r\n")
            .nth(1)
            .unwrap_or_default()
            .to_string();
        (status, body)
    }

    async fn http_get(
        addr: std::net::SocketAddr,
        path: &str,
        token: Option<&str>,
    ) -> (u16, String) {
        http(addr, "GET", path, token, None, "").await
    }

    async fn http_post(
        addr: std::net::SocketAddr,
        path: &str,
        token: Option<&str>,
        body: &str,
    ) -> (u16, String) {
        http(addr, "POST", path, token, Some(body), "").await
    }

    async fn http_delete(addr: std::net::SocketAddr, path: &str) -> (u16, String) {
        http(addr, "DELETE", path, None, None, "").await
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-serve-{tag}-{}-{}",
            std::process::id(),
            ka_strand::now_rfc3339().replace(':', "")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Start the server over a forced base config; returns its address.
    async fn start(base: Option<Config>, catalog: Arc<Catalog>) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(super::serve(listener, None, Vec::new(), catalog, base));
        addr
    }

    async fn new_session(addr: std::net::SocketAddr) -> String {
        let (status, body) = http_post(addr, "/sessions", None, "{}").await;
        assert_eq!(status, 200, "{body}");
        serde_json::from_str::<Value>(&body).unwrap()["id"]
            .as_str()
            .unwrap()
            .into()
    }

    /// Poll `GET /sessions/{id}` until `pred` holds (20 s bound).
    async fn wait_session(
        addr: std::net::SocketAddr,
        id: &str,
        pred: impl Fn(&Value) -> bool,
    ) -> Value {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let (status, body) = http_get(addr, &format!("/sessions/{id}"), None).await;
            assert_eq!(status, 200, "{body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            if pred(&v) {
                return v;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "session never reached the expected state: {body}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }

    /// A server whose engine asks before it runs a tool: a scripted
    /// model whose every other reply is a `bash` tool call, under
    /// `mode = "ask"`. Strands and live markers land in a temp data dir.
    async fn asking_server(tag: &str) -> (std::net::SocketAddr, PathBuf) {
        let dir = temp_dir(tag);
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let call = crate::fake_model::call(
            "bash",
            serde_json::json!({"command": "mkdir -p .ka-srv-test && printf '%s%s' serve -ran"}),
        );
        let done = crate::fake_model::text("all done");
        let fake = crate::fake_model::start(&[call.clone(), done.clone(), call, done]).await;
        let catalog =
            Arc::new(Catalog::merged_embedded_with_overlays([fake.overlay.as_str()]).unwrap());
        let base = Config {
            model: Some("test/m".into()),
            mode: Some(Mode::Ask),
            ..Config::default()
        };
        let addr = start(Some(base), catalog).await;
        (addr, dir)
    }

    async fn prompt(addr: std::net::SocketAddr, id: &str, text: &str) {
        let (status, body) = http_post(
            addr,
            &format!("/sessions/{id}/prompt"),
            None,
            &json!({ "text": text }).to_string(),
        )
        .await;
        assert_eq!(status, 200, "{body}");
    }

    /// Open one SSE stream that reads until aborted; the shared buffer
    /// accumulates raw bytes (presence tests need subscribers that stay
    /// live, so there is no marker-based early exit).
    async fn open_stream(
        addr: std::net::SocketAddr,
        path: &str,
        token: Option<&str>,
    ) -> (
        tokio::task::JoinHandle<()>,
        std::sync::Arc<tokio::sync::Mutex<Vec<u8>>>,
    ) {
        let collected: std::sync::Arc<tokio::sync::Mutex<Vec<u8>>> =
            std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let sink = collected.clone();
        let path = path.to_string();
        let token = token.map(str::to_string);
        let task = tokio::spawn(async move {
            let Ok(mut sock) = tokio::net::TcpStream::connect(addr).await else {
                return;
            };
            let auth = token
                .as_deref()
                .map(|t| format!("Authorization: Bearer {t}\r\n"))
                .unwrap_or_default();
            let req = format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Connection: close\r\n\r\n"
            );
            if sock.write_all(req.as_bytes()).await.is_err() {
                return;
            }
            let mut buf = [0u8; 16384];
            loop {
                match sock.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => sink.lock().await.extend_from_slice(&buf[..n]),
                }
            }
        });
        (task, collected)
    }

    /// Like `open_stream`, but sends a `Last-Event-ID` header (the
    /// reconnect path).
    async fn open_stream_with_last_id(
        addr: std::net::SocketAddr,
        path: &str,
        token: Option<&str>,
        last_id: u64,
    ) -> (
        tokio::task::JoinHandle<()>,
        std::sync::Arc<tokio::sync::Mutex<Vec<u8>>>,
    ) {
        let collected: std::sync::Arc<tokio::sync::Mutex<Vec<u8>>> =
            std::sync::Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let sink = collected.clone();
        let path = path.to_string();
        let token = token.map(str::to_string);
        let task = tokio::spawn(async move {
            let Ok(mut sock) = tokio::net::TcpStream::connect(addr).await else {
                return;
            };
            let auth = token
                .as_deref()
                .map(|t| format!("Authorization: Bearer {t}\r\n"))
                .unwrap_or_default();
            let req = format!(
                "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{auth}Last-Event-ID: {last_id}\r\nConnection: close\r\n\r\n"
            );
            if sock.write_all(req.as_bytes()).await.is_err() {
                return;
            }
            let mut buf = [0u8; 16384];
            loop {
                match sock.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => sink.lock().await.extend_from_slice(&buf[..n]),
                }
            }
        });
        (task, collected)
    }

    /// Poll a stream buffer until it contains `needle` (or `secs`
    /// elapse); returns the text so far either way.
    async fn wait_contains(
        buf: &std::sync::Arc<tokio::sync::Mutex<Vec<u8>>>,
        needle: &str,
        secs: u64,
    ) -> String {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
        loop {
            let text = String::from_utf8_lossy(&buf.lock().await.clone()).into_owned();
            if text.contains(needle) || std::time::Instant::now() > deadline {
                return text;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }

    async fn live_sessions() -> Vec<ka_strand::presence::LiveSession> {
        crate::board::collect_sessions(&ka_strand::presence::live_dir(), false).unwrap()
    }

    #[tokio::test]
    async fn serve_routes_health_sessions_prompt_and_auth() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(super::serve(
            listener,
            Some("sekrit".into()),
            Vec::new(),
            embedded(),
            Some(Config::default()),
        ));

        // health (token required)
        let (status, _) = http_get(addr, "/health", None).await;
        assert_eq!(status, 401, "missing token must 401");
        let (status, body) = http_get(addr, "/health", Some("sekrit")).await;
        assert_eq!(status, 200);
        assert_eq!(body, r#"{"ok":true}"#);

        // create a session
        let (status, body) = http_post(addr, "/sessions", Some("sekrit"), "{}").await;
        assert_eq!(status, 200);
        assert!(body.contains("\"id\""), "{body}");

        // unknown session 404s
        let (status, _) = http_post(
            addr,
            "/sessions/nope/prompt",
            Some("sekrit"),
            r#"{"text":"hi"}"#,
        )
        .await;
        assert_eq!(status, 404);

        // prompt a real session (canned engine, no model)
        let id: String = serde_json::from_str::<Value>(&body).unwrap()["id"]
            .as_str()
            .unwrap()
            .into();
        let (status, body) = http_post(
            addr,
            &format!("/sessions/{id}/prompt"),
            Some("sekrit"),
            r#"{"text":"hello"}"#,
        )
        .await;
        assert_eq!(status, 200, "{body}");

        // events stream (canned reply lands quickly)
        let (task, collected) =
            open_stream(addr, &format!("/sessions/{id}/events"), Some("sekrit")).await;
        let text = wait_contains(&collected, "turn_finished", 5).await;
        task.abort();
        assert!(text.contains("data:"), "{text}");
        assert!(text.contains("turn_finished"), "{text}");
    }

    /// Roadmap 9.6: any number of concurrent observers, presence counts
    /// them, the session list carries busy/attached/title, and the
    /// write path stays the one POST route.
    #[tokio::test]
    async fn concurrent_observers_presence_and_listings() {
        let addr = start(Some(Config::default()), embedded()).await;

        let id = new_session(addr).await;

        // one live observer
        let (first, first_buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;
        // let the presence event from the first subscriber land
        let _ = wait_contains(&first_buf, "presence", 5).await;
        let (status, body) = http_get(addr, &format!("/sessions/{id}"), None).await;
        assert_eq!(status, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["attached"].as_u64().unwrap(), 1, "{body}");

        // a second concurrent observer streams the same history — the
        // old single-consumer error ("event stream already in use") is
        // gone
        let (second, second_buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;
        let second_text = wait_contains(&second_buf, "\"type\":\"replay\"", 5).await;
        assert!(
            second_text.contains("replay"),
            "late observer gets history: {second_text}"
        );
        let (_status, body) = http_get(addr, &format!("/sessions/{id}"), None).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["attached"].as_u64().unwrap(), 2, "{body}");

        // the first observer also saw replay + presence events
        let first_text = wait_contains(&first_buf, "\"type\":\"replay\"", 5).await;
        assert!(
            first_text.contains("presence"),
            "presence events flow: {first_text}"
        );

        // the session list carries presence + title
        let (status, body) = http_get(addr, "/sessions", None).await;
        assert_eq!(status, 200);
        assert!(body.contains("\"attached\":2"), "{body}");
        assert!(body.contains("\"busy\""), "{body}");

        // dropping a subscriber updates presence
        second.abort();
        tokio::time::sleep(std::time::Duration::from_millis(600)).await;
        let (_status, body) = http_get(addr, &format!("/sessions/{id}"), None).await;
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["attached"].as_u64().unwrap(), 1, "{body}");
        first.abort();
    }

    /// Extract the ordered `(id, data)` pairs from raw SSE text.
    fn sse_pairs(text: &str) -> Vec<(u64, String)> {
        let mut pairs = Vec::new();
        let mut id: Option<u64> = None;
        for line in text.lines() {
            if let Some(v) = line.strip_prefix("id: ") {
                id = v.trim().parse().ok();
            } else if let Some(v) = line.strip_prefix("data: ") {
                if let Some(i) = id.take() {
                    pairs.push((i, v.to_string()));
                }
            }
        }
        pairs
    }

    /// Last-Event-ID reconnect: replay resumes exactly at id+1 — no
    /// missing, no duplicated, no mislabeled events.
    #[tokio::test]
    async fn last_event_id_reconnect_replays_from_next_seq() {
        let addr = start(Some(Config::default()), embedded()).await;
        let id = new_session(addr).await;

        // observer 1: sees turn 1 live
        let (first, first_buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;
        prompt(addr, &id, "hello").await;
        let text = wait_contains(&first_buf, "turn_finished", 5).await;
        let last_id = sse_pairs(&text).last().map(|(i, _)| *i).unwrap();

        // drive a second turn while observer 1 stays live (its events
        // land in the ring + observer 1's stream)
        prompt(addr, &id, "again").await;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let text = loop {
            let t = String::from_utf8_lossy(&first_buf.lock().await.clone()).into_owned();
            if t.matches("turn_finished").count() >= 2 || std::time::Instant::now() > deadline {
                break t;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        };
        let observed: Vec<(u64, String)> = sse_pairs(&text)
            .into_iter()
            .filter(|(i, _)| *i > last_id)
            .collect();
        assert!(
            observed.iter().any(|(_, d)| d.contains("turn_finished")),
            "observer 1 saw turn 2: {text}"
        );

        // reconnect with Last-Event-ID = the id observer 1 had after
        // turn 1; replay must start exactly at last_id+1
        let (second, second_buf) =
            open_stream_with_last_id(addr, &format!("/sessions/{id}/events"), None, last_id).await;
        let second_text = wait_contains(&second_buf, "turn_finished", 5).await;
        second.abort();
        first.abort();

        let replayed: Vec<(u64, String)> = sse_pairs(&second_text)
            .into_iter()
            .filter(|(_, d)| !d.contains("\"type\":\"presence\""))
            .collect();
        assert!(
            replayed.iter().any(|(_, d)| d.contains("turn_finished")),
            "reconnect saw turn 2: {second_text}"
        );
        assert_eq!(
            replayed.first().map(|(i, _)| *i),
            Some(last_id + 1),
            "replay starts at id+1: {second_text}"
        );
        // the turn-2 events replayed to the reconnecting client are
        // exactly the ones observer 1 saw live — no missing, no
        // duplicates, no mislabeled ids
        assert_eq!(
            replayed, observed,
            "replayed events match the live observation"
        );
    }

    /// A huge `Last-Event-ID` is handled by comparison, not
    /// enumeration: the server must stay responsive (the old
    /// `replayed.extend(0..=last)` materialized u64::MAX+1 entries and
    /// wedged/OOM'd the task).
    #[tokio::test]
    async fn huge_last_event_id_does_not_wedge_the_stream() {
        let addr = start(Some(Config::default()), embedded()).await;
        let id = new_session(addr).await;

        let (task, collected) =
            open_stream_with_last_id(addr, &format!("/sessions/{id}/events"), None, u64::MAX).await;
        // the subscriber must come up promptly (the keepalive comment
        // frame arrives within 15 s) instead of hanging in a giant
        // replay loop; a client claiming id u64::MAX deliberately
        // mutes itself — every live seq is <= its claimed id — so no
        // data frames are expected
        let text = wait_contains(&collected, "keepalive", 20).await;
        task.abort();
        assert!(text.contains(": keepalive"), "stream is live: {text}");
        assert!(
            sse_pairs(&text).is_empty(),
            "no fabricated replay ids: {text}"
        );
        // and the server is still serving
        let (status, _) = http_get(addr, "/health", None).await;
        assert_eq!(status, 200);
    }

    /// An invalid-UTF-8 byte in the head must not panic or corrupt the
    /// body: the head boundary is byte-exact, so the request is
    /// answered cleanly (404 for a mangled path; the untouched body
    /// still routes when the junk byte sits in an unused header).
    #[tokio::test]
    async fn invalid_utf8_in_head_is_handled_cleanly() {
        let addr = start(Some(Config::default()), embedded()).await;

        // mangled path → clean 404 error, not a panic/reset
        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = b"GET /hea\xFFlth HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        sock.write_all(req).await.unwrap();
        let mut buf = Vec::new();
        sock.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf).into_owned();
        assert!(
            text.starts_with("HTTP/1.1 404"),
            "clean 404 for a mangled path: {text}"
        );
        assert!(
            text.contains(r#"{"error":"not found"}"#),
            "error body intact: {text}"
        );

        // junk byte in an unused header, valid Content-Length body:
        // the body must survive byte-exact (session is created)
        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        let req = b"POST /sessions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nX-Junk: \xC3\x28\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
        sock.write_all(req).await.unwrap();
        let mut buf = Vec::new();
        sock.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf).into_owned();
        assert!(
            text.starts_with("HTTP/1.1 200"),
            "body not corrupted by bad header: {text}"
        );
    }

    /// Without a token the server may only bind loopback.
    #[test]
    fn loopback_detection() {
        assert!(super::binds_loopback("127.0.0.1:8417").unwrap());
        assert!(super::binds_loopback("localhost:8417").unwrap());
        assert!(super::binds_loopback("[::1]:8417").unwrap());
        assert!(!super::binds_loopback("0.0.0.0:8417").unwrap());
        assert!(!super::binds_loopback("192.168.1.10:8417").unwrap());
    }

    #[tokio::test]
    async fn non_loopback_bind_without_token_is_refused() {
        let err = super::run("0.0.0.0:0", None, &[], &[], true)
            .await
            .unwrap_err();
        assert!(
            err.contains("--token"),
            "error must tell the operator to pass --token: {err}"
        );
    }

    /// Session ids come from the OS CSPRNG on every platform: 32
    /// lowercase hex chars, never repeated.
    #[test]
    fn new_session_ids_are_random_hex_and_unique() {
        let mut seen = std::collections::HashSet::new();
        for _ in 0..64 {
            let id = new_session_id().unwrap();
            assert_eq!(id.len(), 32, "{id}");
            assert!(
                id.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                "{id}"
            );
            assert!(seen.insert(id), "session ids never repeat");
        }
    }

    /// HTTP smuggling defense: a request head carrying `Host`,
    /// `Origin`, or `Content-Length` twice is refused whole (400) — a
    /// front proxy and this server must never disagree on which applies.
    #[tokio::test]
    async fn duplicate_host_origin_and_content_length_headers_are_rejected() {
        let addr = start(Some(Config::default()), embedded()).await;
        for (method, path, body, headers, want) in [
            (
                "GET",
                "/health",
                None,
                "Host: evil.example\r\n",
                "duplicate Host header",
            ),
            (
                "GET",
                "/health",
                None,
                "Origin: http://127.0.0.1\r\nOrigin: http://127.0.0.1\r\n",
                "duplicate Origin header",
            ),
            (
                "POST",
                "/sessions",
                Some("{}"),
                "Content-Length: 2\r\n",
                "duplicate Content-Length header",
            ),
        ] {
            let (status, body) = http(addr, method, path, None, body, headers).await;
            assert_eq!(status, 400, "{body}");
            assert_eq!(
                serde_json::from_str::<Value>(&body).unwrap()["error"],
                want,
                "{body}"
            );
        }
        // case-insensitive names count too
        let (status, body) = http(addr, "GET", "/health", None, None, "HOST: 127.0.0.1\r\n").await;
        assert_eq!(status, 400, "{body}");
        // one of each is the normal shape
        let (status, body) = http(
            addr,
            "GET",
            "/health",
            None,
            None,
            "X-Trace: a\r\nX-Trace: b\r\n",
        )
        .await;
        assert_eq!(status, 200, "unrelated repeats stay legal: {body}");
    }

    /// The P0 ask deadlock: a serve session that asks used to park
    /// forever with no route to answer it. `/answer` resolves the ask
    /// (by index or by option label), and the session view shows what
    /// is pending.
    #[tokio::test]
    async fn answer_route_resolves_the_pending_ask() {
        let (addr, dir) = asking_server("answer").await;
        let id = new_session(addr).await;
        let idle = wait_session(addr, &id, |v| v["pending_ask"].is_null()).await;
        assert!(idle["busy"] == false, "{idle}");
        let (stream, buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;

        prompt(addr, &id, "run it").await;
        let parked = wait_session(addr, &id, |v| !v["pending_ask"].is_null()).await;
        assert_eq!(parked["busy"], true, "{parked}");
        assert_eq!(
            parked["pending_ask"]["questions"][0]["options"],
            json!(["allow", "always", "session", "deny"])
        );
        let ask_id = parked["pending_ask"]["id"].as_str().unwrap().to_string();

        // malformed and stale attempts change nothing
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            r#"{"choice":0}"#,
        )
        .await;
        assert_eq!(status, 400);
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            r#"{"id":"stale","choice":0}"#,
        )
        .await;
        assert_eq!(status, 409);
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &format!(r#"{{"id":"{ask_id}","choice":9}}"#),
        )
        .await;
        assert_eq!(status, 400);
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &format!(r#"{{"id":"{ask_id}","answer":"yolo"}}"#),
        )
        .await;
        assert_eq!(status, 400);
        let still = wait_session(addr, &id, |v| !v["pending_ask"].is_null()).await;
        assert_eq!(still["pending_ask"]["id"], ask_id, "{still}");

        // the answer: index form
        let (status, body) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &json!({ "id": ask_id, "choice": 0 }).to_string(),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, r#"{"ok":true}"#);
        let settled = wait_session(addr, &id, |v| {
            v["busy"] == false && v["pending_ask"].is_null()
        })
        .await;
        assert!(settled["pending_ask"].is_null(), "{settled}");
        let text = wait_contains(&buf, "serve-ran", 10).await;
        assert!(
            text.contains("serve-ran"),
            "allowing the ask runs the tool: {text}"
        );
        // a second answer for the same ask is stale now
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &json!({ "id": ask_id, "choice": 0 }).to_string(),
        )
        .await;
        assert_eq!(status, 409);

        // the label form denies: the tool never runs this turn
        prompt(addr, &id, "again").await;
        let parked = wait_session(addr, &id, |v| !v["pending_ask"].is_null()).await;
        let ask_id = parked["pending_ask"]["id"].as_str().unwrap().to_string();
        let (status, body) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &json!({ "id": ask_id, "answer": "Deny" }).to_string(),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        wait_session(addr, &id, |v| {
            v["busy"] == false && v["pending_ask"].is_null()
        })
        .await;
        let text = wait_contains(&buf, "turn_finished", 10).await;
        assert!(
            text.contains("serve-ran"),
            "the allowed turn must run the tool: {text}"
        );
        assert!(
            text.contains("permission denied by user for bash"),
            "the denied turn must be refused: {text}"
        );
        assert_eq!(
            text.matches("\"ok\":true").count(),
            1,
            "exactly one allowed call: {text}"
        );
        assert_eq!(
            text.matches("\"ok\":false").count(),
            1,
            "exactly one denied call: {text}"
        );
        stream.abort();
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// The parked ask publishes the call's arguments (`args`), and
    /// `/answer` forwards `edited_args`: the engine runs the EDITED
    /// command — never the original — and refuses a non-object outright.
    #[tokio::test]
    async fn answer_route_forwards_edited_args() {
        let (addr, dir) = asking_server("edited-args").await;
        let id = new_session(addr).await;
        let _ = wait_session(addr, &id, |v| v["pending_ask"].is_null()).await;
        let (stream, buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;

        prompt(addr, &id, "run it").await;
        let parked = wait_session(addr, &id, |v| !v["pending_ask"].is_null()).await;
        let ask_id = parked["pending_ask"]["id"].as_str().unwrap().to_string();
        let args = &parked["pending_ask"]["questions"][0]["args"];
        assert!(
            args["command"]
                .as_str()
                .is_some_and(|c| c.contains("serve -ran")),
            "the parked ask carries the call's arguments: {parked}"
        );
        // a non-object is a 400 and leaves the ask parked
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &json!({ "id": ask_id, "choice": 0, "edited_args": "rm -rf /" }).to_string(),
        )
        .await;
        assert_eq!(status, 400);
        let still = wait_session(addr, &id, |v| !v["pending_ask"].is_null()).await;
        assert_eq!(still["pending_ask"]["id"], ask_id, "{still}");

        // the edit: the edited command runs, the original never does
        let (status, body) = http_post(
            addr,
            &format!("/sessions/{id}/answer"),
            None,
            &json!({
                "id": ask_id,
                "choice": 0,
                "edited_args": { "command": "printf '%s%s' serve -edited" }
            })
            .to_string(),
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let text = wait_contains(&buf, "serve-edited", 10).await;
        assert!(
            text.contains("serve-edited"),
            "the edited command ran: {text}"
        );
        // the ask event itself quotes the original command (`serve -ran`,
        // with a space); its OUTPUT (`serve-ran`) is what must never show
        assert!(
            !text.contains("serve-ran"),
            "the original command never ran: {text}"
        );
        let settled = wait_session(addr, &id, |v| v["busy"] == false).await;
        assert!(settled["pending_ask"].is_null(), "{settled}");
        stream.abort();
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `/abort` ends a turn parked on an ask (pending ask cleared, busy
    /// cleared); `/steer` forwards non-empty text to the engine.
    #[tokio::test]
    async fn abort_clears_a_parked_ask_and_steer_is_forwarded() {
        let (addr, dir) = asking_server("abort").await;
        let id = new_session(addr).await;
        let (stream, buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;

        // steer needs text; with text it is accepted
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/steer"),
            None,
            r#"{"text":"  "}"#,
        )
        .await;
        assert_eq!(status, 400);
        let (status, body) = http_post(
            addr,
            &format!("/sessions/{id}/steer"),
            None,
            r#"{"text":"also check the docs"}"#,
        )
        .await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, r#"{"ok":true}"#);

        prompt(addr, &id, "run it").await;
        wait_session(addr, &id, |v| !v["pending_ask"].is_null()).await;
        // abort while busy: DELETE is refused until the turn ends
        let (status, _) = http_delete(addr, &format!("/sessions/{id}")).await;
        assert_eq!(status, 409);
        let (status, body) = http_post(addr, &format!("/sessions/{id}/abort"), None, "{}").await;
        assert_eq!(status, 200, "{body}");
        let settled = wait_session(addr, &id, |v| {
            v["busy"] == false && v["pending_ask"].is_null()
        })
        .await;
        assert!(settled["pending_ask"].is_null(), "{settled}");
        let text = wait_contains(&buf, "turn_finished", 10).await;
        assert!(
            !text.contains("serve-ran"),
            "an aborted ask never runs the tool: {text}"
        );
        stream.abort();
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `DELETE /sessions/{id}` retires an idle session: the table slot
    /// frees (`MAX_SESSIONS` is no longer a one-way cap), the engine
    /// and its live marker go away, and subscribers are let go.
    #[tokio::test]
    async fn delete_retires_an_idle_session_and_frees_the_slot() {
        let dir = temp_dir("delete");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let addr = start(Some(Config::default()), embedded()).await;
        let id = new_session(addr).await;
        let (stream, buf) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;
        let _ = wait_contains(&buf, "replay", 5).await;

        let (status, body) = http_delete(addr, &format!("/sessions/{id}")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, r#"{"ok":true}"#);
        let (_status, body) = http_get(addr, "/sessions", None).await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap(),
            json!([]),
            "{body}"
        );
        let (status, _) = http_get(addr, &format!("/sessions/{id}"), None).await;
        assert_eq!(status, 404);
        let (status, _) = http_delete(addr, &format!("/sessions/{id}")).await;
        assert_eq!(status, 404);
        let (status, _) = http_post(
            addr,
            &format!("/sessions/{id}/prompt"),
            None,
            r#"{"text":"hi"}"#,
        )
        .await;
        assert_eq!(status, 404);

        // the subscriber gets one final event and the stream ends
        let text = wait_contains(&buf, "session deleted", 10).await;
        assert!(text.contains("session deleted"), "{text}");
        tokio::time::timeout(std::time::Duration::from_secs(10), stream)
            .await
            .expect("the subscriber stream ends after a delete")
            .unwrap();
        // a fresh subscribe is told the session is gone
        let (late, _) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;
        tokio::time::timeout(std::time::Duration::from_secs(5), late)
            .await
            .expect("a late subscriber is refused")
            .unwrap();
        // the engine ended: its live marker is gone
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !live_sessions().await.is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "the deleted session's live marker must go: {:?}",
                live_sessions().await
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        // and the slot is free: a new session is created
        let fresh = new_session(addr).await;
        assert_ne!(fresh, id);
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `GET /sessions` carries the strand's memorable name and id (so
    /// `ka queue --session <name>` and `ka attach <strand prefix>`
    /// resolve serve sessions), and every session registers a
    /// `ka board` live marker carrying the server's URL.
    #[tokio::test]
    async fn listing_carries_the_strand_name_and_live_presence_has_the_serve_url() {
        let dir = temp_dir("name");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let strand_cwd = std::env::current_dir().unwrap();
        let mut strand = ka_strand::StrandFile::create(&strand_cwd, None).unwrap();
        for record in [
            ka_strand::Record::Name {
                id: ka_strand::new_record_id(),
                name: "fix-parser".to_string(),
            },
            ka_strand::Record::Message {
                id: ka_strand::new_record_id(),
                role: ka_strand::Role::User,
                content: "fix the parser".to_string(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            },
        ] {
            strand.append(record).unwrap();
        }
        let strand_id = ka_strand::list(&strand_cwd).unwrap().remove(0).id;
        let addr = start(Some(Config::default()), embedded()).await;

        let (status, body) = http_post(addr, "/sessions", None, r#"{"resume":"fix-parser"}"#).await;
        assert_eq!(status, 200, "{body}");
        let id = serde_json::from_str::<Value>(&body).unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        let want = json!({
            "id": id,
            "busy": false,
            "attached": 0,
            "title": "fix the parser",
            "name": "fix-parser",
            "strand_id": strand_id,
            "pending_ask": null,
        });
        let v = wait_session(addr, &id, |v| v["strand_id"] == strand_id).await;
        assert_eq!(v, want, "{v}");
        let (_status, body) = http_get(addr, "/sessions", None).await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap(),
            json!([want]),
            "{body}"
        );

        // the live marker: this pid, the strand id, and the server URL
        // (what `ka board` attaches to)
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let live = loop {
            let live = live_sessions().await;
            if live.iter().any(|s| s.strand_id == strand_id) {
                break live;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the serve session must register a live marker: {live:?}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        };
        assert_eq!(live.len(), 1, "{live:?}");
        assert_eq!(live[0].pid, std::process::id());
        assert_eq!(
            live[0].serve_url.as_deref(),
            Some(format!("http://{addr}").as_str())
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// A prompt accepted over HTTP reaches the telemetry exporter
    /// (`record_prompt`): with content export on, the turn span carries
    /// the prompt text.
    #[tokio::test]
    async fn accepted_prompt_rides_the_telemetry_turn_span() {
        let dir = temp_dir("otel");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let sink = dir.join("otel.jsonl");
        let base = Config {
            telemetry: TelemetryConfig {
                file: Some(sink.clone()),
                include_content: Some(true),
                ..TelemetryConfig::default()
            },
            ..Config::default()
        };
        let addr = start(Some(base), embedded()).await;
        let id = new_session(addr).await;
        prompt(addr, &id, "telemetry-prompt-marker").await;
        wait_session(addr, &id, |v| v["busy"] == false).await;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let text = std::fs::read_to_string(&sink).unwrap_or_default();
            if text.contains("telemetry-prompt-marker") {
                assert!(text.contains("gen_ai.input.messages"), "{text}");
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the prompt must reach the telemetry file: {text}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    #[tokio::test]
    async fn engine_stream_end_clears_busy_and_broadcasts_presence() {
        let (commands, _rx) = tokio::sync::mpsc::channel(1);
        let (broadcast, mut brx) = tokio::sync::broadcast::channel(4);
        let (prompts, _prompts_rx) = mpsc::unbounded_channel();
        let session = super::Session {
            created_order: 1,
            commands: Mutex::new(Some(commands)),
            broadcast,
            ring: tokio::sync::Mutex::new(Vec::new()),
            seq: std::sync::atomic::AtomicU64::new(0),
            attached: std::sync::atomic::AtomicUsize::new(1),
            busy: std::sync::atomic::AtomicBool::new(true),
            title: tokio::sync::Mutex::new(String::new()),
            name: String::new(),
            strand_id: tokio::sync::Mutex::new(String::new()),
            pending_ask: tokio::sync::Mutex::new(None),
            prompts,
            closed: std::sync::atomic::AtomicBool::new(false),
        };
        session.close_fixup();
        let (busy, _) = session.snapshot();
        assert!(!busy, "engine death must not wedge /sessions busy");
        match brx.recv().await {
            Ok((_, ka_protocol::Event::Presence { busy, .. })) => assert!(!busy),
            other => panic!("expected a presence broadcast, got {other:?}"),
        }
        // idempotent: a settled session broadcasts nothing more
        session.close_fixup();
        assert!(brx.try_recv().is_err());
    }

    /// Strict TOML rides the surface: a broken --config fails session
    /// creation with the parse error instead of silently defaulting.
    #[tokio::test]
    async fn invalid_config_fails_session_creation() {
        let dir = temp_dir("cfg");
        let bad = dir.join("bad.toml");
        std::fs::write(&bad, "[tui]\nunknown_key = 1\n").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(super::serve(listener, None, vec![bad], embedded(), None));
        let (status, body) = http_post(addr, "/sessions", None, "{}").await;
        assert_eq!(status, 500, "{body}");
        assert!(body.contains("config"), "{body}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The [features] baseline reaches serve sessions: the engine's
    /// bootstrap Inventory reports the disabled spec.
    #[tokio::test]
    async fn config_features_ride_the_inventory() {
        let dir = temp_dir("feat");
        let good = dir.join("ka.toml");
        std::fs::write(&good, "[features]\ndisable = [\"mcp\"]\n").unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(super::serve(listener, None, vec![good], embedded(), None));
        let id = new_session(addr).await;
        let (task, collected) = open_stream(addr, &format!("/sessions/{id}/events"), None).await;
        let text = wait_contains(&collected, "disabled", 5).await;
        task.abort();
        assert!(
            text.contains("\"disabled\":[\"mcp\"]"),
            "features baseline must ride the inventory: {text}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// CVE-2026-82533: unauthenticated loopback mode verifies the actual
    /// TCP peer IP, rejecting non-loopback peers even when Host/Origin
    /// headers are forged as `127.0.0.1`.
    #[test]
    fn unauth_loopback_rejects_non_loopback_peer_even_with_forged_host() {
        use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

        // Non-loopback IPv4/IPv6 peers with forged loopback Host & Origin -> 403.
        let non_loopback_peers = [
            IpAddr::V4(Ipv4Addr::new(203, 0, 113, 7)),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 50)),
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 2)),
            IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 1)),
            IpAddr::V6(Ipv4Addr::new(192, 168, 1, 50).to_ipv6_mapped()),
        ];
        for peer in non_loopback_peers {
            let err = super::check_unauth_loopback_request(
                peer,
                Some("127.0.0.1:8417"),
                Some("http://127.0.0.1:8417"),
            )
            .unwrap_err();
            assert!(
                err.contains("forbidden peer"),
                "non-loopback peer {peer} must be rejected even with forged Host: {err}"
            );
        }

        // Loopback peers (v4, v6, IPv4-mapped v6) with valid Host/Origin pass.
        for peer in [
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            IpAddr::V6(Ipv4Addr::LOCALHOST.to_ipv6_mapped()),
        ] {
            assert!(
                super::check_unauth_loopback_request(
                    peer,
                    Some("127.0.0.1:8417"),
                    Some("http://127.0.0.1:8417"),
                )
                .is_ok(),
                "loopback peer {peer} with loopback Host/Origin should pass"
            );
            assert!(
                super::check_unauth_loopback_request(peer, Some("evil.example"), None).is_err(),
                "loopback peer with non-loopback Host must still be rejected"
            );
            assert!(
                super::check_unauth_loopback_request(
                    peer,
                    Some("127.0.0.1"),
                    Some("https://evil.example"),
                )
                .is_err(),
                "loopback peer with cross-origin Origin must still be rejected"
            );
        }
    }

    /// CVE-2026-82533: starting `serve` registers its bound TCP port in
    /// `ka_sandbox::is_control_port` so sandboxed bash children cannot curl it.
    #[tokio::test]
    async fn serve_registers_bound_port_as_sandbox_control_port() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        assert!(
            !ka_sandbox::is_control_port(addr.port()),
            "fresh ephemeral port should not yet be registered"
        );
        let task = tokio::spawn(super::serve(
            listener,
            None,
            Vec::new(),
            embedded(),
            Some(Config::default()),
        ));
        let (status, _) = http_get(addr, "/health", None).await;
        assert_eq!(status, 200);
        assert!(
            ka_sandbox::is_control_port(addr.port()),
            "serve must register its bound port in ka_sandbox::is_control_port"
        );
        task.abort();
    }
}
