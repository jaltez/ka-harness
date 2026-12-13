//! Zero-SDK OpenTelemetry `gen_ai` semantic-conventions trace exporter.
//!
//! Emits OTLP/HTTP JSON (`ExportTraceServiceRequest`) using ka's existing
//! `serde_json` + `reqwest` stack — zero `opentelemetry-*` crate dependencies
//! so the ≤10 MB musl binary and `cargo xtask deps` allowlist stay intact.
//!
//! Completely inert unless configured via `[telemetry]` in `ka.toml`,
//! `KA_TELEMETRY__*` env vars, or `OTEL_EXPORTER_OTLP[_TRACES]_ENDPOINT`.
//! Privacy-first: prompts, assistant replies, and tool arguments/outputs are
//! stripped unless `include_content = true`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ka_engine::config::TelemetryConfig;
use ka_engine::hands::secrets;
use ka_protocol::{ContextMeter, DeltaKind, ErrorClass, Event, Stop, Usage};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const SCOPE_NAME: &str = "ka.otel";
const KA_VERSION: &str = env!("KA_VERSION");
const HTTP_TIMEOUT: Duration = Duration::from_secs(3);
const MAX_CONTENT_BYTES: usize = 32 * 1024;
const MAX_TOOL_CONTENT_BYTES: usize = 16 * 1024;
const MAX_IN_FLIGHT: usize = 16;

const SPAN_KIND_INTERNAL: u8 = 1;
const SPAN_KIND_CLIENT: u8 = 3;
const STATUS_OK: u8 = 1;
const STATUS_ERROR: u8 = 2;

static RNG_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Resolved, ready-to-use telemetry configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedTelemetry {
    otlp_endpoint: Option<String>,
    otlp_headers: Vec<(String, String)>,
    file: Option<PathBuf>,
    service_name: String,
    include_content: bool,
}

#[derive(Debug, Clone)]
struct ModelIdentity {
    provider: Option<String>,
    model: String,
}

impl ModelIdentity {
    fn from_selector(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match ka_dialect::parse_selector(trimmed) {
            Ok(sel) => Some(Self {
                provider: Some(sel.vendor),
                model: sel.model,
            }),
            Err(_) => Some(Self {
                provider: None,
                model: trimmed.to_string(),
            }),
        }
    }
}

#[derive(Debug, Clone)]
struct SpanEvent {
    time_ns: u128,
    name: &'static str,
    attributes: Vec<Value>,
}

#[derive(Debug, Clone)]
struct ActiveTool {
    span_id: String,
    parent_span_id: String,
    tool: String,
    call_id: String,
    start_ns: u128,
    arguments: Option<String>,
    output: Option<String>,
    model: Option<ModelIdentity>,
}

#[derive(Debug, Clone)]
struct ActiveTurn {
    span_id: String,
    start_ns: u128,
    context: ContextMeter,
    model: Option<ModelIdentity>,
    prompt: Option<String>,
    response: String,
    events: Vec<SpanEvent>,
    last_error_class: Option<&'static str>,
    last_error_message: Option<String>,
}

#[derive(Debug, Clone)]
struct ActiveSession {
    trace_id: String,
    span_id: String,
    strand_id: Option<String>,
    start_ns: u128,
    turns: u64,
    total_input: u64,
    total_output: u64,
    total_cache_read: u64,
    total_cache_write: u64,
    total_cost: f64,
    has_error: bool,
    events: Vec<SpanEvent>,
}

/// Shared HTTP delivery target (cheaply cloned into background flush tasks).
#[derive(Clone)]
struct HttpSink {
    client: reqwest::Client,
    endpoint: String,
    headers: reqwest::header::HeaderMap,
    warned: Arc<AtomicBool>,
}

/// Zero-SDK OpenTelemetry `gen_ai` trace exporter.
pub struct OtelExporter {
    service_name: String,
    include_content: bool,
    file: Option<PathBuf>,
    http: Option<HttpSink>,
    warned_file: Arc<AtomicBool>,
    seed: [u8; 32],
    span_seq: u64,
    model: Option<ModelIdentity>,
    pending_prompt: Option<String>,
    session: ActiveSession,
    active_turn: Option<ActiveTurn>,
    active_tools: HashMap<String, ActiveTool>,
    finished_spans: Vec<Value>,
    in_flight: Vec<tokio::task::JoinHandle<()>>,
    session_closed: bool,
}

impl OtelExporter {
    /// Construct an exporter if any sink (`otlp_endpoint`, `file`, or
    /// `OTEL_EXPORTER_OTLP[_TRACES]_ENDPOINT`) is active; otherwise returns
    /// `None` with zero allocations, zero spawned tasks, and zero network I/O.
    pub fn from_config(
        cfg: &TelemetryConfig,
        initial_model: Option<&str>,
        offline: bool,
    ) -> Option<Self> {
        let resolved = resolve_config(cfg, offline, |k| std::env::var(k).ok())?;
        Some(Self::from_resolved(resolved, initial_model))
    }

    fn from_resolved(resolved: ResolvedTelemetry, initial_model: Option<&str>) -> Self {
        let seed = random_seed_32();
        let warned_http = Arc::new(AtomicBool::new(false));
        let http = resolved
            .otlp_endpoint
            .and_then(|endpoint| build_http_sink(endpoint, &resolved.otlp_headers, &warned_http));
        let mut exporter = Self {
            service_name: resolved.service_name,
            include_content: resolved.include_content,
            file: resolved.file,
            http,
            warned_file: Arc::new(AtomicBool::new(false)),
            seed,
            span_seq: 0,
            model: initial_model.and_then(ModelIdentity::from_selector),
            pending_prompt: None,
            session: ActiveSession {
                trace_id: String::new(),
                span_id: String::new(),
                strand_id: None,
                start_ns: now_unix_nanos(),
                turns: 0,
                total_input: 0,
                total_output: 0,
                total_cache_read: 0,
                total_cache_write: 0,
                total_cost: 0.0,
                has_error: false,
                events: Vec::new(),
            },
            active_turn: None,
            active_tools: HashMap::new(),
            finished_spans: Vec::new(),
            in_flight: Vec::new(),
            session_closed: false,
        };
        exporter.session.trace_id = exporter.next_trace_id();
        exporter.session.span_id = exporter.next_span_id();
        exporter
    }

    /// Record the user prompt about to be sent for the next turn.
    /// No-op unless `include_content = true` (privacy-first default).
    pub fn record_prompt(&mut self, text: &str) {
        if !self.include_content {
            return;
        }
        let redacted = secrets::redact(text);
        self.pending_prompt = Some(truncate_utf8(&redacted, MAX_CONTENT_BYTES).to_string());
    }

    /// Feed one engine [`Event`] into the trace state machine.
    pub fn on_event(&mut self, event: &Event) {
        match event {
            Event::SessionInfo { id } => self.on_session_info(id),
            Event::ModelChanged { selector } => {
                if let Some(m) = ModelIdentity::from_selector(selector) {
                    self.model = Some(m);
                }
            }
            Event::TurnStarted { context } => self.on_turn_started(*context),
            Event::ContextMeter { used, window } => {
                if let Some(turn) = &mut self.active_turn {
                    turn.context = ContextMeter {
                        used: *used,
                        window: *window,
                    };
                }
            }
            Event::Delta { kind } => {
                if self.include_content {
                    if let DeltaKind::Text(chunk) = kind {
                        if let Some(turn) = &mut self.active_turn {
                            // Accumulate the raw chunk: a secret split
                            // across chunks defeats per-chunk redaction,
                            // so the assembled response is redacted when
                            // the turn span is built.
                            push_capped(&mut turn.response, chunk, MAX_CONTENT_BYTES);
                        }
                    }
                }
            }
            Event::CallStarted { tool, id, detail } => self.on_call_started(tool, id, detail),
            Event::CallOutput { id, excerpt, .. } => {
                if self.include_content {
                    if let Some(call) = self.active_tools.get_mut(id) {
                        // Tool output is not secret-redacted upstream.
                        let redacted = secrets::redact(excerpt);
                        let clipped = truncate_utf8(&redacted, MAX_TOOL_CONTENT_BYTES).to_string();
                        call.output = Some(clipped);
                    }
                }
            }
            Event::CallFinished { tool, id, ok } => self.on_call_finished(tool, id, *ok),
            Event::Error {
                class,
                retryable,
                message,
            } => self.on_error(*class, *retryable, message),
            Event::TurnFinished { stop, usage } => {
                self.on_turn_finished(*stop, *usage);
                self.flush_nonblocking();
            }
            _ => {}
        }
    }

    fn on_session_info(&mut self, strand_id: &str) {
        if self.session.strand_id.as_deref() == Some(strand_id) {
            return;
        }
        let has_activity = self.session.turns > 0
            || self.active_turn.is_some()
            || !self.active_tools.is_empty()
            || !self.finished_spans.is_empty();
        if !has_activity {
            // Bootstrap announcement before the first turn: adopt deterministic
            // traceId derived from the strand id without splitting the trace.
            self.session.strand_id = Some(strand_id.to_string());
            self.session.trace_id = trace_id_from_strand(strand_id);
            return;
        }
        // Session switch mid-process (e.g. TUI `/session`): finalize the old
        // session span and open a fresh trace for the new strand.
        self.close_dangling_and_session();
        self.flush_nonblocking();
        self.session = ActiveSession {
            trace_id: trace_id_from_strand(strand_id),
            span_id: self.next_span_id(),
            strand_id: Some(strand_id.to_string()),
            start_ns: now_unix_nanos(),
            turns: 0,
            total_input: 0,
            total_output: 0,
            total_cache_read: 0,
            total_cache_write: 0,
            total_cost: 0.0,
            has_error: false,
            events: Vec::new(),
        };
        self.session_closed = false;
    }

    fn on_turn_started(&mut self, context: ContextMeter) {
        // Close any stale unclosed turn defensively before opening a new one.
        if self.active_turn.is_some() {
            self.finish_active_turn(Stop::Aborted, Usage::default());
        }
        let span_id = self.next_span_id();
        let prompt = if self.include_content {
            self.pending_prompt.take()
        } else {
            None
        };
        self.active_turn = Some(ActiveTurn {
            span_id,
            start_ns: now_unix_nanos(),
            context,
            model: self.model.clone(),
            prompt,
            response: String::new(),
            events: Vec::new(),
            last_error_class: None,
            last_error_message: None,
        });
    }

    fn on_call_started(&mut self, tool: &str, id: &str, detail: &str) {
        let parent_span_id = self
            .active_turn
            .as_ref()
            .map(|t| t.span_id.clone())
            .unwrap_or_else(|| self.session.span_id.clone());
        let span_id = self.next_span_id();
        let arguments = if self.include_content && !detail.is_empty() {
            let redacted = secrets::redact(detail);
            Some(truncate_utf8(&redacted, MAX_TOOL_CONTENT_BYTES).to_string())
        } else {
            None
        };
        self.active_tools.insert(
            id.to_string(),
            ActiveTool {
                span_id,
                parent_span_id,
                tool: tool.to_string(),
                call_id: id.to_string(),
                start_ns: now_unix_nanos(),
                arguments,
                output: None,
                model: self.model.clone(),
            },
        );
    }

    fn on_call_finished(&mut self, tool: &str, id: &str, ok: bool) {
        let end_ns = now_unix_nanos();
        let call = self.active_tools.remove(id).unwrap_or_else(|| {
            let parent_span_id = self
                .active_turn
                .as_ref()
                .map(|t| t.span_id.clone())
                .unwrap_or_else(|| self.session.span_id.clone());
            ActiveTool {
                span_id: self.next_span_id(),
                parent_span_id,
                tool: tool.to_string(),
                call_id: id.to_string(),
                start_ns: end_ns,
                arguments: None,
                output: None,
                model: self.model.clone(),
            }
        });
        let span = self.build_tool_span(call, ok, end_ns);
        self.finished_spans.push(span);
    }

    fn on_error(&mut self, class: ErrorClass, retryable: bool, message: &str) {
        let class_name = error_class_name(class);
        let mut attrs = vec![
            attr_str("error.type", class_name),
            attr_bool("ka.error.retryable", retryable),
        ];
        if self.include_content && !message.is_empty() {
            let redacted = secrets::redact(message);
            attrs.push(attr_str(
                "error.message",
                truncate_utf8(&redacted, MAX_TOOL_CONTENT_BYTES),
            ));
        }
        let evt = SpanEvent {
            time_ns: now_unix_nanos(),
            name: "error",
            attributes: attrs,
        };
        if let Some(turn) = &mut self.active_turn {
            turn.last_error_class = Some(class_name);
            if self.include_content && !message.is_empty() {
                let redacted = secrets::redact(message);
                turn.last_error_message =
                    Some(truncate_utf8(&redacted, MAX_TOOL_CONTENT_BYTES).to_string());
            }
            turn.events.push(evt);
        } else {
            self.session.has_error = true;
            self.session.events.push(evt);
        }
    }

    fn on_turn_finished(&mut self, stop: Stop, usage: Usage) {
        self.finish_active_turn(stop, usage);
    }

    fn finish_active_turn(&mut self, stop: Stop, usage: Usage) {
        let end_ns = now_unix_nanos();
        // Close any tool calls that belonged to this turn without a CallFinished.
        if let Some(turn) = &self.active_turn {
            let turn_span_id = turn.span_id.clone();
            let dangling_ids: Vec<String> = self
                .active_tools
                .iter()
                .filter(|(_, c)| c.parent_span_id == turn_span_id)
                .map(|(k, _)| k.clone())
                .collect();
            for id in dangling_ids {
                if let Some(call) = self.active_tools.remove(&id) {
                    let span = self.build_tool_span(call, false, end_ns);
                    self.finished_spans.push(span);
                }
            }
        }
        let turn = self.active_turn.take().unwrap_or_else(|| ActiveTurn {
            span_id: self.next_span_id(),
            start_ns: end_ns,
            context: ContextMeter::default(),
            model: self.model.clone(),
            prompt: None,
            response: String::new(),
            events: Vec::new(),
            last_error_class: None,
            last_error_message: None,
        });

        self.session.turns = self.session.turns.saturating_add(1);
        self.session.total_input = self.session.total_input.saturating_add(usage.input);
        self.session.total_output = self.session.total_output.saturating_add(usage.output);
        self.session.total_cache_read = self
            .session
            .total_cache_read
            .saturating_add(usage.cache_read);
        self.session.total_cache_write = self
            .session
            .total_cache_write
            .saturating_add(usage.cache_write);
        if usage.cost.is_finite() {
            self.session.total_cost += usage.cost;
        }
        if matches!(stop, Stop::Error) {
            self.session.has_error = true;
        }

        let span = self.build_turn_span(turn, stop, usage, end_ns);
        self.finished_spans.push(span);
    }

    fn close_dangling_and_session(&mut self) {
        if self.session_closed {
            return;
        }
        self.session_closed = true;
        let end_ns = now_unix_nanos();
        // Close any still-open tool spans.
        let dangling: Vec<ActiveTool> = self.active_tools.drain().map(|(_, v)| v).collect();
        for call in dangling {
            let span = self.build_tool_span(call, false, end_ns);
            self.finished_spans.push(span);
        }
        // Close any still-open turn span.
        if self.active_turn.is_some() {
            self.finish_active_turn(Stop::Aborted, Usage::default());
        }
        let session_span = self.build_session_span(end_ns);
        self.finished_spans.push(session_span);
    }

    fn build_tool_span(&self, call: ActiveTool, ok: bool, end_ns: u128) -> Value {
        let end_ns = end_ns.max(call.start_ns);
        let mut attrs = Vec::with_capacity(10);
        attrs.push(attr_str("gen_ai.operation.name", "execute_tool"));
        attrs.push(attr_str("gen_ai.tool.name", &call.tool));
        attrs.push(attr_str("gen_ai.tool.call.id", &call.call_id));
        attrs.push(attr_str("ka.tool.name", &call.tool));
        attrs.push(attr_bool("ka.tool.ok", ok));
        if let Some(strand) = &self.session.strand_id {
            attrs.push(attr_str("ka.strand.id", strand));
        }
        if let Some(m) = call.model.as_ref().or(self.model.as_ref()) {
            push_model_attrs(&mut attrs, m);
        }
        if self.include_content {
            if let Some(args) = &call.arguments {
                attrs.push(attr_str("gen_ai.tool.call.arguments", args));
            }
            if let Some(out) = &call.output {
                attrs.push(attr_str("gen_ai.tool.call.result", out));
            }
        }
        let status = if ok {
            json!({ "code": STATUS_OK })
        } else {
            json!({ "code": STATUS_ERROR, "message": "tool execution failed" })
        };
        build_span_object(
            &self.session.trace_id,
            &call.span_id,
            Some(&call.parent_span_id),
            &format!("execute_tool {}", call.tool),
            SPAN_KIND_INTERNAL,
            call.start_ns,
            end_ns,
            attrs,
            &[],
            status,
        )
    }

    fn build_turn_span(&self, turn: ActiveTurn, stop: Stop, usage: Usage, end_ns: u128) -> Value {
        let end_ns = end_ns.max(turn.start_ns);
        let model = turn.model.as_ref().or(self.model.as_ref());
        let name = match model {
            Some(m) => format!("chat {}", m.model),
            None => "chat".to_string(),
        };
        let mut attrs = Vec::with_capacity(14);
        attrs.push(attr_str("gen_ai.operation.name", "chat"));
        if let Some(m) = model {
            push_model_attrs(&mut attrs, m);
        }
        attrs.push(attr_int("gen_ai.usage.input_tokens", usage.input));
        attrs.push(attr_int("gen_ai.usage.output_tokens", usage.output));
        attrs.push(attr_int(
            "gen_ai.usage.cache_read.input_tokens",
            usage.cache_read,
        ));
        attrs.push(attr_int(
            "gen_ai.usage.cache_creation.input_tokens",
            usage.cache_write,
        ));
        attrs.push(attr_double("ka.cost.usd", usage.cost));
        attrs.push(attr_str("ka.turn.stop", stop_name(stop)));
        if let Some(strand) = &self.session.strand_id {
            attrs.push(attr_str("ka.strand.id", strand));
        }
        if turn.context.window > 0 || turn.context.used > 0 {
            attrs.push(attr_int("ka.context.used", turn.context.used));
            attrs.push(attr_int("ka.context.window", turn.context.window));
        }
        if self.include_content {
            if let Some(prompt) = &turn.prompt {
                attrs.push(attr_str("gen_ai.input.messages", prompt));
            }
            if !turn.response.is_empty() {
                // Redact the assembled response here: secrets split
                // across Delta chunks are only visible in the whole
                // string, not in any single chunk.
                let redacted = secrets::redact(&turn.response);
                attrs.push(attr_str("gen_ai.output.messages", &redacted));
            }
        }
        let status = match stop {
            Stop::Error => {
                let msg = turn
                    .last_error_message
                    .as_deref()
                    .or(turn.last_error_class)
                    .unwrap_or("turn error");
                json!({ "code": STATUS_ERROR, "message": msg })
            }
            Stop::Aborted => json!({ "code": STATUS_ERROR, "message": "aborted" }),
            Stop::Done | Stop::Length => json!({ "code": STATUS_OK }),
        };
        build_span_object(
            &self.session.trace_id,
            &turn.span_id,
            Some(&self.session.span_id),
            &name,
            SPAN_KIND_CLIENT,
            turn.start_ns,
            end_ns,
            attrs,
            &turn.events,
            status,
        )
    }

    fn build_session_span(&self, end_ns: u128) -> Value {
        let end_ns = end_ns.max(self.session.start_ns);
        let mut attrs = Vec::with_capacity(11);
        if let Some(strand) = &self.session.strand_id {
            attrs.push(attr_str("ka.strand.id", strand));
        }
        if let Some(m) = &self.model {
            push_model_attrs(&mut attrs, m);
        }
        attrs.push(attr_int("ka.turns", self.session.turns));
        if self.session.turns > 0 {
            attrs.push(attr_int(
                "gen_ai.usage.input_tokens",
                self.session.total_input,
            ));
            attrs.push(attr_int(
                "gen_ai.usage.output_tokens",
                self.session.total_output,
            ));
            attrs.push(attr_int(
                "gen_ai.usage.cache_read.input_tokens",
                self.session.total_cache_read,
            ));
            attrs.push(attr_int(
                "gen_ai.usage.cache_creation.input_tokens",
                self.session.total_cache_write,
            ));
            attrs.push(attr_double("ka.cost.usd", self.session.total_cost));
        }
        let status = if self.session.has_error {
            json!({ "code": STATUS_ERROR, "message": "session encountered error" })
        } else {
            json!({ "code": STATUS_OK })
        };
        build_span_object(
            &self.session.trace_id,
            &self.session.span_id,
            None,
            "ka.session",
            SPAN_KIND_INTERNAL,
            self.session.start_ns,
            end_ns,
            attrs,
            &self.session.events,
            status,
        )
    }

    /// Drain buffered finished spans into an OTLP `ExportTraceServiceRequest`
    /// JSON object, or `None` when the buffer is empty.
    fn take_payload(&mut self) -> Option<Value> {
        if self.finished_spans.is_empty() {
            return None;
        }
        let spans = std::mem::take(&mut self.finished_spans);
        Some(wrap_export_request(&self.service_name, spans))
    }

    /// Best-effort non-blocking flush triggered on `TurnFinished`.
    /// Writes to the local JSONL file synchronously (fast local append) and
    /// spawns HTTP delivery onto the Tokio runtime without blocking the turn.
    fn flush_nonblocking(&mut self) {
        if self.file.is_none() && self.http.is_none() {
            return;
        }
        let Some(payload) = self.take_payload() else {
            return;
        };
        if let Some(path) = &self.file {
            append_jsonl(path, &payload, &self.warned_file);
        }
        if let Some(http) = self.http.clone() {
            self.in_flight.retain(|h| !h.is_finished());
            if self.in_flight.len() < MAX_IN_FLIGHT {
                if let Ok(rt) = tokio::runtime::Handle::try_current() {
                    let handle = rt.spawn(async move {
                        post_otlp(&http, &payload).await;
                    });
                    self.in_flight.push(handle);
                }
            }
        }
    }

    /// Flush all buffered spans and await HTTP delivery (bounded by
    /// `HTTP_TIMEOUT`). Best-effort: never panics or returns an error.
    pub async fn flush(&mut self) {
        if self.file.is_none() && self.http.is_none() {
            return;
        }
        if let Some(payload) = self.take_payload() {
            if let Some(path) = &self.file {
                append_jsonl(path, &payload, &self.warned_file);
            }
            if let Some(http) = &self.http {
                post_otlp(http, &payload).await;
            }
        }
    }

    /// Finalize the session span, flush remaining spans, and await any
    /// in-flight background HTTP exports up to `HTTP_TIMEOUT`.
    pub async fn finish(&mut self) {
        self.close_dangling_and_session();
        self.flush().await;
        let handles = std::mem::take(&mut self.in_flight);
        if !handles.is_empty() {
            let _ = tokio::time::timeout(HTTP_TIMEOUT, async {
                for handle in handles {
                    let _ = handle.await;
                }
            })
            .await;
        }
    }

    fn next_trace_id(&mut self) -> String {
        self.span_seq = self.span_seq.saturating_add(1);
        let mut h = Sha256::new();
        h.update(b"ka.otel.trace.rand:");
        h.update(self.seed);
        h.update(self.span_seq.to_le_bytes());
        let digest = h.finalize();
        let mut bytes = [0u8; 16];
        bytes.copy_from_slice(&digest[..16]);
        if bytes.iter().all(|&b| b == 0) {
            bytes[15] = 1;
        }
        encode_hex(&bytes)
    }

    fn next_span_id(&mut self) -> String {
        self.span_seq = self.span_seq.saturating_add(1);
        let mut h = Sha256::new();
        h.update(b"ka.otel.span:");
        h.update(self.seed);
        h.update(self.span_seq.to_le_bytes());
        let digest = h.finalize();
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&digest[..8]);
        if bytes.iter().all(|&b| b == 0) {
            bytes[7] = 1;
        }
        encode_hex(&bytes)
    }
}

/// Resolve `[telemetry]` config + standard OTel environment variables.
/// Returns `None` when both HTTP endpoint and local file sink are disabled.
fn resolve_config(
    cfg: &TelemetryConfig,
    offline: bool,
    env_get: impl Fn(&str) -> Option<String>,
) -> Option<ResolvedTelemetry> {
    let endpoint = if offline {
        None
    } else {
        cfg.otlp_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                env_get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                env_get("OTEL_EXPORTER_OTLP_ENDPOINT")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .map(|base| append_traces_path(&base))
            })
    };

    let file = cfg
        .file
        .as_ref()
        .filter(|p| !p.as_os_str().is_empty())
        .cloned();

    if endpoint.is_none() && file.is_none() {
        return None;
    }

    let service_name = cfg
        .service_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            env_get("OTEL_SERVICE_NAME")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| ka_engine::config::DEFAULT_TELEMETRY_SERVICE_NAME.to_string());

    // Lower-priority env headers (`OTEL_EXPORTER_OTLP_HEADERS`), overridden by
    // explicit `[telemetry] otlp_headers` entries (which support `!env:VAR`).
    let mut headers: Vec<(String, String)> = Vec::new();
    if let Some(raw_env) = env_get("OTEL_EXPORTER_OTLP_HEADERS") {
        for (name, val) in parse_otel_headers_env(&raw_env) {
            upsert_header(&mut headers, name, val);
        }
    }
    for (name, raw_val) in &cfg.otlp_headers {
        let trimmed_name = name.trim();
        if trimmed_name.is_empty() {
            continue;
        }
        if let Some(resolved_val) = resolve_header_value(raw_val, &env_get) {
            upsert_header(&mut headers, trimmed_name.to_string(), resolved_val);
        }
    }

    Some(ResolvedTelemetry {
        otlp_endpoint: endpoint,
        otlp_headers: headers,
        file,
        service_name,
        include_content: cfg.effective_include_content(),
    })
}

fn upsert_header(headers: &mut Vec<(String, String)>, name: String, value: String) {
    if let Some(slot) = headers
        .iter_mut()
        .find(|(k, _)| k.eq_ignore_ascii_case(&name))
    {
        slot.1 = value;
    } else {
        headers.push((name, value));
    }
}

/// Append `/v1/traces` to `OTEL_EXPORTER_OTLP_ENDPOINT` per the OTLP/HTTP
/// specification unless it already ends with `/v1/traces`.
fn append_traces_path(base: &str) -> String {
    let trimmed = base.trim_end_matches('/');
    if trimmed.ends_with("/v1/traces") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1/traces")
    }
}

/// Parse W3C/OTel `OTEL_EXPORTER_OTLP_HEADERS` (`k1=v1,k2=v2`).
fn parse_otel_headers_env(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let Some((k, v)) = part.split_once('=') else {
            continue;
        };
        let k = k.trim();
        let v = v.trim();
        if !k.is_empty()
            && !k.contains('\r')
            && !k.contains('\n')
            && !v.contains('\r')
            && !v.contains('\n')
        {
            out.push((k.to_string(), v.to_string()));
        }
    }
    out
}

/// Resolve literal or `!env:VAR` header values. Supports both standalone
/// `"!env:TOKEN"` and inline `"Bearer !env:TOKEN"`. Returns `None` if a
/// referenced environment variable is unset/empty or produces CR/LF.
fn resolve_header_value(raw: &str, env_get: &impl Fn(&str) -> Option<String>) -> Option<String> {
    if !raw.contains("!env:") {
        if raw.contains('\r') || raw.contains('\n') {
            return None;
        }
        return Some(raw.to_string());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(idx) = rest.find("!env:") {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 5..];
        let name_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if name_len == 0 {
            return None;
        }
        let var_name = &after[..name_len];
        let val = env_get(var_name)?;
        if val.is_empty() || val.contains('\r') || val.contains('\n') {
            return None;
        }
        out.push_str(&val);
        rest = &after[name_len..];
    }
    out.push_str(rest);
    if out.contains('\r') || out.contains('\n') {
        return None;
    }
    Some(out)
}

fn build_http_sink(
    endpoint: String,
    headers: &[(String, String)],
    warned: &Arc<AtomicBool>,
) -> Option<HttpSink> {
    if !endpoint.starts_with("http://") && !endpoint.starts_with("https://") {
        warn_once(
            warned,
            &format!("invalid OTLP endpoint {endpoint:?} (expected http:// or https://)"),
        );
        return None;
    }
    let client = match reqwest::Client::builder().timeout(HTTP_TIMEOUT).build() {
        Ok(c) => c,
        Err(e) => {
            warn_once(warned, &format!("OTLP HTTP client init failed: {e}"));
            return None;
        }
    };
    let mut header_map = reqwest::header::HeaderMap::new();
    for (name, value) in headers {
        let Ok(hname) = reqwest::header::HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        let Ok(hval) = reqwest::header::HeaderValue::from_str(value) else {
            continue;
        };
        header_map.insert(hname, hval);
    }
    Some(HttpSink {
        client,
        endpoint,
        headers: header_map,
        warned: Arc::clone(warned),
    })
}

fn append_jsonl(path: &Path, payload: &Value, warned: &Arc<AtomicBool>) {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        if let Err(e) = std::fs::create_dir_all(parent) {
            warn_once(
                warned,
                &format!("telemetry file mkdir {}: {e}", parent.display()),
            );
            return;
        }
    }
    let line = match serde_json::to_string(payload) {
        Ok(s) => s,
        Err(e) => {
            warn_once(warned, &format!("telemetry JSON encode failed: {e}"));
            return;
        }
    };
    let mut open = std::fs::OpenOptions::new();
    open.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Content attributes may hold redacted-but-sensitive material; keep
        // the local sink owner-only.
        open.mode(0o600);
    }
    let mut file = match open.open(path) {
        Ok(f) => f,
        Err(e) => {
            warn_once(warned, &format!("telemetry file {}: {e}", path.display()));
            return;
        }
    };
    if let Err(e) = writeln!(file, "{line}") {
        warn_once(
            warned,
            &format!("telemetry file write {}: {e}", path.display()),
        );
    }
}

async fn post_otlp(sink: &HttpSink, payload: &Value) {
    let body = match serde_json::to_vec(payload) {
        Ok(b) => b,
        Err(e) => {
            warn_once(&sink.warned, &format!("OTLP JSON encode failed: {e}"));
            return;
        }
    };
    let resp = sink
        .client
        .post(&sink.endpoint)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header(reqwest::header::USER_AGENT, format!("ka/{KA_VERSION}"))
        .headers(sink.headers.clone())
        .body(body)
        .send()
        .await;
    match resp {
        Ok(r) if r.status().is_success() => {}
        Ok(r) => {
            warn_once(
                &sink.warned,
                &format!(
                    "OTLP export to {} returned HTTP {}",
                    sink.endpoint,
                    r.status()
                ),
            );
        }
        Err(e) => {
            warn_once(
                &sink.warned,
                &format!("OTLP export to {} failed: {e}", sink.endpoint),
            );
        }
    }
}

fn warn_once(flag: &AtomicBool, msg: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        eprintln!("ka: telemetry: {msg}");
    }
}

fn wrap_export_request(service_name: &str, spans: Vec<Value>) -> Value {
    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    attr_str("service.name", service_name),
                    attr_str("service.version", KA_VERSION),
                ]
            },
            "scopeSpans": [{
                "scope": {
                    "name": SCOPE_NAME,
                    "version": KA_VERSION,
                },
                "spans": spans,
            }]
        }]
    })
}

#[allow(clippy::too_many_arguments)]
fn build_span_object(
    trace_id: &str,
    span_id: &str,
    parent_span_id: Option<&str>,
    name: &str,
    kind: u8,
    start_ns: u128,
    end_ns: u128,
    attributes: Vec<Value>,
    events: &[SpanEvent],
    status: Value,
) -> Value {
    let mut obj = Map::with_capacity(10);
    obj.insert("traceId".to_string(), Value::String(trace_id.to_string()));
    obj.insert("spanId".to_string(), Value::String(span_id.to_string()));
    if let Some(parent) = parent_span_id {
        obj.insert(
            "parentSpanId".to_string(),
            Value::String(parent.to_string()),
        );
    }
    obj.insert("name".to_string(), Value::String(name.to_string()));
    obj.insert("kind".to_string(), Value::from(kind));
    obj.insert(
        "startTimeUnixNano".to_string(),
        Value::String(start_ns.to_string()),
    );
    obj.insert(
        "endTimeUnixNano".to_string(),
        Value::String(end_ns.to_string()),
    );
    obj.insert("attributes".to_string(), Value::Array(attributes));
    if !events.is_empty() {
        let evs = events
            .iter()
            .map(|e| {
                json!({
                    "timeUnixNano": e.time_ns.to_string(),
                    "name": e.name,
                    "attributes": e.attributes,
                })
            })
            .collect();
        obj.insert("events".to_string(), Value::Array(evs));
    }
    obj.insert("status".to_string(), status);
    Value::Object(obj)
}

fn push_model_attrs(attrs: &mut Vec<Value>, m: &ModelIdentity) {
    if let Some(provider) = &m.provider {
        attrs.push(attr_str("gen_ai.system", provider));
        attrs.push(attr_str("gen_ai.provider.name", provider));
    }
    attrs.push(attr_str("gen_ai.request.model", &m.model));
}

fn attr_str(key: &str, value: &str) -> Value {
    json!({ "key": key, "value": { "stringValue": value } })
}

fn attr_int(key: &str, value: u64) -> Value {
    let clamped = i64::try_from(value).unwrap_or(i64::MAX);
    json!({ "key": key, "value": { "intValue": clamped.to_string() } })
}

fn attr_double(key: &str, value: f64) -> Value {
    let safe = if value.is_finite() { value } else { 0.0 };
    json!({ "key": key, "value": { "doubleValue": safe } })
}

fn attr_bool(key: &str, value: bool) -> Value {
    json!({ "key": key, "value": { "boolValue": value } })
}

fn stop_name(stop: Stop) -> &'static str {
    match stop {
        Stop::Done => "done",
        Stop::Length => "length",
        Stop::Aborted => "aborted",
        Stop::Error => "error",
    }
}

fn error_class_name(class: ErrorClass) -> &'static str {
    match class {
        ErrorClass::Auth => "auth",
        ErrorClass::RateLimit => "rate_limit",
        ErrorClass::Overflow => "overflow",
        ErrorClass::Network => "network",
        ErrorClass::Protocol => "protocol",
        ErrorClass::Unsupported => "unsupported",
        ErrorClass::Internal => "internal",
    }
}

fn now_unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn trace_id_from_strand(strand_id: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"ka.otel.trace:");
    h.update(strand_id.as_bytes());
    let digest = h.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    if bytes.iter().all(|&b| b == 0) {
        bytes[15] = 1;
    }
    encode_hex(&bytes)
}

fn random_seed_32() -> [u8; 32] {
    let mut bytes = [0u8; 32];
    let filled = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut bytes))
        .is_ok();
    if !filled {
        use std::hash::{BuildHasher, Hasher};
        let mut h = Sha256::new();
        for _ in 0..4 {
            let state = std::collections::hash_map::RandomState::new();
            h.update(state.build_hasher().finish().to_le_bytes());
        }
        h.update(now_unix_nanos().to_le_bytes());
        h.update(std::process::id().to_le_bytes());
        h.update(RNG_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        bytes.copy_from_slice(&h.finalize());
    }
    bytes
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// MSRV 1.85-safe UTF-8 prefix truncation at a valid character boundary.
fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn push_capped(dst: &mut String, chunk: &str, cap: usize) {
    if dst.len() >= cap {
        return;
    }
    let remaining = cap - dst.len();
    dst.push_str(truncate_utf8(chunk, remaining));
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn temp_path(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("ka-otel-{tag}-{}-{n}.jsonl", std::process::id()))
    }

    fn in_memory_exporter(
        service_name: &str,
        include_content: bool,
        model: Option<&str>,
    ) -> OtelExporter {
        OtelExporter::from_resolved(
            ResolvedTelemetry {
                otlp_endpoint: None,
                otlp_headers: Vec::new(),
                file: None,
                service_name: service_name.to_string(),
                include_content,
            },
            model,
        )
    }

    fn attr_map(span: &Value) -> HashMap<String, Value> {
        span["attributes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|kv| (kv["key"].as_str().unwrap().to_string(), kv["value"].clone()))
            .collect()
    }

    fn is_lower_hex(s: &str, len: usize) -> bool {
        s.len() == len
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            && s.bytes().any(|b| b != b'0')
    }

    #[test]
    fn builds_valid_otlp_payload_with_parent_child_spans_and_gen_ai_attributes() {
        let mut exp = in_memory_exporter("ka-test", false, Some("anthropic/claude-sonnet-5@high"));
        exp.on_event(&Event::SessionInfo {
            id: "strand-42".into(),
        });
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter {
                used: 1200,
                window: 200_000,
            },
        });
        exp.on_event(&Event::CallStarted {
            tool: "read".into(),
            id: "call_1".into(),
            detail: "src/main.rs".into(),
        });
        exp.on_event(&Event::CallOutput {
            tool: "read".into(),
            id: "call_1".into(),
            excerpt: "fn main() {}".into(),
            is_error: false,
            spill: None,
        });
        exp.on_event(&Event::CallFinished {
            tool: "read".into(),
            id: "call_1".into(),
            ok: true,
        });
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage {
                input: 1500,
                output: 320,
                cache_read: 900,
                cache_write: 100,
                cost: 0.0125,
            },
        });
        exp.close_dangling_and_session();

        let payload = exp.take_payload().expect("expected buffered spans");
        let rs = payload["resourceSpans"].as_array().unwrap();
        assert_eq!(rs.len(), 1);
        let res_attrs: HashMap<String, String> = rs[0]["resource"]["attributes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|kv| {
                (
                    kv["key"].as_str().unwrap().to_string(),
                    kv["value"]["stringValue"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(res_attrs["service.name"], "ka-test");
        assert_eq!(res_attrs["service.version"], KA_VERSION);

        let scope = &rs[0]["scopeSpans"][0]["scope"];
        assert_eq!(scope["name"], "ka.otel");
        assert_eq!(scope["version"], KA_VERSION);

        let spans = rs[0]["scopeSpans"][0]["spans"].as_array().unwrap();
        assert_eq!(spans.len(), 3, "tool + turn + session spans");

        let tool_span = &spans[0];
        let turn_span = &spans[1];
        let sess_span = &spans[2];

        // Trace IDs match across all three spans and are deterministic 32-hex
        let trace_id = sess_span["traceId"].as_str().unwrap();
        assert!(is_lower_hex(trace_id, 32), "bad traceId: {trace_id}");
        assert_eq!(turn_span["traceId"].as_str().unwrap(), trace_id);
        assert_eq!(tool_span["traceId"].as_str().unwrap(), trace_id);

        // Span IDs are valid 16-hex and link tool -> turn -> session
        let sess_id = sess_span["spanId"].as_str().unwrap();
        let turn_id = turn_span["spanId"].as_str().unwrap();
        let tool_id = tool_span["spanId"].as_str().unwrap();
        assert!(is_lower_hex(sess_id, 16));
        assert!(is_lower_hex(turn_id, 16));
        assert!(is_lower_hex(tool_id, 16));
        assert!(sess_span.get("parentSpanId").is_none());
        assert_eq!(turn_span["parentSpanId"].as_str().unwrap(), sess_id);
        assert_eq!(tool_span["parentSpanId"].as_str().unwrap(), turn_id);

        // Turn gen_ai attributes
        let turn_attrs = attr_map(turn_span);
        assert_eq!(turn_attrs["gen_ai.operation.name"]["stringValue"], "chat");
        assert_eq!(turn_attrs["gen_ai.system"]["stringValue"], "anthropic");
        assert_eq!(
            turn_attrs["gen_ai.provider.name"]["stringValue"],
            "anthropic"
        );
        assert_eq!(
            turn_attrs["gen_ai.request.model"]["stringValue"],
            "claude-sonnet-5"
        );
        assert_eq!(turn_attrs["gen_ai.usage.input_tokens"]["intValue"], "1500");
        assert_eq!(turn_attrs["gen_ai.usage.output_tokens"]["intValue"], "320");
        assert_eq!(
            turn_attrs["gen_ai.usage.cache_read.input_tokens"]["intValue"],
            "900"
        );
        assert_eq!(
            turn_attrs["gen_ai.usage.cache_creation.input_tokens"]["intValue"],
            "100"
        );
        assert_eq!(turn_attrs["ka.cost.usd"]["doubleValue"], 0.0125);
        assert_eq!(turn_attrs["ka.strand.id"]["stringValue"], "strand-42");
        assert_eq!(turn_span["kind"], SPAN_KIND_CLIENT);
        assert_eq!(turn_span["status"]["code"], STATUS_OK);

        // Tool gen_ai + ka attributes
        let tool_attrs = attr_map(tool_span);
        assert_eq!(
            tool_attrs["gen_ai.operation.name"]["stringValue"],
            "execute_tool"
        );
        assert_eq!(tool_attrs["ka.tool.name"]["stringValue"], "read");
        assert_eq!(tool_attrs["ka.tool.ok"]["boolValue"], true);
        assert_eq!(tool_attrs["ka.strand.id"]["stringValue"], "strand-42");
        assert_eq!(tool_span["kind"], SPAN_KIND_INTERNAL);
        assert_eq!(tool_span["status"]["code"], STATUS_OK);
    }

    #[test]
    fn privacy_default_strips_all_prompt_reply_and_tool_content() {
        let prompt_secret = "SUPER_SECRET_USER_PROMPT_9911";
        let reply_secret = "SUPER_SECRET_ASSISTANT_REPLY_8822";
        let arg_secret = "SUPER_SECRET_TOOL_ARG_7733";
        let out_secret = "SUPER_SECRET_TOOL_OUTPUT_6644";
        let err_secret = "SUPER_SECRET_ERROR_BODY_5555";

        let run_case = |include_content: bool| -> String {
            let mut exp = in_memory_exporter("ka-privacy", include_content, Some("openai/gpt-5.2"));
            exp.record_prompt(prompt_secret);
            exp.on_event(&Event::TurnStarted {
                context: ContextMeter::default(),
            });
            exp.on_event(&Event::CallStarted {
                tool: "bash".into(),
                id: "c1".into(),
                detail: arg_secret.into(),
            });
            exp.on_event(&Event::CallOutput {
                tool: "bash".into(),
                id: "c1".into(),
                excerpt: out_secret.into(),
                is_error: false,
                spill: None,
            });
            exp.on_event(&Event::CallFinished {
                tool: "bash".into(),
                id: "c1".into(),
                ok: true,
            });
            exp.on_event(&Event::Delta {
                kind: DeltaKind::Text(reply_secret.into()),
            });
            exp.on_event(&Event::Error {
                class: ErrorClass::RateLimit,
                retryable: true,
                message: err_secret.into(),
            });
            exp.on_event(&Event::TurnFinished {
                stop: Stop::Error,
                usage: Usage::default(),
            });
            exp.close_dangling_and_session();
            serde_json::to_string(&exp.take_payload().unwrap()).unwrap()
        };

        let private_json = run_case(false);
        assert!(!private_json.contains(prompt_secret), "{private_json}");
        assert!(!private_json.contains(reply_secret), "{private_json}");
        assert!(!private_json.contains(arg_secret), "{private_json}");
        assert!(!private_json.contains(out_secret), "{private_json}");
        assert!(!private_json.contains(err_secret), "{private_json}");
        // Non-sensitive metadata still emitted
        assert!(private_json.contains("\"rate_limit\""), "{private_json}");
        assert!(private_json.contains("\"bash\""), "{private_json}");

        let opted_in_json = run_case(true);
        assert!(opted_in_json.contains(prompt_secret), "{opted_in_json}");
        assert!(opted_in_json.contains(reply_secret), "{opted_in_json}");
        assert!(opted_in_json.contains(arg_secret), "{opted_in_json}");
        assert!(opted_in_json.contains(out_secret), "{opted_in_json}");
        assert!(opted_in_json.contains(err_secret), "{opted_in_json}");
    }

    /// With `include_content = true`, secret-shaped content stored into
    /// `gen_ai.*` attributes (prompt, reply deltas, tool arguments, error
    /// messages) must pass through `secrets::redact` first.
    #[test]
    fn include_content_redacts_secret_shaped_content() {
        let aws_key = "AKIAIOSFODNN7EXAMPLE";
        let ant_key = "sk-ant-api03-FAKE0000000000000000";

        let mut exp = in_memory_exporter("ka-redact", true, Some("anthropic/claude-sonnet-5"));
        exp.record_prompt(&format!("deploy using key {aws_key}"));
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter::default(),
        });
        exp.on_event(&Event::CallStarted {
            tool: "bash".into(),
            id: "c1".into(),
            detail: format!("export ANTHROPIC_API_KEY={ant_key}"),
        });
        exp.on_event(&Event::Delta {
            kind: DeltaKind::Text(format!("running with {aws_key}")),
        });
        exp.on_event(&Event::Error {
            class: ErrorClass::Auth,
            retryable: false,
            message: format!("auth rejected for {ant_key}"),
        });
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Error,
            usage: Usage::default(),
        });
        exp.close_dangling_and_session();

        let json = serde_json::to_string(&exp.take_payload().unwrap()).unwrap();
        assert!(!json.contains(aws_key), "raw secret leaked: {json}");
        assert!(!json.contains(ant_key), "raw secret leaked: {json}");
        assert!(json.contains("[redacted:aws-key]"), "{json}");
        assert!(json.contains("[redacted:anthropic-key]"), "{json}");
    }

    /// A secret split across multiple Delta chunks is invisible to
    /// per-chunk redaction; the assembled `gen_ai.output.messages` must
    /// still be redacted, and so must the CallOutput excerpt.
    #[test]
    fn include_content_redacts_secret_split_across_delta_chunks_and_call_output() {
        let aws_key = "AKIAIOSFODNN7EXAMPLE";
        let (head, rest) = aws_key.split_at(8);
        let (mid, tail) = rest.split_at(6);

        let mut exp =
            in_memory_exporter("ka-redact-split", true, Some("anthropic/claude-sonnet-5"));
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter::default(),
        });
        exp.on_event(&Event::CallStarted {
            tool: "bash".into(),
            id: "c1".into(),
            detail: "cat credentials".into(),
        });
        exp.on_event(&Event::CallOutput {
            tool: "bash".into(),
            id: "c1".into(),
            excerpt: format!("key {aws_key}"),
            is_error: false,
            spill: None,
        });
        exp.on_event(&Event::CallFinished {
            tool: "bash".into(),
            id: "c1".into(),
            ok: true,
        });
        for chunk in [head, mid, tail] {
            exp.on_event(&Event::Delta {
                kind: DeltaKind::Text(chunk.into()),
            });
        }
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage::default(),
        });
        exp.close_dangling_and_session();

        let json = serde_json::to_string(&exp.take_payload().unwrap()).unwrap();
        assert!(!json.contains(aws_key), "split secret leaked: {json}");
        assert_eq!(
            json.matches("[redacted:aws-key]").count(),
            2,
            "expected redacted marker in tool result and output messages: {json}"
        );
    }

    /// The local telemetry sink may hold redacted-but-sensitive content; it
    /// must be created owner-only (0600) regardless of umask defaults.
    #[cfg(unix)]
    #[tokio::test]
    async fn telemetry_file_sink_is_owner_only_0600() {
        use std::os::unix::fs::PermissionsExt;

        let path = temp_path("mode-0600");
        let _ = std::fs::remove_file(&path);
        let cfg = TelemetryConfig {
            file: Some(path.clone()),
            ..TelemetryConfig::default()
        };
        let resolved = resolve_config(&cfg, true, |_| None).unwrap();
        let mut exp = OtelExporter::from_resolved(resolved, None);
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter::default(),
        });
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage::default(),
        });
        exp.finish().await;

        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "telemetry file must be owner-only (0600)");
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn local_file_jsonl_sink_writes_valid_otlp_lines_without_network() {
        let path = temp_path("file-sink");
        let _ = std::fs::remove_file(&path);
        let cfg = TelemetryConfig {
            file: Some(path.clone()),
            service_name: Some("ka-offline".into()),
            ..TelemetryConfig::default()
        };
        let resolved = resolve_config(&cfg, true, |_| None).unwrap();
        assert_eq!(resolved.otlp_endpoint, None);
        let mut exp = OtelExporter::from_resolved(resolved, Some("anthropic/claude-sonnet-5"));
        exp.on_event(&Event::SessionInfo {
            id: "strand-local".into(),
        });
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter::default(),
        });
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage {
                input: 42,
                output: 17,
                ..Usage::default()
            },
        });
        exp.finish().await;

        let content = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2, "turn flush + session flush: {content}");
        let mut total_spans = 0usize;
        for line in lines {
            let v: Value = serde_json::from_str(line).unwrap();
            let spans = v["resourceSpans"][0]["scopeSpans"][0]["spans"]
                .as_array()
                .unwrap();
            total_spans += spans.len();
        }
        assert_eq!(total_spans, 2, "1 turn span + 1 session span");
    }

    #[tokio::test]
    async fn loopback_http_server_receives_otlp_post_with_json_and_resolved_headers() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let received = Arc::new(tokio::sync::Mutex::new(
            Vec::<(String, String, Value)>::new(),
        ));
        let received_srv = Arc::clone(&received);
        let server = tokio::spawn(async move {
            // Accept up to 2 requests (TurnFinished flush + finish session flush)
            for _ in 0..2 {
                let Ok(accepted) =
                    tokio::time::timeout(Duration::from_secs(3), listener.accept()).await
                else {
                    break;
                };
                let (mut stream, _) = accepted.unwrap();
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let head = String::from_utf8_lossy(&raw[..pos]);
                            for line in head.lines() {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.eq_ignore_ascii_case("content-length") {
                                        content_len = v.trim().parse().unwrap_or(0);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(start) = header_end {
                        if raw.len() >= start + content_len {
                            break;
                        }
                    }
                }
                let start = header_end.unwrap();
                let head = String::from_utf8_lossy(&raw[..start - 4]).to_string();
                let req_line = head.lines().next().unwrap().to_string();
                let body: Value = serde_json::from_slice(&raw[start..start + content_len]).unwrap();
                received_srv.lock().await.push((req_line, head, body));
                let _ = stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    )
                    .await;
                let _ = stream.shutdown().await;
            }
        });

        let cfg = TelemetryConfig {
            otlp_endpoint: Some(format!("http://{addr}/v1/traces")),
            otlp_headers: vec![
                ("Authorization".into(), "Bearer !env:MOCK_OTEL_TOKEN".into()),
                ("X-Custom".into(), "ka-literal".into()),
            ],
            service_name: Some("ka-loopback".into()),
            ..TelemetryConfig::default()
        };
        let resolved = resolve_config(&cfg, false, |k| match k {
            "MOCK_OTEL_TOKEN" => Some("secret-tok-123".into()),
            _ => None,
        })
        .unwrap();
        let mut exp = OtelExporter::from_resolved(resolved, Some("openai/gpt-5.2"));
        exp.on_event(&Event::SessionInfo {
            id: "strand-http".into(),
        });
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter::default(),
        });
        exp.on_event(&Event::CallStarted {
            tool: "grep".into(),
            id: "c9".into(),
            detail: "pattern".into(),
        });
        exp.on_event(&Event::CallFinished {
            tool: "grep".into(),
            id: "c9".into(),
            ok: true,
        });
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage {
                input: 100,
                output: 50,
                cost: 0.002,
                ..Usage::default()
            },
        });
        exp.finish().await;
        let _ = server.await;

        let reqs = received.lock().await;
        assert_eq!(reqs.len(), 2, "TurnFinished flush + finish session flush");
        let mut span_names = Vec::new();
        for (req_line, headers, body) in reqs.iter() {
            assert!(
                req_line.starts_with("POST /v1/traces HTTP/1."),
                "bad request line: {req_line}"
            );
            let lower = headers.to_ascii_lowercase();
            assert!(
                lower.contains("content-type: application/json"),
                "missing Content-Type: {headers}"
            );
            assert!(
                headers.contains("Bearer secret-tok-123"),
                "missing resolved auth header: {headers}"
            );
            assert!(
                headers.contains("ka-literal"),
                "missing literal header: {headers}"
            );
            let spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
                .as_array()
                .unwrap();
            for s in spans {
                span_names.push(s["name"].as_str().unwrap().to_string());
            }
        }
        assert!(span_names.contains(&"execute_tool grep".to_string()));
        assert!(span_names.contains(&"chat gpt-5.2".to_string()));
        assert!(span_names.contains(&"ka.session".to_string()));
    }

    #[tokio::test]
    async fn unreachable_endpoint_fails_best_effort_without_blocking_or_panicking() {
        // Bind and immediately drop a loopback listener so the port refuses connections fast.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);

        let cfg = TelemetryConfig {
            otlp_endpoint: Some(format!("http://{addr}/v1/traces")),
            ..TelemetryConfig::default()
        };
        let resolved = resolve_config(&cfg, false, |_| None).unwrap();
        let mut exp = OtelExporter::from_resolved(resolved, None);
        exp.on_event(&Event::TurnStarted {
            context: ContextMeter::default(),
        });
        exp.on_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: Usage::default(),
        });
        exp.finish().await;
        assert!(
            exp.http.as_ref().unwrap().warned.load(Ordering::Relaxed),
            "expected a single warning flag on export failure"
        );
    }

    #[test]
    fn resolve_config_is_inert_by_default_and_honors_env_and_offline() {
        let empty = TelemetryConfig::default();
        assert!(resolve_config(&empty, false, |_| None).is_none());

        // Standard OTEL_EXPORTER_OTLP_ENDPOINT appends /v1/traces
        let from_env = resolve_config(&empty, false, |k| match k {
            "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://127.0.0.1:4318".into()),
            "OTEL_SERVICE_NAME" => Some("env-svc".into()),
            "OTEL_EXPORTER_OTLP_HEADERS" => Some("X-Env=1, X-Auth=abc".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            from_env.otlp_endpoint.as_deref(),
            Some("http://127.0.0.1:4318/v1/traces")
        );
        assert_eq!(from_env.service_name, "env-svc");
        assert_eq!(from_env.otlp_headers.len(), 2);

        // Existing /v1/traces is not duplicated
        let already = resolve_config(&empty, false, |k| match k {
            "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://127.0.0.1:4318/v1/traces/".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            already.otlp_endpoint.as_deref(),
            Some("http://127.0.0.1:4318/v1/traces")
        );

        // OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is used verbatim
        let traces_ep = resolve_config(&empty, false, |k| match k {
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" => Some("http://127.0.0.1:4318/custom".into()),
            "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://127.0.0.1:4318".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            traces_ep.otlp_endpoint.as_deref(),
            Some("http://127.0.0.1:4318/custom")
        );

        // --offline disables HTTP OTLP export completely (inert without file sink)
        assert!(
            resolve_config(&empty, true, |k| match k {
                "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://127.0.0.1:4318".into()),
                _ => None,
            })
            .is_none()
        );

        // Missing !env:VAR skips header instead of sending literal placeholder
        let missing_env = TelemetryConfig {
            otlp_endpoint: Some("http://127.0.0.1:4318/v1/traces".into()),
            otlp_headers: vec![
                ("Authorization".into(), "!env:UNSET_VAR".into()),
                ("X-Keep".into(), "ok".into()),
            ],
            ..TelemetryConfig::default()
        };
        let resolved = resolve_config(&missing_env, false, |_| None).unwrap();
        assert_eq!(
            resolved.otlp_headers,
            vec![("X-Keep".to_string(), "ok".to_string())]
        );
    }
}
