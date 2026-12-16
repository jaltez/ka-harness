//! The openai-responses wire: `/responses` with typed SSE events — the
//! native API for reasoning models (o-series). Item-based history
//! (`function_call` / `function_call_output` instead of role tuples),
//! flat tool definitions, `reasoning.effort`, and per-event stream
//! frames instead of chat chunks.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use ka_protocol::Stop;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::client::{KeyRotation, WireError, next_chunk, post_sse_with_keys};
use crate::dialects::{Cache, Transport};
use crate::json_repair::repair_json;
use crate::speaker::{SpeakRequest, Speaker, StreamEvent, ToolCall, speak_failed};
use crate::sse::{SseEvent, SseParser};
use crate::ws::WsConn;

/// Speaker for `wire = "openai_responses"` dialects.
#[derive(Debug, Clone)]
pub struct OpenaiResponses {
    client: reqwest::Client,
    /// One warm WebSocket connection reused across consecutive turns.
    ws: Arc<tokio::sync::Mutex<Option<WsConn>>>,
}

impl OpenaiResponses {
    /// New speaker with a shared HTTP client (rustls, 10s connect).
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .user_agent(concat!("ka/", env!("CARGO_PKG_VERSION")))
            .build()
            .unwrap_or_default();
        Self {
            client,
            ws: Arc::new(tokio::sync::Mutex::new(None)),
        }
    }
}

impl Default for OpenaiResponses {
    fn default() -> Self {
        Self::new()
    }
}

impl Speaker for OpenaiResponses {
    fn speak<'a>(
        &'a self,
        req: SpeakRequest,
        out: mpsc::Sender<StreamEvent>,
    ) -> crate::speaker::SpeakFuture<'a> {
        Box::pin(async move {
            if let Err(e) = speak_responses(&self.client, &self.ws, &req, &out).await {
                let _ = out.send(speak_failed(e)).await;
            }
        })
    }
}

async fn speak_responses(
    client: &reqwest::Client,
    ws_slot: &tokio::sync::Mutex<Option<WsConn>>,
    req: &SpeakRequest,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<(), WireError> {
    let dialect = &req.dialect;
    let Some(base) = dialect.base_url.clone() else {
        return Err(WireError {
            class: ka_protocol::ErrorClass::Protocol,
            retryable: false,
            message: format!("dialect {} has no base_url", req.model_id),
        });
    };
    let vendor = req.model_id.split('/').next().unwrap_or_default();
    let url = crate::providers::with_api_version(
        format!("{}/responses", base.trim_end_matches('/')),
        dialect,
    );

    let mut headers: Vec<(String, String)> =
        vec![("content-type".into(), "application/json".into())];
    let has_token = req.token.is_some();
    let (auth_header, auth_prefix) = crate::providers::auth_header_for(
        "authorization",
        dialect,
        &base,
        vendor,
        req.token.as_deref().unwrap_or(""),
    );
    if let Some(token) = req.token.clone() {
        let value = if auth_prefix.is_empty() {
            token
        } else {
            format!("{auth_prefix}{token}")
        };
        headers.push((auth_header.to_string(), value));
    }
    // a comma-separated key ring fails over on 401/429
    let keys = KeyRotation {
        header: auth_header,
        prefix: auth_prefix,
        alternates: if has_token {
            req.alt_tokens.clone()
        } else {
            Vec::new()
        },
    };
    // OpenRouter ranks apps by these headers (every openrouter.ai endpoint
    // and every `openrouter/` selector)
    headers.extend(crate::providers::attribution_headers(
        dialect.base_url.as_deref().unwrap_or_default(),
        vendor,
    ));
    // OpenAI-Organization / OpenAI-Project when the environment sets them
    headers.extend(crate::providers::resolved_env_headers(vendor));

    let wire_model = dialect.wire_model.clone().unwrap_or_else(|| {
        req.model_id
            .split_once('/')
            .map(|(_, m)| m.to_string())
            .unwrap_or(req.model_id.clone())
    });

    // vision gate: images on the wire require an image-input dialect
    let has_images = req
        .messages
        .iter()
        .any(|m| !m.images.is_empty() || m.results.iter().any(|r| !r.images.is_empty()));
    if has_images && !dialect.input.contains(&crate::dialects::Modality::Image) {
        return Err(WireError {
            class: ka_protocol::ErrorClass::Unsupported,
            retryable: false,
            message: format!("model {} has no vision", req.model_id),
        });
    }
    let image_parts = |images: &[crate::ImagePart]| -> Vec<Value> {
        images
            .iter()
            .map(|img| {
                json!({
                    "type": "input_image",
                    "image_url": format!("data:{};base64,{}", img.media_type, img.data),
                })
            })
            .collect()
    };
    // history → input items
    let mut input: Vec<Value> = Vec::new();
    for m in &req.messages {
        match m.role {
            crate::speaker::TurnRole::User if !m.images.is_empty() => {
                let mut parts = vec![json!({"type": "input_text", "text": m.content})];
                parts.extend(image_parts(&m.images));
                input.push(json!({"type": "message", "role": "user", "content": parts}));
            }
            crate::speaker::TurnRole::User => {
                input.push(json!({"type": "message", "role": "user", "content": m.content}));
            }
            crate::speaker::TurnRole::Assistant => {
                // encrypted reasoning items replay FIRST, exactly as the
                // model produced them: with `store: false` the API only
                // keeps a reasoning model's chain of thought across
                // tool calls when the client sends it back
                if dialect.flags.replay_reasoning {
                    input.extend(
                        m.reasoning_blocks
                            .iter()
                            .filter(|b| {
                                b.get("type").and_then(Value::as_str) == Some("reasoning")
                                    && b.get("encrypted_content")
                                        .and_then(Value::as_str)
                                        .is_some_and(|e| !e.is_empty())
                            })
                            .cloned(),
                    );
                }
                if !m.content.trim().is_empty() {
                    input.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": m.content,
                    }));
                }
                for c in &m.calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": c.id,
                        "name": c.tool,
                        "arguments": serde_json::to_string(&c.arguments).unwrap_or_default(),
                    }));
                }
            }
            crate::speaker::TurnRole::Tool => {
                for r in &m.results {
                    input.push(json!({
                        "type": "function_call_output",
                        "call_id": r.call_id,
                        "output": r.content,
                    }));
                    // function outputs are text-only here: the images ride
                    // a user message right after their result
                    if !r.images.is_empty() {
                        input.push(
                            json!({"type": "message", "role": "user", "content": image_parts(&r.images)}),
                        );
                    }
                }
            }
        }
    }

    let mut body = json!({
        "model": wire_model,
        "input": input,
        "stream": true,
        "store": false,
    });
    // MODEL-03: pass-through `service_tier` hint, only when configured
    if let Some(tier) = req.service_tier.as_deref().filter(|t| !t.is_empty()) {
        body["service_tier"] = json!(tier);
    }
    if !req.system.is_empty() {
        body["instructions"] = json!(req.system);
    }
    {
        let native_search = req.native_search && dialect.flags.server_search;
        let mut tools: Vec<Value> = req
            .tools
            .iter()
            // native search replaces the client-side hand — same name,
            // provider executes it server-side
            .filter(|t| !(native_search && t.name == "web_search"))
            .map(|t| {
                let mut tool = json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                });
                if dialect.flags.strict_tools {
                    // Strict mode rejects plain JSON Schema (missing
                    // additionalProperties:false, optional properties not
                    // nullable) with a 400: normalize first, and skip
                    // "strict" entirely when a schema cannot be normalized.
                    if let Some(parameters) = crate::strict::strict_schema(&t.parameters) {
                        tool["parameters"] = parameters;
                        tool["strict"] = json!(true);
                    }
                }
                tool
            })
            .collect();
        if native_search {
            tools.push(json!({"type": "web_search"}));
        }
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools);
        }
    }
    if dialect.max_output > 0 {
        body["max_output_tokens"] = json!(dialect.max_output);
    }
    if let Some(schema) = &req.schema {
        // Strict json_schema output enforces the same schema rules as
        // strict tools (additionalProperties:false, all-required +
        // nullable): normalize; ship the ORIGINAL schema with
        // strict = false when normalization cannot produce a valid one.
        let normalized = crate::strict::strict_schema(schema);
        body["text"] = json!({
            "format": {
                "type": "json_schema",
                "name": "output",
                "strict": normalized.is_some(),
                "schema": normalized.unwrap_or_else(|| schema.clone()),
            }
        });
    }
    // same policy as the chat wire: only published levels, "off" keeps
    // the endpoint default, unlisted levels downgrade to the highest
    if let Some(effort) = req.effort.as_deref()
        && let Some(name) =
            crate::wire_openai::resolved_effort(dialect, effort, !dialect.efforts.is_empty())
    {
        body["reasoning"] = json!({"effort": name});
        // stateless (`store: false`) reasoning: ask for the encrypted chain
        // of thought so the next request can send it back
        body["include"] = json!(["reasoning.encrypted_content"]);
    }
    // implicit prompt caching: a stable per-conversation key routes a
    // strand's requests to one cache (and one cache accounting), and the
    // optional retention hint keeps entries past the default lifetime
    if dialect.cache == Cache::Key {
        if let Some(key) = req.cache_key.as_deref().filter(|k| !k.is_empty()) {
            body["prompt_cache_key"] = json!(key);
        }
        if let Some(retention) = dialect.cache_ttl.as_deref().filter(|t| !t.is_empty()) {
            body["prompt_cache_retention"] = json!(retention);
        }
    }

    if dialect.flags.transport != Transport::Sse
        && let Some(ws_url) = websocket_url(&url)
    {
        let ws_headers: Vec<(String, String)> = headers
            .iter()
            .filter(|(name, _)| !name.eq_ignore_ascii_case("content-type"))
            .cloned()
            .collect();
        if matches!(
            speak_websocket(ws_slot, &ws_url, &ws_headers, &body, dialect, out).await?,
            WsAttempt::Completed
        ) {
            return Ok(());
        }
        // WebSocket upgrade/stream failed before any output reached the
        // consumer: drop through to the standard HTTP SSE path below.
    }

    let resp = post_sse_with_keys(
        client,
        &url,
        &headers,
        serde_json::to_string(&body).unwrap_or_else(|_| "{}".into()),
        dialect.first_byte_timeout_ms,
        3,
        keys,
    )
    .await?;

    let mut parser = SseParser::new();
    let mut stream = resp.bytes_stream();
    let mut state = ResponsesState::new(dialect);

    let mut first_chunk = true;
    while let Some(chunk) = next_chunk(&mut stream, first_chunk, dialect).await? {
        first_chunk = false;
        for evt in parser.feed(&chunk) {
            state.handle(&evt, out).await?;
        }
    }
    for evt in parser.finish() {
        // trailing frame without a final blank line: drain through the same
        // handler so Stop::Length, usage, output_item.done, and failed/error
        // events are never dropped
        state.handle(&evt, out).await?;
    }
    state.finish(out).await
}

enum WsAttempt {
    Completed,
    Fallback,
}

/// Shared event accumulator feeding both transport paths through the same
/// `handle_responses_event` parser.
struct ResponsesState {
    usage: ka_protocol::Usage,
    stop: Stop,
    calls: Vec<PendingItem>,
    saw_any_event: bool,
    saw_terminal: bool,
    replay: bool,
    /// True once a consumer-visible delta/reasoning item was emitted (a
    /// later transport failure must not replay the request and duplicate it).
    emitted: bool,
}

impl ResponsesState {
    fn new(dialect: &crate::Dialect) -> Self {
        Self {
            usage: ka_protocol::Usage::default(),
            stop: Stop::Done,
            calls: Vec::new(),
            saw_any_event: false,
            saw_terminal: false,
            replay: dialect.flags.replay_reasoning,
            emitted: false,
        }
    }

    async fn handle(
        &mut self,
        evt: &SseEvent,
        out: &mpsc::Sender<StreamEvent>,
    ) -> Result<(), WireError> {
        handle_responses_event(
            evt,
            &mut self.calls,
            &mut self.usage,
            &mut self.stop,
            &mut self.saw_any_event,
            &mut self.saw_terminal,
            self.replay,
            &mut self.emitted,
            out,
        )
        .await
    }

    async fn finish(self, out: &mpsc::Sender<StreamEvent>) -> Result<(), WireError> {
        if !self.saw_any_event {
            return Err(WireError {
                class: ka_protocol::ErrorClass::Protocol,
                retryable: false,
                message: "empty stream".to_string(),
            });
        }
        // A clean EOF is not a completed turn: without response.completed,
        // response.incomplete, or [DONE], the provider may have cut the
        // stream mid-answer.
        if !self.saw_terminal {
            return Err(WireError::network(
                "stream ended without response.completed/incomplete or [DONE]",
            ));
        }

        // Emit complete calls (deduped by call_id, falling back to item_id
        // when parallel calls ship without one, arguments repaired).
        let mut seen: HashSet<String> = HashSet::new();
        for pending in self.calls {
            let key = dedup_key(&pending.call_id, &pending.item_id);
            if pending.tool.is_empty() || !seen.insert(key) {
                continue;
            }
            let id = if pending.call_id.is_empty() {
                pending.item_id
            } else {
                pending.call_id
            };
            out.send(StreamEvent::Call(ToolCall {
                id,
                tool: pending.tool,
                arguments: repair_json(&pending.args),
            }))
            .await
            .ok();
        }
        out.send(StreamEvent::Finished {
            stop: self.stop,
            usage: self.usage,
        })
        .await
        .ok();
        Ok(())
    }
}

/// Send one `response.create` over a persistent WebSocket and feed the
/// resulting JSON events through the shared Responses parser. Returns
/// `Fallback` only when the transport failed before any visible output.
async fn speak_websocket(
    ws_slot: &tokio::sync::Mutex<Option<WsConn>>,
    url: &str,
    headers: &[(String, String)],
    body: &Value,
    dialect: &crate::Dialect,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<WsAttempt, WireError> {
    let mut guard = ws_slot.lock().await;
    if guard
        .as_ref()
        .is_some_and(|conn| !conn.matches(url, headers))
        && let Some(mut stale) = guard.take()
    {
        stale.close().await;
    }
    if guard.is_none() {
        let connect_ms = if dialect.first_byte_timeout_ms > 0 {
            dialect.first_byte_timeout_ms
        } else {
            dialect.stream_idle_timeout_ms
        };
        let connected = if connect_ms == 0 {
            WsConn::connect(url, headers).await
        } else {
            match tokio::time::timeout(
                Duration::from_millis(connect_ms),
                WsConn::connect(url, headers),
            )
            .await
            {
                Ok(result) => result,
                Err(_) => return Ok(WsAttempt::Fallback),
            }
        };
        let Ok(conn) = connected else {
            return Ok(WsAttempt::Fallback);
        };
        *guard = Some(conn);
    }

    let mut message = body.clone();
    if let Some(obj) = message.as_object_mut() {
        obj.insert("type".to_string(), Value::String("response.create".into()));
    }
    let text = serde_json::to_string(&message).unwrap_or_else(|_| "{}".into());
    let send_ms = if dialect.stream_idle_timeout_ms > 0 {
        dialect.stream_idle_timeout_ms
    } else {
        dialect.first_byte_timeout_ms
    };
    let send_result = {
        let Some(conn) = guard.as_mut() else {
            return Ok(WsAttempt::Fallback);
        };
        if send_ms == 0 {
            conn.send_text(&text).await
        } else {
            match tokio::time::timeout(Duration::from_millis(send_ms), conn.send_text(&text)).await
            {
                Ok(result) => result,
                Err(_) => Err(crate::ws::WsError::timeout(
                    "websocket response.create send timed out",
                )),
            }
        }
    };
    if send_result.is_err() {
        *guard = None;
        return Ok(WsAttempt::Fallback);
    }

    let mut state = ResponsesState::new(dialect);
    loop {
        let (ms, label) = if !state.saw_any_event && dialect.first_byte_timeout_ms > 0 {
            (dialect.first_byte_timeout_ms, "no first websocket event")
        } else if dialect.stream_idle_timeout_ms > 0 {
            (dialect.stream_idle_timeout_ms, "websocket idle timeout")
        } else {
            (0, "")
        };
        let received = {
            let Some(conn) = guard.as_mut() else {
                return Ok(WsAttempt::Fallback);
            };
            if ms == 0 {
                conn.recv_text().await
            } else {
                match tokio::time::timeout(Duration::from_millis(ms), conn.recv_text()).await {
                    Ok(result) => result,
                    Err(_) => Err(crate::ws::WsError::timeout(format!(
                        "{label}: {ms}ms without a websocket event"
                    ))),
                }
            }
        };
        let text = match received {
            Ok(text) => text,
            Err(err) => {
                let emitted = state.emitted;
                *guard = None;
                if emitted {
                    return Err(WireError::network(format!(
                        "websocket stream failed: {err}"
                    )));
                }
                return Ok(WsAttempt::Fallback);
            }
        };
        if !state.emitted && is_unsupported_websocket_error(&text) {
            *guard = None;
            return Ok(WsAttempt::Fallback);
        }
        let evt = SseEvent { data: text };
        if let Err(err) = state.handle(&evt, out).await {
            if let Some(mut conn) = guard.take() {
                conn.close().await;
            }
            return Err(err);
        }
        if state.saw_terminal {
            break;
        }
    }
    if let Err(err) = state.finish(out).await {
        if let Some(mut conn) = guard.take() {
            conn.close().await;
        }
        return Err(err);
    }
    Ok(WsAttempt::Completed)
}

/// Derive the WebSocket endpoint from the HTTP Responses URL.
fn websocket_url(http_url: &str) -> Option<String> {
    let mut url = reqwest::Url::parse(http_url).ok()?;
    match url.scheme() {
        "ws" | "wss" => return Some(url.to_string()),
        "http" => url.set_scheme("ws").ok()?,
        "https" => url.set_scheme("wss").ok()?,
        _ => return None,
    }
    Some(url.to_string())
}

/// A server error event announcing that WebSocket transport is unsupported
/// (not a model/turn failure) is safe to retry over HTTP SSE when nothing
/// was emitted yet.
fn is_unsupported_websocket_error(text: &str) -> bool {
    let Ok(v) = serde_json::from_str::<Value>(text) else {
        return false;
    };
    if v.get("type").and_then(Value::as_str) != Some("error") {
        return false;
    }
    let code = v
        .pointer("/error/code")
        .and_then(Value::as_str)
        .or_else(|| v.get("code").and_then(Value::as_str))
        .unwrap_or("");
    let message = v
        .pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| v.get("message").and_then(Value::as_str))
        .unwrap_or("");
    let haystack = format!("{code} {message}").to_ascii_lowercase();
    haystack.contains("websocket") || haystack.contains("unsupported transport")
}

const MAX_TOOL_ARGS_BYTES: usize = 4 * 1024 * 1024;
const MAX_TOOL_CALLS: usize = 1024;

/// One stream event. `replay` keeps the encrypted `reasoning` items for
/// byte-exact replay on the next request.
#[allow(clippy::too_many_arguments)]
async fn handle_responses_event(
    evt: &SseEvent,
    calls: &mut Vec<PendingItem>,
    usage: &mut ka_protocol::Usage,
    stop: &mut Stop,
    saw_any_event: &mut bool,
    saw_terminal: &mut bool,
    replay: bool,
    emitted: &mut bool,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<(), WireError> {
    if evt.data.trim() == "[DONE]" {
        *saw_terminal = true;
        return Ok(());
    }
    let Ok(v) = serde_json::from_str::<Value>(&evt.data) else {
        return Ok(()); // malformed frame: drop, keep streaming
    };
    *saw_any_event = true;
    let evt_type = v.get("type").and_then(Value::as_str).unwrap_or("");
    match evt_type {
        "response.output_text.delta" => {
            if let Some(text) = v.get("delta").and_then(Value::as_str) {
                if !text.is_empty() {
                    *emitted = true;
                    out.send(StreamEvent::Text(text.to_string())).await.ok();
                }
            }
        }
        "response.reasoning_summary_text.delta" => {
            if let Some(thought) = v.get("delta").and_then(Value::as_str) {
                if !thought.is_empty() {
                    *emitted = true;
                    out.send(StreamEvent::Thought(thought.to_string()))
                        .await
                        .ok();
                }
            }
        }
        "response.output_item.added" => {
            let item = &v["item"];
            // provider-executed search: the harness never runs
            // it — surface the action the model took
            if item.get("type").and_then(Value::as_str) == Some("web_search_call") {
                if let Some(action) = item.get("action") {
                    let q = action
                        .pointer("/query/text")
                        .or_else(|| action.get("query"))
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if !q.is_empty() {
                        *emitted = true;
                        out.send(StreamEvent::Text(format!("\n[web_search: {q}]")))
                            .await
                            .ok();
                    }
                }
            }
            if item.get("type").and_then(Value::as_str) == Some("function_call")
                && calls.len() < MAX_TOOL_CALLS
            {
                calls.push(PendingItem {
                    item_id: item
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    call_id: item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    tool: item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    args: String::new(),
                });
            }
        }
        "response.function_call_arguments.delta" => {
            let item_id = v.get("item_id").and_then(Value::as_str).unwrap_or("");
            if let Some(pending) = calls.iter_mut().find(|c| c.item_id == item_id) {
                if let Some(chunk) = v.get("delta").and_then(Value::as_str) {
                    if pending.args.len().saturating_add(chunk.len()) > MAX_TOOL_ARGS_BYTES {
                        return Err(WireError {
                            class: ka_protocol::ErrorClass::Protocol,
                            retryable: false,
                            message: format!(
                                "tool call arguments exceeded {MAX_TOOL_ARGS_BYTES} byte limit"
                            ),
                        });
                    }
                    pending.args.push_str(chunk);
                }
            }
        }
        "response.output_item.done" => {
            let item = &v["item"];
            // a reasoning item closes complete: with `store: false` its
            // `encrypted_content` is the only form the next request can
            // send back, so keep the item (minus its per-stream `status`)
            if replay
                && item.get("type").and_then(Value::as_str) == Some("reasoning")
                && item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .is_some_and(|e| !e.is_empty())
                && let Some(replayable) = item.as_object()
            {
                *emitted = true;
                out.send(StreamEvent::ReasoningBlock(Value::Object(
                    replayable
                        .iter()
                        .filter(|(k, _)| k.as_str() != "status")
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect(),
                )))
                .await
                .ok();
            }
            if item.get("type").and_then(Value::as_str) == Some("function_call") {
                // authoritative full form: replace any accumulated state
                let call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let tool = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if args.len() > MAX_TOOL_ARGS_BYTES {
                    return Err(WireError {
                        class: ka_protocol::ErrorClass::Protocol,
                        retryable: false,
                        message: format!(
                            "tool call arguments exceeded {MAX_TOOL_ARGS_BYTES} byte limit"
                        ),
                    });
                }
                if !tool.is_empty() {
                    let incoming_id = item
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    calls.retain(|c| {
                        dedup_key(&c.call_id, &c.item_id) != dedup_key(&call_id, &incoming_id)
                    });
                    if calls.len() < MAX_TOOL_CALLS {
                        calls.push(PendingItem {
                            // a call_id-less proxy emits `id` on both
                            // added and done: keep it, or emission
                            // would send an empty call id the
                            // provider rejects; with call_id present
                            // the deltas match by call_id, so the
                            // item id stays blank as before
                            item_id: if call_id.is_empty() {
                                incoming_id
                            } else {
                                String::new()
                            },
                            call_id,
                            tool,
                            args,
                        });
                    }
                }
            }
        }
        "response.refusal.delta" | "response.refusal.done" => {
            return Err(WireError {
                class: ka_protocol::ErrorClass::Protocol,
                retryable: false,
                message: "safety classifier refused this turn (refusal)".to_string(),
            });
        }
        "response.completed" | "response.incomplete" => {
            *saw_terminal = true;
            let response = &v["response"];
            // a refusal the stream announced only inside the final
            // response object (no `response.refusal.*` event forwarded)
            let refusal_part = response
                .get("output")
                .and_then(Value::as_array)
                .is_some_and(|items| {
                    items.iter().any(|item| {
                        item.get("content")
                            .and_then(Value::as_array)
                            .is_some_and(|parts| {
                                parts.iter().any(|part| {
                                    part.get("type").and_then(Value::as_str) == Some("refusal")
                                })
                            })
                    })
                });
            if refusal_part {
                return Err(WireError {
                    class: ka_protocol::ErrorClass::Protocol,
                    retryable: false,
                    message: "safety classifier refused this turn (refusal)".to_string(),
                });
            }
            if response
                .pointer("/incomplete_details/reason")
                .and_then(Value::as_str)
                == Some("content_filter")
            {
                return Err(WireError {
                    class: ka_protocol::ErrorClass::Protocol,
                    retryable: false,
                    message: "safety classifier refused this turn (content_filter)".to_string(),
                });
            }
            if evt_type == "response.incomplete" {
                *stop = Stop::Length;
            }
            if let Some(status) = response.get("status").and_then(Value::as_str) {
                if status == "incomplete" {
                    *stop = Stop::Length;
                }
            }
            if let Some(u) = response.get("usage").filter(|u| u.is_object()) {
                let input_tokens = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                let cached = u
                    .get("input_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                usage.input = input_tokens.saturating_sub(cached);
                usage.cache_read = cached;
                usage.output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
            }
        }
        "response.failed" => {
            let message = v
                .pointer("/response/error/message")
                .and_then(Value::as_str)
                .unwrap_or("response failed");
            let code = v
                .pointer("/response/error/code")
                .and_then(Value::as_str)
                .unwrap_or("");
            return Err(failed_wire_error(code, message.to_string()));
        }
        "error" => {
            let message = v
                .pointer("/error/message")
                .and_then(Value::as_str)
                .unwrap_or("stream error event");
            let code = v
                .pointer("/error/code")
                .and_then(Value::as_str)
                .unwrap_or("");
            return Err(failed_wire_error(code, message.to_string()));
        }
        _ => {} // created/in_progress/other frames: ignored
    }
    Ok(())
}

#[derive(Debug, Default)]
struct PendingItem {
    item_id: String,
    call_id: String,
    tool: String,
    args: String,
}

/// Dedup key for a function call: call_id when present, else the item's
/// own id — two parallel calls without call_id must not collide on "".
fn dedup_key(call_id: &str, item_id: &str) -> String {
    if call_id.is_empty() {
        item_id.to_string()
    } else {
        call_id.to_string()
    }
}

/// A failed-response error: documented transient codes (server_error,
/// rate_limit_exceeded, timeout) stay retryable so the engine's backoff
/// re-drives; everything else is a protocol failure.
fn failed_wire_error(code: &str, message: String) -> WireError {
    match code {
        "server_error" | "rate_limit_exceeded" | "timeout" => WireError::network(message),
        _ => WireError {
            class: ka_protocol::ErrorClass::Protocol,
            retryable: false,
            message,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::SseEvent;

    #[test]
    fn websocket_url_maps_http_schemes_and_keeps_path_query() {
        assert_eq!(
            websocket_url("https://api.openai.com/v1/responses?api-version=2").as_deref(),
            Some("wss://api.openai.com/v1/responses?api-version=2")
        );
        assert_eq!(
            websocket_url("http://127.0.0.1:8080/v1/responses").as_deref(),
            Some("ws://127.0.0.1:8080/v1/responses")
        );
        assert_eq!(
            websocket_url("ws://127.0.0.1:9/r"),
            Some("ws://127.0.0.1:9/r".into())
        );
        assert_eq!(websocket_url("ftp://example.com/r"), None);
    }

    #[tokio::test]
    async fn responses_caps_pending_tool_calls_at_limit() {
        let (tx, _rx) = mpsc::channel(16);
        let mut calls = Vec::new();
        let mut usage = ka_protocol::Usage::default();
        let mut stop = Stop::Done;
        let mut saw_any = false;
        let mut saw_terminal = false;

        for i in 0..(MAX_TOOL_CALLS + 200) {
            let evt = SseEvent {
                data: json!({
                    "type": "response.output_item.added",
                    "item": {
                        "type": "function_call",
                        "id": format!("item_{i}"),
                        "call_id": format!("call_{i}"),
                        "name": "read",
                    }
                })
                .to_string(),
            };
            let res = handle_responses_event(
                &evt,
                &mut calls,
                &mut usage,
                &mut stop,
                &mut saw_any,
                &mut saw_terminal,
                false,
                &mut false,
                &tx,
            )
            .await;
            assert!(res.is_ok());
        }
        assert_eq!(calls.len(), MAX_TOOL_CALLS);
    }

    #[tokio::test]
    async fn responses_rejects_oversized_tool_arguments() {
        let (tx, _rx) = mpsc::channel(16);
        let mut calls = Vec::new();
        let mut usage = ka_protocol::Usage::default();
        let mut stop = Stop::Done;
        let mut saw_any = false;
        let mut saw_terminal = false;

        let big = "x".repeat(MAX_TOOL_ARGS_BYTES + 1);
        let evt = SseEvent {
            data: json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "item_1",
                    "call_id": "call_1",
                    "name": "write",
                    "arguments": big,
                }
            })
            .to_string(),
        };
        let res = handle_responses_event(
            &evt,
            &mut calls,
            &mut usage,
            &mut stop,
            &mut saw_any,
            &mut saw_terminal,
            false,
            &mut false,
            &tx,
        )
        .await;
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn responses_refusal_and_content_filter_fail_non_retryable() {
        let (tx, _rx) = mpsc::channel(8);
        let mut calls = Vec::new();
        let mut usage = ka_protocol::Usage::default();
        let mut stop = Stop::Done;
        let mut saw_any = false;
        let mut saw_terminal = false;

        let evt_refusal = SseEvent {
            data: json!({ "type": "response.refusal.done", "refusal": "declined" }).to_string(),
        };
        let Err(err) = handle_responses_event(
            &evt_refusal,
            &mut calls,
            &mut usage,
            &mut stop,
            &mut saw_any,
            &mut saw_terminal,
            false,
            &mut false,
            &tx,
        )
        .await
        else {
            panic!("refusal event must fail");
        };
        assert_eq!(err.class, ka_protocol::ErrorClass::Protocol);
        assert!(!err.retryable);

        let evt_filter = SseEvent {
            data: json!({
                "type": "response.incomplete",
                "response": { "status": "incomplete", "incomplete_details": { "reason": "content_filter" } }
            })
            .to_string(),
        };
        let Err(err2) = handle_responses_event(
            &evt_filter,
            &mut calls,
            &mut usage,
            &mut stop,
            &mut saw_any,
            &mut saw_terminal,
            false,
            &mut false,
            &tx,
        )
        .await
        else {
            panic!("content_filter incomplete must fail");
        };
        assert_eq!(err2.class, ka_protocol::ErrorClass::Protocol);
        assert!(!err2.retryable);
    }
}
