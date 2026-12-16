//! Native Google Gemini wire (`v1beta` `streamGenerateContent?alt=sse`).
//!
//! Maps ka's neutral history onto `contents` / `systemInstruction`, strips
//! JSON Schema keywords Gemini rejects, maps effort onto `thinkingConfig`,
//! and preserves every `thoughtSignature` verbatim so multi-step tool
//! calls on thinking models (Gemini 2.5/3/4) replay the exact signed parts.

use std::collections::HashMap;

use ka_protocol::{ErrorClass, Stop, Usage};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::client::{KeyRotation, WireError, next_chunk, post_sse_with_keys};
use crate::json_repair::repair_json;
use crate::speaker::{SpeakRequest, Speaker, StreamEvent, ToolCall, TurnRole, speak_failed};
use crate::sse::SseParser;

/// Speaker for `wire = "google_gemini"` dialects.
#[derive(Debug, Clone)]
pub struct GoogleGemini {
    client: reqwest::Client,
}

impl GoogleGemini {
    /// New speaker with a shared HTTP client (rustls, 10s connect).
    pub fn new() -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(10))
            .user_agent(concat!("ka/", env!("CARGO_PKG_VERSION")))
            .build()
            .unwrap_or_default();
        Self { client }
    }
}

impl Default for GoogleGemini {
    fn default() -> Self {
        Self::new()
    }
}

impl Speaker for GoogleGemini {
    fn speak<'a>(
        &'a self,
        req: SpeakRequest,
        out: mpsc::Sender<StreamEvent>,
    ) -> crate::speaker::SpeakFuture<'a> {
        Box::pin(async move {
            if let Err(e) = speak_gemini(&self.client, &req, &out).await {
                let _ = out.send(speak_failed(e)).await;
            }
        })
    }
}

/// Whether `base_url` targets Vertex AI (which authenticates with
/// `Authorization: Bearer` rather than `x-goog-api-key`).
pub fn is_vertex_base_url(base_url: &str) -> bool {
    let rest = base_url
        .strip_prefix("https://")
        .or_else(|| base_url.strip_prefix("http://"))
        .unwrap_or(base_url);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host = authority.rsplit('@').next().unwrap_or(authority);
    let host = host.split(':').next().unwrap_or("").to_ascii_lowercase();
    host == "aiplatform.googleapis.com"
        || host.ends_with("-aiplatform.googleapis.com")
        || host.ends_with(".aiplatform.googleapis.com")
}

/// Credential header + prefix for a Gemini endpoint: Vertex AI uses
/// `Authorization: Bearer`; the Gemini Developer API uses `x-goog-api-key`.
pub fn gemini_auth_scheme(base_url: &str) -> (&'static str, &'static str) {
    if is_vertex_base_url(base_url) {
        ("authorization", "Bearer ")
    } else {
        ("x-goog-api-key", "")
    }
}

/// Endpoint for one model: `{base}/v1beta/models/{model}:streamGenerateContent?alt=sse`.
pub fn gemini_endpoint(base_url: &str, model: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let model = crate::client::percent_encode_component(model);
    if base.ends_with("/v1beta") {
        format!("{base}/models/{model}:streamGenerateContent?alt=sse")
    } else {
        format!("{base}/v1beta/models/{model}:streamGenerateContent?alt=sse")
    }
}

/// Keep only the JSON Schema keywords Gemini accepts, dropping
/// `$schema` / `additionalProperties` / `$defs` and friends. Type arrays
/// containing `"null"` become `nullable: true` (Gemini's spelling).
pub fn sanitize_gemini_schema(schema: &Value) -> Value {
    fn clean(v: &Value) -> Value {
        match v {
            Value::Object(map) => {
                let mut out = Map::new();
                let mut nullable = false;
                if let Some(types) = map.get("type").and_then(Value::as_array) {
                    let non_null: Vec<Value> = types
                        .iter()
                        .filter(|t| t.as_str() != Some("null"))
                        .cloned()
                        .collect();
                    nullable = types.iter().any(|t| t.as_str() == Some("null"));
                    match non_null.len() {
                        0 => {}
                        1 => {
                            out.insert("type".into(), non_null[0].clone());
                        }
                        _ => {
                            out.insert(
                                "anyOf".into(),
                                Value::Array(
                                    non_null.iter().map(|t| json!({ "type": t })).collect(),
                                ),
                            );
                        }
                    }
                } else if let Some(t) = map.get("type") {
                    out.insert("type".into(), t.clone());
                }
                if let Some(props) = map.get("properties").and_then(Value::as_object) {
                    let cleaned: Map<String, Value> =
                        props.iter().map(|(k, v)| (k.clone(), clean(v))).collect();
                    out.insert("properties".into(), Value::Object(cleaned));
                }
                if let Some(items) = map.get("items") {
                    out.insert("items".into(), clean(items));
                }
                for key in ["anyOf", "oneOf"] {
                    if let Some(branches) = map.get(key).and_then(Value::as_array) {
                        let mut cleaned = Vec::new();
                        for branch in branches {
                            if branch.get("type").and_then(Value::as_str) == Some("null") {
                                nullable = true;
                            } else {
                                cleaned.push(clean(branch));
                            }
                        }
                        if !cleaned.is_empty() {
                            out.insert("anyOf".into(), Value::Array(cleaned));
                        }
                    }
                }
                if let Some(req) = map.get("required").and_then(Value::as_array) {
                    out.insert("required".into(), Value::Array(req.clone()));
                }
                if let Some(values) = map.get("enum").and_then(Value::as_array) {
                    out.insert("enum".into(), Value::Array(values.clone()));
                }
                for key in ["description", "format", "pattern", "propertyOrdering"] {
                    if let Some(v) = map.get(key) {
                        out.insert(key.into(), v.clone());
                    }
                }
                for key in [
                    "minimum",
                    "maximum",
                    "minLength",
                    "maxLength",
                    "minItems",
                    "maxItems",
                ] {
                    if let Some(v) = map.get(key).and_then(Value::as_f64) {
                        out.insert(key.into(), json!(v));
                    }
                }
                if nullable {
                    out.insert("nullable".into(), Value::Bool(true));
                }
                Value::Object(out)
            }
            other => other.clone(),
        }
    }
    clean(schema)
}

fn inline_data(image: &crate::ImagePart) -> Value {
    json!({
        "inlineData": {
            "mimeType": image.media_type,
            "data": image.data,
        }
    })
}

fn push_content(contents: &mut Vec<Value>, role: &str, parts: Vec<Value>) {
    if parts.is_empty() {
        return;
    }
    if let Some(last) = contents.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut)
    {
        existing.extend(parts);
        return;
    }
    contents.push(json!({ "role": role, "parts": parts }));
}

fn model_from_selector(req: &SpeakRequest) -> String {
    req.dialect.wire_model.clone().unwrap_or_else(|| {
        req.model_id
            .split_once('/')
            .map(|(_, m)| m.to_string())
            .unwrap_or(req.model_id.clone())
    })
}

fn build_gemini_body(req: &SpeakRequest, model: &str) -> Result<Value, WireError> {
    let dialect = &req.dialect;
    let has_images = req
        .messages
        .iter()
        .any(|m| !m.images.is_empty() || m.results.iter().any(|r| !r.images.is_empty()));
    if has_images && !dialect.input.contains(&crate::dialects::Modality::Image) {
        return Err(WireError {
            class: ErrorClass::Unsupported,
            retryable: false,
            message: format!("model {} has no vision", req.model_id),
        });
    }

    let mut body = json!({});
    if !req.system.is_empty() {
        body["systemInstruction"] = json!({
            "parts": [{ "text": req.system }],
        });
    }

    let mut contents: Vec<Value> = Vec::new();
    let mut call_names: HashMap<String, String> = HashMap::new();
    for m in &req.messages {
        match m.role {
            TurnRole::User => {
                let mut parts = Vec::new();
                if !m.content.is_empty() {
                    parts.push(json!({ "text": m.content }));
                }
                for image in &m.images {
                    parts.push(inline_data(image));
                }
                push_content(&mut contents, "user", parts);
            }
            TurnRole::Assistant => {
                let mut parts = Vec::new();
                let mut tool_sigs: Vec<(String, String, String)> = Vec::new();
                let mut text_sig: Option<String> = None;
                for block in &m.reasoning_blocks {
                    match block.get("type").and_then(Value::as_str) {
                        Some("gemini_thinking") => {
                            let mut part = json!({ "thought": true });
                            if let Some(text) = block
                                .get("text")
                                .and_then(Value::as_str)
                                .filter(|t| !t.is_empty())
                            {
                                part["text"] = json!(text);
                            }
                            if let Some(sig) = block
                                .get("thoughtSignature")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                part["thoughtSignature"] = json!(sig);
                            }
                            parts.push(part);
                        }
                        Some("gemini_tool_signature") => {
                            if let Some(sig) = block
                                .get("thoughtSignature")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                tool_sigs.push((
                                    block
                                        .get("call_id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string(),
                                    block
                                        .get("tool")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string(),
                                    sig.to_string(),
                                ));
                            }
                        }
                        Some("gemini_text_signature") => {
                            if let Some(sig) = block
                                .get("thoughtSignature")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                text_sig = Some(sig.to_string());
                            }
                        }
                        _ => {}
                    }
                }
                if !m.content.is_empty() {
                    let mut part = json!({ "text": m.content });
                    if let Some(sig) = text_sig {
                        part["thoughtSignature"] = json!(sig);
                    }
                    parts.push(part);
                }
                let mut used = vec![false; tool_sigs.len()];
                for call in &m.calls {
                    let mut part = json!({
                        "functionCall": {
                            "name": call.tool,
                            "args": call.arguments,
                        }
                    });
                    let matched = tool_sigs
                        .iter()
                        .enumerate()
                        .find(|(idx, (call_id, tool, _))| {
                            !used[*idx]
                                && ((!call_id.is_empty() && call_id == &call.id)
                                    || (!tool.is_empty() && tool == &call.tool))
                        })
                        .map(|(idx, _)| idx);
                    if let Some(idx) = matched {
                        used[idx] = true;
                        part["thoughtSignature"] = json!(tool_sigs[idx].2);
                    }
                    parts.push(part);
                }
                push_content(&mut contents, "model", parts);
                for call in &m.calls {
                    call_names.insert(call.id.clone(), call.tool.clone());
                }
            }
            TurnRole::Tool => {
                let mut parts = Vec::new();
                for r in &m.results {
                    let name = call_names
                        .get(&r.call_id)
                        .cloned()
                        .unwrap_or_else(|| r.call_id.clone());
                    let mut response = json!({
                        "name": name,
                        "content": r.content,
                    });
                    if r.is_error {
                        response["error"] = json!(true);
                    }
                    parts.push(json!({
                        "functionResponse": {
                            "name": name,
                            "response": response,
                        }
                    }));
                    for image in &r.images {
                        parts.push(inline_data(image));
                    }
                }
                push_content(&mut contents, "user", parts);
            }
        }
    }
    if !contents.is_empty() {
        body["contents"] = Value::Array(contents);
    }

    if !req.tools.is_empty() {
        let declarations: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": sanitize_gemini_schema(&t.parameters),
                })
            })
            .collect();
        body["tools"] = json!([{ "functionDeclarations": declarations }]);
    }

    let mut generation = Map::new();
    if dialect.max_output > 0 {
        generation.insert("maxOutputTokens".into(), json!(dialect.max_output));
    }
    if let Some(schema) = &req.schema {
        generation.insert("responseMimeType".into(), json!("application/json"));
        generation.insert("responseSchema".into(), sanitize_gemini_schema(schema));
    }
    if let Some(effort) = req
        .effort
        .as_deref()
        .map(str::trim)
        .filter(|e| !e.is_empty() && *e != "off")
    {
        let level =
            crate::wire_openai::resolved_effort(dialect, effort, !dialect.efforts.is_empty())
                .or_else(|| dialect.efforts.is_empty().then(|| effort.to_string()));
        if let Some(level) = level {
            let mut thinking = Map::new();
            thinking.insert("includeThoughts".into(), json!(true));
            if let Some(budget) = dialect
                .effort_budgets
                .get(&level)
                .or_else(|| dialect.effort_budgets.get(effort))
            {
                thinking.insert("thinkingBudget".into(), json!(budget));
            } else if dialect.flags.adaptive_thinking || model_is_gemini_3_plus(model) {
                thinking.insert("thinkingLevel".into(), json!(level));
            } else {
                let budget = match level.as_str() {
                    "low" | "minimal" => 1024,
                    "medium" => 8192,
                    "high" => 24_576,
                    "xhigh" | "max" => 32_768,
                    _ => 8192,
                };
                let cap = dialect.max_output.saturating_sub(1).max(1024);
                thinking.insert("thinkingBudget".into(), json!(budget.min(cap)));
            }
            generation.insert("thinkingConfig".into(), Value::Object(thinking));
        }
    }
    if !generation.is_empty() {
        body["generationConfig"] = Value::Object(generation);
    }
    Ok(body)
}

fn model_is_gemini_3_plus(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("gemini-3")
        || lower.contains("gemini-4")
        || lower.contains("gemini3")
        || lower.contains("gemini4")
}

#[derive(Debug, Default)]
struct PendingCall {
    id: String,
    tool: String,
    args: Value,
}

struct GeminiState {
    calls: Vec<PendingCall>,
    usage: Usage,
    stop: Stop,
    saw_terminal: bool,
    thought: String,
}

impl GeminiState {
    fn new() -> Self {
        Self {
            calls: Vec::new(),
            usage: Usage::default(),
            stop: Stop::Done,
            saw_terminal: false,
            thought: String::new(),
        }
    }
}

async fn speak_gemini(
    client: &reqwest::Client,
    req: &SpeakRequest,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<(), WireError> {
    let dialect = &req.dialect;
    let Some(base) = dialect.base_url.clone() else {
        return Err(WireError {
            class: ErrorClass::Protocol,
            retryable: false,
            message: format!("dialect {} has no base_url", req.model_id),
        });
    };
    let model = model_from_selector(req);
    let url = gemini_endpoint(&base, &model);

    let (header, prefix) = gemini_auth_scheme(&base);
    let mut headers: Vec<(String, String)> =
        vec![("content-type".into(), "application/json".into())];
    let has_token = req.token.is_some();
    if let Some(token) = req.token.clone() {
        headers.push((
            header.to_string(),
            if prefix.is_empty() {
                token
            } else {
                format!("{prefix}{token}")
            },
        ));
    }
    let keys = KeyRotation {
        header,
        prefix,
        alternates: if has_token {
            req.alt_tokens.clone()
        } else {
            Vec::new()
        },
    };

    let body = build_gemini_body(req, &model)?;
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
    let mut state = GeminiState::new();
    let mut first_chunk = true;
    while let Some(chunk) = next_chunk(&mut stream, first_chunk, dialect).await? {
        first_chunk = false;
        for evt in parser.feed(&chunk) {
            if let Ok(v) = serde_json::from_str::<Value>(&evt.data) {
                handle_gemini_event(&v, &mut state, out).await?;
            }
        }
    }
    for evt in parser.finish() {
        if let Ok(v) = serde_json::from_str::<Value>(&evt.data) {
            handle_gemini_event(&v, &mut state, out).await?;
        }
    }

    if !state.saw_terminal {
        return Err(WireError::network(
            "stream ended without a Gemini finishReason",
        ));
    }
    if !state.thought.is_empty() {
        let block = json!({
            "type": "gemini_thinking",
            "text": state.thought,
        });
        out.send(StreamEvent::ReasoningBlock(block)).await.ok();
    }
    for pending in state.calls {
        if pending.tool.is_empty() {
            continue;
        }
        let arguments = match pending.args {
            Value::String(s) => repair_json(&s),
            other => other,
        };
        out.send(StreamEvent::Call(ToolCall {
            id: pending.id,
            tool: pending.tool,
            arguments,
        }))
        .await
        .ok();
    }
    out.send(StreamEvent::Finished {
        stop: state.stop,
        usage: state.usage,
    })
    .await
    .ok();
    Ok(())
}

async fn handle_gemini_event(
    v: &Value,
    state: &mut GeminiState,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<(), WireError> {
    if let Some(err) = v.get("error").filter(|e| e.is_object()) {
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("provider stream error")
            .to_string();
        let status = err.get("status").and_then(Value::as_str).unwrap_or("");
        let code = err.get("code").and_then(Value::as_u64).unwrap_or(0);
        let auth =
            code == 401 || code == 403 || matches!(status, "PERMISSION_DENIED" | "UNAUTHENTICATED");
        let retryable = code == 429
            || code >= 500
            || matches!(
                status,
                "RESOURCE_EXHAUSTED" | "UNAVAILABLE" | "INTERNAL" | "DEADLINE_EXCEEDED"
            );
        return Err(if retryable {
            WireError::network(message)
        } else {
            WireError {
                class: if auth {
                    ErrorClass::Auth
                } else {
                    ErrorClass::Protocol
                },
                retryable: false,
                message,
            }
        });
    }
    if let Some(reason) = v
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
    {
        return Err(WireError {
            class: ErrorClass::Protocol,
            retryable: false,
            message: format!("safety classifier refused this turn ({reason})"),
        });
    }
    if let Some(usage) = v.get("usageMetadata").filter(|u| u.is_object()) {
        parse_gemini_usage(usage, &mut state.usage);
    }
    let Some(candidates) = v.get("candidates").and_then(Value::as_array) else {
        return Ok(());
    };
    for candidate in candidates {
        if let Some(parts) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for part in parts {
                let signature = part
                    .get("thoughtSignature")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty());
                let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
                if is_thought {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        state.thought.push_str(text);
                        if !text.is_empty() {
                            out.send(StreamEvent::Thought(text.to_string())).await.ok();
                        }
                    }
                    if let Some(sig) = signature {
                        let block = json!({
                            "type": "gemini_thinking",
                            "text": state.thought,
                            "thoughtSignature": sig,
                        });
                        state.thought.clear();
                        out.send(StreamEvent::ReasoningBlock(block)).await.ok();
                    }
                    continue;
                }
                // A signature can arrive on its own part after the thought
                // text chunks (no `thought` flag, no text, no functionCall).
                let has_function_call = part.get("functionCall").is_some();
                let has_text = part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.is_empty());
                if let Some(sig) = signature
                    && !has_function_call
                    && !has_text
                {
                    let block = json!({
                        "type": "gemini_thinking",
                        "text": std::mem::take(&mut state.thought),
                        "thoughtSignature": sig,
                    });
                    out.send(StreamEvent::ReasoningBlock(block)).await.ok();
                    continue;
                }
                if !state.thought.is_empty() {
                    let block = json!({
                        "type": "gemini_thinking",
                        "text": std::mem::take(&mut state.thought),
                    });
                    out.send(StreamEvent::ReasoningBlock(block)).await.ok();
                }
                if let Some(fc) = part.get("functionCall").and_then(Value::as_object) {
                    let tool = fc
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if tool.is_empty() {
                        continue;
                    }
                    let id = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("call_{}", state.calls.len()));
                    let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    let args = match args {
                        Value::String(s) => repair_json(&s),
                        other => other,
                    };
                    if let Some(sig) = signature {
                        let block = json!({
                            "type": "gemini_tool_signature",
                            "call_id": id,
                            "tool": tool,
                            "thoughtSignature": sig,
                        });
                        out.send(StreamEvent::ReasoningBlock(block)).await.ok();
                    }
                    state.calls.push(PendingCall { id, tool, args });
                    continue;
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        out.send(StreamEvent::Text(text.to_string())).await.ok();
                    }
                    if let Some(sig) = signature {
                        out.send(StreamEvent::ReasoningBlock(json!({
                            "type": "gemini_text_signature",
                            "thoughtSignature": sig,
                        })))
                        .await
                        .ok();
                    }
                }
            }
        }
        if let Some(reason) = candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .filter(|r| !r.is_empty() && *r != "FINISH_REASON_UNSPECIFIED")
        {
            match reason {
                "MAX_TOKENS" => {
                    state.stop = Stop::Length;
                    state.saw_terminal = true;
                }
                "SAFETY"
                | "RECITATION"
                | "BLOCKLIST"
                | "PROHIBITED_CONTENT"
                | "SPII"
                | "IMAGE_SAFETY"
                | "IMAGE_PROHIBITED_CONTENT"
                | "IMAGE_RECITATION" => {
                    return Err(WireError {
                        class: ErrorClass::Protocol,
                        retryable: false,
                        message: format!("safety classifier refused this turn ({reason})"),
                    });
                }
                "MALFORMED_FUNCTION_CALL" => {
                    return Err(WireError {
                        class: ErrorClass::Protocol,
                        retryable: false,
                        message: "provider returned a malformed function call".to_string(),
                    });
                }
                _ => {
                    state.stop = Stop::Done;
                    state.saw_terminal = true;
                }
            }
        }
    }
    Ok(())
}

fn parse_gemini_usage(u: &Value, usage: &mut Usage) {
    let cached = u
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if let Some(prompt) = u.get("promptTokenCount").and_then(Value::as_u64) {
        usage.input = prompt.saturating_sub(cached);
    }
    let candidates = u
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = u
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if u.get("candidatesTokenCount").is_some() || u.get("thoughtsTokenCount").is_some() {
        usage.output = candidates.saturating_add(thoughts);
    }
    usage.cache_read = cached;
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn vertex_auth_detection_matches_aiplatform_hosts() {
        assert!(is_vertex_base_url(
            "https://us-central1-aiplatform.googleapis.com"
        ));
        assert!(is_vertex_base_url(
            "https://aiplatform.googleapis.com/v1beta"
        ));
        assert!(!is_vertex_base_url(
            "https://generativelanguage.googleapis.com"
        ));
        assert!(!is_vertex_base_url(
            "https://aiplatform.googleapis.com.evil.test"
        ));
        assert_eq!(
            gemini_auth_scheme("https://us-central1-aiplatform.googleapis.com"),
            ("authorization", "Bearer ")
        );
        assert_eq!(
            gemini_auth_scheme("https://generativelanguage.googleapis.com"),
            ("x-goog-api-key", "")
        );
    }

    #[test]
    fn endpoint_uses_v1beta_and_alt_sse() {
        assert_eq!(
            gemini_endpoint(
                "https://generativelanguage.googleapis.com",
                "gemini-2.5-pro"
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            gemini_endpoint("https://example.test/v1beta/", "m"),
            "https://example.test/v1beta/models/m:streamGenerateContent?alt=sse"
        );
    }

    #[test]
    fn schema_sanitizer_strips_unsupported_keywords() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "path": { "type": ["string", "null"], "description": "file" },
                "nested": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": { "n": { "type": "integer", "minimum": 1 } }
                }
            },
            "required": ["path"]
        });
        let clean = sanitize_gemini_schema(&schema);
        assert!(clean.get("$schema").is_none());
        assert!(clean.get("additionalProperties").is_none());
        assert_eq!(clean["properties"]["path"]["type"], "string");
        assert_eq!(clean["properties"]["path"]["nullable"], true);
        assert!(
            clean["properties"]["nested"]
                .get("additionalProperties")
                .is_none()
        );
        assert_eq!(
            clean["properties"]["nested"]["properties"]["n"]["minimum"],
            1.0
        );
    }

    #[test]
    fn usage_keeps_input_cache_exclusive_and_adds_thoughts() {
        let mut usage = Usage::default();
        parse_gemini_usage(
            &json!({
                "promptTokenCount": 100,
                "candidatesTokenCount": 20,
                "cachedContentTokenCount": 40,
                "thoughtsTokenCount": 7
            }),
            &mut usage,
        );
        assert_eq!(usage.input, 60);
        assert_eq!(usage.output, 27);
        assert_eq!(usage.cache_read, 40);
    }
}
