//! Native AWS Bedrock Converse Stream wire.
//!
//! Pure-Rust SigV4 signing (SHA-256 + hand-rolled RFC 2104 HMAC, no AWS
//! SDK) and a pure-Rust binary AWS EventStream frame decoder. Speaks
//! `POST /model/{url-encoded-model}/converse-stream` with Bedrock's
//! Converse JSON shape (`system`, `messages`, `toolConfig`,
//! `inferenceConfig`, `additionalModelRequestFields`) and cachePoint
//! markers after system/tools/history.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ka_protocol::{ErrorClass, Stop, Usage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;

use crate::client::{WireError, next_chunk, percent_encode_component, post_sse};
use crate::json_repair::repair_json;
use crate::speaker::{SpeakRequest, Speaker, StreamEvent, ToolCall, TurnRole, speak_failed};

/// Speaker for `wire = "aws_bedrock"` dialects.
#[derive(Debug, Clone)]
pub struct AwsBedrock {
    client: reqwest::Client,
}

impl AwsBedrock {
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

impl Default for AwsBedrock {
    fn default() -> Self {
        Self::new()
    }
}

impl Speaker for AwsBedrock {
    fn speak<'a>(
        &'a self,
        req: SpeakRequest,
        out: mpsc::Sender<StreamEvent>,
    ) -> crate::speaker::SpeakFuture<'a> {
        Box::pin(async move {
            if let Err(e) = speak_bedrock(&self.client, &req, &out).await {
                let _ = out.send(speak_failed(e)).await;
            }
        })
    }
}

// ───────────────────────────── SigV4 (pure Rust) ─────────────────────────

/// RFC 2104 HMAC-SHA256 over `data` with `key`.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        let digest = Sha256::digest(key);
        block[..32].copy_from_slice(&digest);
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= block[i];
        opad[i] ^= block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_digest = inner.finalize();
    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let out = outer.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Lowercase hex SHA-256 of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    hex_lower(&digest)
}

fn normalize_header_value(value: &str) -> String {
    let mut out = String::new();
    let mut in_space = false;
    for ch in value.trim().chars() {
        if ch.is_whitespace() {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(ch);
            in_space = false;
        }
    }
    out
}

/// Build the AWS SigV4 canonical request (`headers` names are lowercased
/// and sorted; values trimmed with internal whitespace collapsed). Returns
/// `(canonical_request, signed_headers)`.
pub fn canonical_request(
    method: &str,
    canonical_uri: &str,
    canonical_query: &str,
    headers: &[(String, String)],
    payload_hash: &str,
) -> (String, String) {
    let uri = if canonical_uri.is_empty() {
        "/"
    } else {
        canonical_uri
    };
    let mut normalized: Vec<(String, String)> = headers
        .iter()
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), normalize_header_value(v)))
        .collect();
    normalized.sort_by(|a, b| a.0.cmp(&b.0));
    let mut canonical_headers = String::new();
    let mut names: Vec<String> = Vec::new();
    for (name, value) in &normalized {
        canonical_headers.push_str(name);
        canonical_headers.push(':');
        canonical_headers.push_str(value);
        canonical_headers.push('\n');
        if !names.iter().any(|n| n == name) {
            names.push(name.clone());
        }
    }
    let signed_headers = names.join(";");
    let canonical = format!(
        "{method}\n{uri}\n{canonical_query}\n{canonical_headers}\n{signed_headers}\n{payload_hash}"
    );
    (canonical, signed_headers)
}

/// AWS string-to-sign document.
pub fn string_to_sign(amz_date: &str, scope: &str, canonical_request: &str) -> String {
    format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        sha256_hex(canonical_request.as_bytes())
    )
}

/// Derived SigV4 signing key.
pub fn signing_key(secret_key: &str, date: &str, region: &str, service: &str) -> [u8; 32] {
    let k_date = hmac_sha256(format!("AWS4{secret_key}").as_bytes(), date.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    hmac_sha256(&k_service, b"aws4_request")
}

/// Hex signature for one string-to-sign.
pub fn compute_signature(
    secret_key: &str,
    date: &str,
    region: &str,
    service: &str,
    string_to_sign: &str,
) -> String {
    let key = signing_key(secret_key, date, region, service);
    hex_lower(&hmac_sha256(&key, string_to_sign.as_bytes()))
}

/// Sign a request and return the headers to send (`host`, `content-type`,
/// `x-amz-date`, `x-amz-content-sha256`, optional `x-amz-security-token`,
/// and `authorization`).
#[allow(clippy::too_many_arguments)]
pub fn sign_v4(
    method: &str,
    host: &str,
    path: &str,
    query: &str,
    content_type: &str,
    payload: &[u8],
    region: &str,
    service: &str,
    amz_date: &str,
    access_key: &str,
    secret_key: &str,
    session_token: Option<&str>,
) -> Result<Vec<(String, String)>, WireError> {
    let date = amz_date.get(..8).ok_or_else(|| WireError {
        class: ErrorClass::Protocol,
        retryable: false,
        message: format!("invalid AWS timestamp {amz_date:?}"),
    })?;
    let payload_hash = sha256_hex(payload);
    let mut headers: Vec<(String, String)> = vec![
        ("host".into(), host.to_string()),
        ("content-type".into(), content_type.to_string()),
        ("x-amz-date".into(), amz_date.to_string()),
        ("x-amz-content-sha256".into(), payload_hash.clone()),
    ];
    if let Some(token) = session_token.filter(|t| !t.is_empty()) {
        headers.push(("x-amz-security-token".into(), token.to_string()));
    }
    let (canonical, signed_headers) =
        canonical_request(method, path, query, &headers, &payload_hash);
    let scope = format!("{date}/{region}/{service}/aws4_request");
    let sts = string_to_sign(amz_date, &scope, &canonical);
    let signature = compute_signature(secret_key, date, region, service, &sts);
    headers.push((
        "authorization".into(),
        format!(
            "AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
        ),
    ));
    Ok(headers)
}

/// UTC `YYYYMMDDTHHMMSSZ` from a duration since the epoch.
pub fn amz_date_from_duration(since_epoch: Duration) -> String {
    let secs = since_epoch.as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

fn current_amz_date() -> String {
    amz_date_from_duration(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default(),
    )
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

// ──────────────────── AWS EventStream binary decoder ─────────────────────

/// Cap on one EventStream frame (hostile length field guard).
pub const MAX_EVENTSTREAM_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// One decoded AWS EventStream message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventStreamMessage {
    /// Message headers (name/value pairs, string-rendered).
    pub headers: Vec<(String, String)>,
    /// Raw payload bytes (usually UTF-8 JSON).
    pub payload: Vec<u8>,
}

impl EventStreamMessage {
    /// First header matching `name`, if any.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Incremental AWS EventStream frame decoder: feed arbitrary byte chunks,
/// receive complete CRC-verified messages. Pure Rust, no unsafe.
#[derive(Debug, Default)]
pub struct EventStreamDecoder {
    buf: Vec<u8>,
}

impl EventStreamDecoder {
    /// New empty decoder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed bytes and decode every complete frame they finish.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<EventStreamMessage>, WireError> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while self.buf.len() >= 4 {
            let total =
                u32::from_be_bytes([self.buf[0], self.buf[1], self.buf[2], self.buf[3]]) as usize;
            if !(16..=MAX_EVENTSTREAM_FRAME_BYTES).contains(&total) {
                return Err(WireError {
                    class: ErrorClass::Protocol,
                    retryable: false,
                    message: format!("invalid AWS EventStream frame length {total}"),
                });
            }
            if self.buf.len() < total {
                break;
            }
            let message = decode_eventstream_frame(&self.buf[..total])?;
            self.buf.drain(..total);
            out.push(message);
        }
        Ok(out)
    }

    /// Finish at EOF: an incomplete frame is a truncated stream error.
    pub fn finish(&mut self) -> Result<(), WireError> {
        if self.buf.is_empty() {
            Ok(())
        } else {
            self.buf.clear();
            Err(WireError::network(
                "truncated AWS EventStream frame at end of stream",
            ))
        }
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Checked slice helper for binary parsing.
fn take<'a>(bytes: &'a [u8], at: &mut usize, len: usize) -> Result<&'a [u8], WireError> {
    let end = at
        .checked_add(len)
        .filter(|end| *end <= bytes.len())
        .ok_or_else(|| WireError {
            class: ErrorClass::Protocol,
            retryable: false,
            message: "truncated AWS EventStream header".to_string(),
        })?;
    let slice = &bytes[*at..end];
    *at = end;
    Ok(slice)
}

fn parse_headers(bytes: &[u8]) -> Result<Vec<(String, String)>, WireError> {
    let mut headers = Vec::new();
    let mut at = 0usize;
    while at < bytes.len() {
        let name_len = usize::from(take(bytes, &mut at, 1)?[0]);
        let name = String::from_utf8_lossy(take(bytes, &mut at, name_len)?).into_owned();
        let kind = take(bytes, &mut at, 1)?[0];
        let value = match kind {
            0 => "true".to_string(),
            1 => "false".to_string(),
            2 => i8::from_be_bytes([take(bytes, &mut at, 1)?[0]]).to_string(),
            3 => {
                let b = take(bytes, &mut at, 2)?;
                i16::from_be_bytes([b[0], b[1]]).to_string()
            }
            4 => {
                let b = take(bytes, &mut at, 4)?;
                i32::from_be_bytes([b[0], b[1], b[2], b[3]]).to_string()
            }
            5 | 8 => {
                let b = take(bytes, &mut at, 8)?;
                i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]).to_string()
            }
            6 | 7 => {
                let b = take(bytes, &mut at, 2)?;
                let len = usize::from(u16::from_be_bytes([b[0], b[1]]));
                let data = take(bytes, &mut at, len)?;
                if kind == 7 {
                    String::from_utf8_lossy(data).into_owned()
                } else {
                    hex_lower(data)
                }
            }
            9 => hex_lower(take(bytes, &mut at, 16)?),
            other => {
                return Err(WireError {
                    class: ErrorClass::Protocol,
                    retryable: false,
                    message: format!("unknown AWS EventStream header type {other}"),
                });
            }
        };
        headers.push((name, value));
    }
    Ok(headers)
}

fn decode_eventstream_frame(frame: &[u8]) -> Result<EventStreamMessage, WireError> {
    let malformed = |message: &str| WireError {
        class: ErrorClass::Protocol,
        retryable: false,
        message: message.to_string(),
    };
    if frame.len() < 16 {
        return Err(malformed("AWS EventStream frame shorter than prelude"));
    }
    let total = u32::from_be_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
    if total != frame.len() {
        return Err(malformed("AWS EventStream total length mismatch"));
    }
    let headers_len = u32::from_be_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
    let prelude_crc = u32::from_be_bytes([frame[8], frame[9], frame[10], frame[11]]);
    if crc32(&frame[..8]) != prelude_crc {
        return Err(malformed("AWS EventStream prelude CRC mismatch"));
    }
    let payload_start = 12usize
        .checked_add(headers_len)
        .ok_or_else(|| malformed("AWS EventStream headers length overflow"))?;
    let message_end = frame.len() - 4;
    if payload_start > message_end {
        return Err(malformed(
            "AWS EventStream headers length exceeds frame size",
        ));
    }
    let message_crc = u32::from_be_bytes([
        frame[message_end],
        frame[message_end + 1],
        frame[message_end + 2],
        frame[message_end + 3],
    ]);
    if crc32(&frame[..message_end]) != message_crc {
        return Err(malformed("AWS EventStream message CRC mismatch"));
    }
    let headers = parse_headers(&frame[12..payload_start])?;
    Ok(EventStreamMessage {
        headers,
        payload: frame[payload_start..message_end].to_vec(),
    })
}

// ───────────────────────── Converse Stream wire ──────────────────────────

fn nonempty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn model_from_selector(req: &SpeakRequest) -> String {
    req.dialect.wire_model.clone().unwrap_or_else(|| {
        req.model_id
            .split_once('/')
            .map(|(_, m)| m.to_string())
            .unwrap_or(req.model_id.clone())
    })
}

fn bedrock_media_block(image: &crate::ImagePart) -> Value {
    if image.media_type == "application/pdf" {
        return json!({
            "document": {
                "name": "document",
                "format": "pdf",
                "source": { "bytes": image.data },
            }
        });
    }
    let format = match image.media_type.as_str() {
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "png",
    };
    json!({
        "image": {
            "format": format,
            "source": { "bytes": image.data },
        }
    })
}

fn push_message(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(existing) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        existing.extend(blocks);
        return;
    }
    messages.push(json!({ "role": role, "content": blocks }));
}

fn cache_point() -> Value {
    json!({ "cachePoint": { "type": "default" } })
}

/// Build the Bedrock Converse request JSON. `cachePoint` markers land
/// AFTER system, tools, and the final history message as Converse requires.
pub fn build_converse_body(req: &SpeakRequest) -> Result<Value, WireError> {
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
    if dialect.flags.server_search && req.native_search {
        return Err(WireError {
            class: ErrorClass::Unsupported,
            retryable: false,
            message: format!(
                "model {}: server_search is not supported on the aws_bedrock wire",
                req.model_id
            ),
        });
    }

    let mut body = json!({});
    if !req.system.is_empty() {
        body["system"] = json!([
            { "text": req.system },
            cache_point(),
        ]);
    }

    let mut messages: Vec<Value> = Vec::new();
    for m in &req.messages {
        match m.role {
            TurnRole::User => {
                let mut blocks = Vec::new();
                if !m.content.is_empty() {
                    blocks.push(json!({ "text": m.content }));
                }
                for image in &m.images {
                    blocks.push(bedrock_media_block(image));
                }
                push_message(&mut messages, "user", blocks);
            }
            TurnRole::Assistant => {
                let mut blocks = Vec::new();
                for block in &m.reasoning_blocks {
                    if let Some("thinking" | "bedrock_thinking") =
                        block.get("type").and_then(Value::as_str)
                    {
                        let signature = block
                            .get("signature")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        if let Some(signature) = signature {
                            let text = block
                                .get("thinking")
                                .or_else(|| block.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            blocks.push(json!({
                                "reasoningContent": {
                                    "reasoningText": {
                                        "text": text,
                                        "signature": signature,
                                    }
                                }
                            }));
                        }
                    }
                }
                if !m.content.is_empty() {
                    blocks.push(json!({ "text": m.content }));
                }
                for call in &m.calls {
                    blocks.push(json!({
                        "toolUse": {
                            "toolUseId": call.id,
                            "name": call.tool,
                            "input": call.arguments,
                        }
                    }));
                }
                push_message(&mut messages, "assistant", blocks);
            }
            TurnRole::Tool => {
                let mut blocks = Vec::new();
                for r in &m.results {
                    let mut content = Vec::new();
                    if !r.content.is_empty() {
                        content.push(json!({ "text": r.content }));
                    }
                    for image in &r.images {
                        content.push(bedrock_media_block(image));
                    }
                    if content.is_empty() {
                        content.push(json!({ "text": "" }));
                    }
                    let mut block = json!({
                        "toolResult": {
                            "toolUseId": r.call_id,
                            "content": content,
                        }
                    });
                    if r.is_error {
                        block["toolResult"]["status"] = json!("error");
                    }
                    blocks.push(block);
                }
                push_message(&mut messages, "user", blocks);
            }
        }
    }
    // cachePoint after the final history message (Bedrock caps 4 markers;
    // system + tools + history stay within the limit).
    if let Some(last) = messages.last_mut()
        && let Some(content) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        content.push(cache_point());
    }
    if !messages.is_empty() {
        body["messages"] = Value::Array(messages);
    }

    let mut tools: Vec<Value> = req
        .tools
        .iter()
        .map(|t| {
            json!({
                "toolSpec": {
                    "name": t.name,
                    "description": t.description,
                    "inputSchema": { "json": t.parameters },
                }
            })
        })
        .collect();
    if let Some(schema) = &req.schema {
        tools.push(json!({
            "toolSpec": {
                "name": "structured_output",
                "description": "Reply with the final answer as JSON matching the given schema.",
                "inputSchema": { "json": schema },
            }
        }));
    }
    if !tools.is_empty() {
        tools.push(cache_point());
        body["toolConfig"] = json!({ "tools": tools });
        if req.schema.is_some() {
            body["toolConfig"]["toolChoice"] = json!({
                "tool": { "name": "structured_output" }
            });
        }
    }

    if dialect.max_output > 0 {
        body["inferenceConfig"] = json!({ "maxTokens": dialect.max_output });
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
            let budget = dialect
                .effort_budgets
                .get(&level)
                .or_else(|| dialect.effort_budgets.get(effort))
                .copied()
                .unwrap_or(match level.as_str() {
                    "low" | "minimal" => 1024,
                    "medium" => 4096,
                    "high" => 8192,
                    "xhigh" | "max" => 16_384,
                    _ => 4096,
                });
            let cap = dialect.max_output.saturating_sub(1).max(1024);
            body["additionalModelRequestFields"] = json!({
                "thinking": {
                    "type": "enabled",
                    "budget_tokens": budget.min(cap),
                }
            });
        }
    }
    Ok(body)
}

fn split_url(url: &str) -> (String, String) {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    match rest.find('/') {
        Some(idx) => (rest[..idx].to_string(), rest[idx..].to_string()),
        None => (rest.to_string(), "/".to_string()),
    }
}

enum BedrockAuth {
    Bearer(String),
    SigV4 {
        access_key: String,
        secret_key: String,
        session_token: Option<String>,
    },
}

fn resolve_auth(req: &SpeakRequest) -> Result<BedrockAuth, WireError> {
    let dialect_bearer = req.dialect.api_key_env.as_deref() == Some("AWS_BEARER_TOKEN_BEDROCK");
    if let Some(token) = nonempty_env("AWS_BEARER_TOKEN_BEDROCK") {
        return Ok(BedrockAuth::Bearer(token));
    }
    if dialect_bearer && let Some(token) = req.token.clone().filter(|t| !t.trim().is_empty()) {
        return Ok(BedrockAuth::Bearer(token));
    }
    let access = nonempty_env("AWS_ACCESS_KEY_ID");
    let secret = nonempty_env("AWS_SECRET_ACCESS_KEY");
    if let (Some(access_key), Some(secret_key)) = (access, secret) {
        return Ok(BedrockAuth::SigV4 {
            access_key,
            secret_key,
            session_token: nonempty_env("AWS_SESSION_TOKEN"),
        });
    }
    if let Some(token) = req.token.clone().filter(|t| !t.trim().is_empty()) {
        return Ok(BedrockAuth::Bearer(token));
    }
    Err(WireError {
        class: ErrorClass::Auth,
        retryable: false,
        message: "AWS Bedrock credentials missing: set AWS_BEARER_TOKEN_BEDROCK or \
                  AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY"
            .to_string(),
    })
}

async fn speak_bedrock(
    client: &reqwest::Client,
    req: &SpeakRequest,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<(), WireError> {
    let dialect = &req.dialect;
    let region = nonempty_env("AWS_REGION").unwrap_or_else(|| "us-east-1".to_string());
    let base_template = dialect
        .base_url
        .clone()
        .unwrap_or_else(|| "https://bedrock-runtime.{region}.amazonaws.com".to_string());
    let base = base_template.replace("{region}", &region);
    let base = base.trim_end_matches('/');
    let model = model_from_selector(req);
    let url = format!(
        "{base}/model/{}/converse-stream",
        percent_encode_component(&model)
    );
    let body = build_converse_body(req)?;
    let body_text = serde_json::to_string(&body).unwrap_or_else(|_| "{}".into());

    let headers = match resolve_auth(req)? {
        BedrockAuth::Bearer(token) => vec![
            ("content-type".to_string(), "application/json".to_string()),
            ("authorization".to_string(), format!("Bearer {token}")),
        ],
        BedrockAuth::SigV4 {
            access_key,
            secret_key,
            session_token,
        } => {
            let (host, path) = split_url(&url);
            let amz_date = current_amz_date();
            sign_v4(
                "POST",
                &host,
                &path,
                "",
                "application/json",
                body_text.as_bytes(),
                &region,
                "bedrock",
                &amz_date,
                &access_key,
                &secret_key,
                session_token.as_deref(),
            )?
        }
    };

    let resp = post_sse(
        client,
        &url,
        &headers,
        body_text,
        dialect.first_byte_timeout_ms,
        3,
    )
    .await?;

    let mut decoder = EventStreamDecoder::new();
    let mut stream = resp.bytes_stream();
    let mut state = BedrockState::new(req.schema.is_some());
    let mut first_chunk = true;
    while let Some(chunk) = next_chunk(&mut stream, first_chunk, dialect).await? {
        first_chunk = false;
        for message in decoder.feed(&chunk)? {
            handle_eventstream_message(&message, &mut state, out).await?;
        }
    }
    decoder.finish()?;
    if !state.saw_terminal {
        return Err(WireError::network(
            "stream ended without a Bedrock messageStop/stopReason",
        ));
    }
    for block in &state.blocks {
        if block.kind == "reasoning" && !block.signature.is_empty() {
            out.send(StreamEvent::ReasoningBlock(json!({
                "type": "bedrock_thinking",
                "text": block.thinking,
                "signature": block.signature,
            })))
            .await
            .ok();
        }
    }
    out.send(StreamEvent::Finished {
        stop: state.stop,
        usage: state.usage,
    })
    .await
    .ok();
    Ok(())
}

const MAX_TOOL_ARGS_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Default, Clone)]
struct Block {
    kind: String,
    id: String,
    tool: String,
    args: String,
    input: Option<String>,
    thinking: String,
    signature: String,
}

struct BedrockState {
    blocks: Vec<Block>,
    usage: Usage,
    stop: Stop,
    saw_terminal: bool,
    structured: bool,
}

impl BedrockState {
    fn new(structured: bool) -> Self {
        Self {
            blocks: Vec::new(),
            usage: Usage::default(),
            stop: Stop::Done,
            saw_terminal: false,
            structured,
        }
    }
}

fn block_index(body: &Value) -> Option<usize> {
    body.get("contentBlockIndex")
        .or_else(|| body.get("index"))
        .and_then(Value::as_u64)
        .map(|i| i as usize)
        .filter(|i| *i <= 1024)
}

async fn handle_eventstream_message(
    message: &EventStreamMessage,
    state: &mut BedrockState,
    out: &mpsc::Sender<StreamEvent>,
) -> Result<(), WireError> {
    let message_type = message.header(":message-type").unwrap_or("event");
    if matches!(message_type, "exception" | "error") || message.header(":exception-type").is_some()
    {
        let code = message
            .header(":exception-type")
            .or_else(|| message.header(":error-code"))
            .unwrap_or("BedrockException")
            .to_string();
        let payload = std::str::from_utf8(&message.payload).unwrap_or("");
        let message_text = message
            .header(":error-message")
            .map(str::to_string)
            .or_else(|| {
                serde_json::from_str::<Value>(payload).ok().and_then(|v| {
                    v.get("message")
                        .or_else(|| v.get("Message"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
            })
            .unwrap_or_else(|| payload.to_string());
        let lower = code.to_ascii_lowercase();
        let retryable = lower.contains("throttl")
            || lower.contains("serviceunavailable")
            || lower.contains("internalserver")
            || lower.contains("timeout")
            || lower.contains("modelstreamerror");
        let auth = lower.contains("accessdenied")
            || lower.contains("unrecognizedclient")
            || lower.contains("expiredtoken")
            || lower.contains("invalidclienttokenid");
        return Err(if retryable {
            WireError::network(format!("{code}: {message_text}"))
        } else {
            WireError {
                class: if auth {
                    ErrorClass::Auth
                } else {
                    ErrorClass::Protocol
                },
                retryable: false,
                message: format!("{code}: {message_text}"),
            }
        });
    }
    let event_type = message.header(":event-type").unwrap_or("");
    let payload: Value = if message.payload.is_empty() {
        Value::Null
    } else {
        match serde_json::from_slice::<Value>(&message.payload) {
            Ok(v) => v,
            Err(_) => return Ok(()), // malformed event payload: drop, keep streaming
        }
    };
    let nested = [
        "messageStart",
        "contentBlockStart",
        "contentBlockDelta",
        "contentBlockStop",
        "messageStop",
        "metadata",
    ]
    .iter()
    .find_map(|k| payload.get(*k).map(|v| (*k, v)));
    let (kind, body) = match nested {
        Some((k, v)) if event_type.is_empty() || event_type == "chunk" => (k, v),
        _ => (event_type, &payload),
    };
    match kind {
        "messageStart" => {}
        "contentBlockStart" => {
            let Some(index) = block_index(body) else {
                return Ok(());
            };
            while state.blocks.len() <= index {
                state.blocks.push(Block::default());
            }
            let start = body.get("start").unwrap_or(body);
            if let Some(tool_use) = start.get("toolUse").and_then(Value::as_object) {
                state.blocks[index] = Block {
                    kind: "tool".into(),
                    id: tool_use
                        .get("toolUseId")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    tool: tool_use
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    input: tool_use
                        .get("input")
                        .filter(|v| !v.is_null())
                        .map(Value::to_string),
                    ..Block::default()
                };
            } else if let Some(reasoning) = start.get("reasoningContent") {
                state.blocks[index] = Block {
                    kind: "reasoning".into(),
                    thinking: reasoning
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    ..Block::default()
                };
            } else {
                state.blocks[index] = Block {
                    kind: "text".into(),
                    ..Block::default()
                };
            }
        }
        "contentBlockDelta" => {
            let Some(index) = block_index(body) else {
                return Ok(());
            };
            if index >= state.blocks.len() {
                return Ok(());
            }
            let Some(delta) = body.get("delta") else {
                return Ok(());
            };
            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                if !text.is_empty() {
                    out.send(StreamEvent::Text(text.to_string())).await.ok();
                }
            }
            if let Some(input) = delta.pointer("/toolUse/input") {
                let piece = match input {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                let block = &mut state.blocks[index];
                if block.args.len().saturating_add(piece.len()) > MAX_TOOL_ARGS_BYTES {
                    return Err(WireError {
                        class: ErrorClass::Protocol,
                        retryable: false,
                        message: format!(
                            "tool call arguments exceeded {MAX_TOOL_ARGS_BYTES} byte limit"
                        ),
                    });
                }
                block.args.push_str(&piece);
            }
            if let Some(reasoning) = delta.get("reasoningContent") {
                let block = &mut state.blocks[index];
                if let Some(text) = reasoning.get("text").and_then(Value::as_str) {
                    block.thinking.push_str(text);
                    if !text.is_empty() {
                        out.send(StreamEvent::Thought(text.to_string())).await.ok();
                    }
                }
                if let Some(sig) = reasoning.get("signature").and_then(Value::as_str) {
                    block.signature.push_str(sig);
                }
            }
        }
        "contentBlockStop" => {
            let Some(index) = block_index(body) else {
                return Ok(());
            };
            let Some(block) = state.blocks.get(index).cloned() else {
                return Ok(());
            };
            if block.kind == "tool" && !block.tool.is_empty() {
                let args = if block.args.trim().is_empty() {
                    block.input.as_deref().unwrap_or("")
                } else {
                    block.args.as_str()
                };
                if state.structured && block.tool == "structured_output" {
                    out.send(StreamEvent::Text(args.to_string())).await.ok();
                } else {
                    out.send(StreamEvent::Call(ToolCall {
                        id: block.id,
                        tool: block.tool,
                        arguments: repair_json(args),
                    }))
                    .await
                    .ok();
                }
            }
        }
        "messageStop" => {
            let reason = body
                .get("stopReason")
                .and_then(Value::as_str)
                .unwrap_or("end_turn");
            match reason {
                "max_tokens" | "model_context_window_exceeded" => {
                    state.stop = Stop::Length;
                    state.saw_terminal = true;
                }
                "guardrail_intervened" | "content_filtered" => {
                    return Err(WireError {
                        class: ErrorClass::Protocol,
                        retryable: false,
                        message: format!("safety classifier refused this turn ({reason})"),
                    });
                }
                "malformed_tool_use" | "validation_error" => {
                    return Err(WireError {
                        class: ErrorClass::Protocol,
                        retryable: false,
                        message: format!("provider stopped the turn ({reason})"),
                    });
                }
                _ => {
                    state.stop = Stop::Done;
                    state.saw_terminal = true;
                }
            }
        }
        "metadata" => {
            if let Some(usage) = body.get("usage").filter(|u| u.is_object()) {
                if let Some(v) = usage.get("inputTokens").and_then(Value::as_u64) {
                    state.usage.input = v;
                }
                if let Some(v) = usage.get("outputTokens").and_then(Value::as_u64) {
                    state.usage.output = v;
                }
                if let Some(v) = usage.get("cacheReadInputTokens").and_then(Value::as_u64) {
                    state.usage.cache_read = v;
                }
                if let Some(v) = usage.get("cacheWriteInputTokens").and_then(Value::as_u64) {
                    state.usage.cache_write = v;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn hmac_matches_rfc_4231_vector() {
        // RFC 4231 test case 2
        let mac = hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn amz_date_formats_known_epoch() {
        assert_eq!(
            amz_date_from_duration(Duration::from_secs(1_440_938_160)),
            "20150830T123600Z"
        );
    }

    #[test]
    fn eventstream_decoder_rejects_bad_crc() {
        let mut frame = Vec::new();
        frame.extend_from_slice(&20u32.to_be_bytes());
        frame.extend_from_slice(&0u32.to_be_bytes());
        let prelude_crc = crc32(&frame[..8]);
        frame.extend_from_slice(&prelude_crc.to_be_bytes());
        frame.extend_from_slice(&[0u8; 4]);
        let msg_crc = crc32(&frame);
        frame.extend_from_slice(&msg_crc.to_be_bytes());
        assert!(EventStreamDecoder::new().feed(&frame).is_ok());
        frame[16] ^= 0xff;
        let err = EventStreamDecoder::new().feed(&frame).unwrap_err();
        assert_eq!(err.class, ErrorClass::Protocol);
    }
}
