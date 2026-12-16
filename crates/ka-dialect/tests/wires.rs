//! Wire conformance tests: recorded SSE transcripts replayed through a
//! local socket, exercising the full request/build → stream → decode path
//! with zero provider keys. These are the CI fixture suites Phase 1
//! mandates.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use ka_dialect::dialects::{Catalog, Dialect};
use ka_dialect::speaker::{SpeakRequest, Speaker, StreamEvent, TurnMessage, TurnRole};
use ka_dialect::wire_responses::OpenaiResponses;
use ka_dialect::{AnthropicMessages, AwsBedrock, GoogleGemini, OpenaiChat};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

// ---------------------------------------------------------------- fixtures

const OPENAI_BASIC: &str = r#"
data: {"choices":[{"delta":{"role":"assistant","content":"Hel"}}]}

data: {"choices":[{"delta":{"content":"lo ka"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":4}}}

data: [DONE]

"#;

const OPENAI_TOOLS: &str = r#"
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read","arguments":""}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"pa"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"th\": \"src/x.rs\"}"}}]}}]}

data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}

data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":18}}

data: [DONE]

"#;

const OPENAI_MALFORMED_CHUNK: &str = r#"
data: {"choices":[{"delta":{"content":"good"}}]}

data: !!not json!!

data: {"choices":[{"delta":{"content":" after"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#;

// A clean EOF without [DONE]/finish_reason: the connection died while
// the model was still reasoning (the v0.4.0 silent-"(no text)" failure).
const OPENAI_TRUNCATED: &str = r#"
data: {"choices":[{"delta":{"reasoning_content":"still planning"}}]}

"#;

// Truncated after complete tool-call fragments but before completion:
// the wire must not surface the call (a retry will re-drive it).
const OPENAI_TRUNCATED_TOOL: &str = r#"
data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"read","arguments":"{\"path\":\"src/x.rs\"}"}}]}}]}

"#;

const ANTHROPIC_BASIC: &str = r#"
event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":25,"cache_read_input_tokens":10,"cache_creation_input_tokens":5}}}

event: ping
data: {"type":"ping"}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"lo"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":2}}

data: {"type":"message_stop"}

"#;

const ANTHROPIC_THINKING_TOOL: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":40}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"pondering"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"edit","input":{}}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"path\": \"a.rs\","}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"old\": \"x\""}}

data: {"type":"content_block_stop","index":1}

data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":30}}

data: {"type":"message_stop"}

"#;

const ANTHROPIC_TRUNCATED: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}

"#;

// ---------------------------------------------------------------- helpers

/// Serve one canned SSE response; returns the bound address plus the
/// captured raw request (headers + body). Only the wire's own `POST`
/// consumes it: stray connections — port probers on the host reach a
/// fresh loopback listener with bare `GET /` requests — are answered
/// `404` and skipped.
async fn serve_sse(response: &'static str) -> (std::net::SocketAddr, Arc<Mutex<Option<String>>>) {
    serve_sse_waiting(Arc::from(response), std::time::Duration::from_secs(10)).await
}

/// [`serve_sse`] for a response built at runtime.
async fn serve_sse_owned(response: String) -> (std::net::SocketAddr, Arc<Mutex<Option<String>>>) {
    serve_sse_waiting(Arc::from(response), std::time::Duration::from_secs(10)).await
}

/// Serve raw HTTP responses — status line included — one per accepted
/// `POST`, in order; connections past the list are closed.
async fn serve_raw(responses: Vec<&'static str>) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        for response in responses {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                let read =
                    tokio::time::timeout(std::time::Duration::from_secs(10), sock.read(&mut tmp))
                        .await;
                let Ok(Ok(n)) = read else {
                    break;
                };
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if request_complete(&buf) {
                    break;
                }
            }
            if buf.starts_with(b"POST ") {
                let _ = sock.write_all(response.as_bytes()).await;
            } else {
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
            }
            let _ = sock.shutdown().await;
        }
    });
    addr
}

/// [`serve_sse`] with an explicit read timeout: a connection that never
/// speaks is dropped once it expires instead of blocking the listener.
async fn serve_sse_waiting(
    response: Arc<str>,
    read_timeout: std::time::Duration,
) -> (std::net::SocketAddr, Arc<Mutex<Option<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cap = captured.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                let read = tokio::time::timeout(read_timeout, sock.read(&mut tmp)).await;
                let Ok(Ok(n)) = read else {
                    break;
                };
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if request_complete(&buf) {
                    break;
                }
            }
            if !buf.starts_with(b"POST ") {
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = sock.shutdown().await;
                continue;
            }
            *cap.lock() = Some(String::from_utf8_lossy(&buf).into_owned());
            let http = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{response}"
            );
            let _ = sock.write_all(http.as_bytes()).await;
            let _ = sock.shutdown().await;
            return;
        }
    });
    (addr, captured)
}

fn request_complete(buf: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(buf) else {
        return false;
    };
    let Some(pos) = s.find("\r\n\r\n") else {
        return false;
    };
    let lower = s.to_ascii_lowercase();
    if let Some(cl) = lower
        .lines()
        .find_map(|l| l.strip_prefix("content-length:"))
        .and_then(|v| v.trim().parse::<usize>().ok())
    {
        return buf.len() >= pos + 4 + cl;
    }
    // chunked: wait for the terminating zero chunk (or any body at all
    // if the sender never terminates — bounded by the read loop's EOF)
    if lower.lines().any(|l| l.starts_with("transfer-encoding:")) {
        return s.ends_with("0\r\n\r\n");
    }
    // no body intent (GET) or headers only: complete
    true
}

fn dialect_for(wire: &str, addr: std::net::SocketAddr, extra: &str) -> Dialect {
    let text = format!(
        "[dialects.\"test/m\"]\nwire = \"{wire}\"\nbase_url = \"http://{addr}/v1\"\ncontext = 100000\n{extra}"
    );
    let catalog = Catalog::parse(&text).unwrap();
    catalog.get("test/m").cloned().unwrap()
}

fn request(dialect: Dialect, system: &str) -> SpeakRequest {
    SpeakRequest {
        model_id: "test/m".to_string(),
        dialect,
        effort: None,
        system: system.to_string(),
        messages: vec![TurnMessage {
            role: TurnRole::User,
            content: "hi".to_string(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
            reasoning_blocks: Vec::new(),
            images: Vec::new(),
        }],
        tools: Vec::new(),
        token: Some("k-test-token".to_string()),
        alt_tokens: Vec::new(),
        cache_key: None,
        session_id: None,
        schema: None,
        native_search: false,
        service_tier: None,
    }
}

async fn collect(speaker: &dyn Speaker, req: SpeakRequest) -> Vec<StreamEvent> {
    let (tx, mut rx) = tokio::sync::mpsc::channel(256);
    speaker.speak(req, tx).await;
    let mut out = Vec::new();
    while let Ok(evt) = rx.try_recv() {
        out.push(evt);
    }
    out
}

/// Stray connections never consume the canned response: a port prober's
/// `GET /`, a connection closed without a word, and one held open past
/// the read timeout are each skipped — the wire's own POST gets the
/// same stream the plain fixture serves.
#[tokio::test]
async fn fixture_stray_connections_never_consume_the_response() {
    let (addr, captured) = serve_sse_waiting(
        Arc::from(OPENAI_BASIC),
        std::time::Duration::from_millis(50),
    )
    .await;
    // a port prober's probe
    let mut probe = tokio::net::TcpStream::connect(addr).await.unwrap();
    probe
        .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let mut probe_response = Vec::new();
    let _ = probe.read_to_end(&mut probe_response).await;
    let probe_response = String::from_utf8_lossy(&probe_response).into_owned();
    assert!(
        probe_response.starts_with("HTTP/1.1 404"),
        "{probe_response}"
    );
    // a connection closed without a word
    drop(tokio::net::TcpStream::connect(addr).await.unwrap());
    // one held open past the read timeout
    let held = tokio::net::TcpStream::connect(addr).await.unwrap();
    // the wire's own request still gets the body
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "be brief")).await;
    drop(held);
    let (plain, _) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", plain, "");
    let baseline = collect(&OpenaiChat::new(), request(dialect, "be brief")).await;
    assert_eq!(
        events, baseline,
        "the hardened fixture serves the same stream"
    );
    let raw = captured.lock().clone().unwrap();
    assert!(raw.starts_with("POST "), "only the model request: {raw}");
    assert!(raw.contains("be brief"), "{raw}");
}

// ---------------------------------------------------------------- openai

#[tokio::test]
async fn openai_basic_stream_text_and_usage() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "be brief")).await;

    assert_eq!(
        events,
        vec![
            StreamEvent::Text("Hel".into()),
            StreamEvent::Text("lo ka".into()),
            StreamEvent::Finished {
                stop: ka_protocol::Stop::Done,
                usage: ka_protocol::Usage {
                    input: 8,
                    output: 3,
                    cache_read: 4,
                    cache_write: 0,
                    cost: 0.0,
                },
            },
        ]
    );

    let raw = captured.lock().clone().unwrap();
    assert!(
        raw.contains("authorization: Bearer k-test-token"),
        "auth header missing:\n{raw}"
    );
    assert!(
        raw.contains("\"model\":\"m\""),
        "wire model should strip vendor:\n{raw}"
    );
    assert!(raw.contains("\"stream\":true"), "{raw}");
    assert!(
        raw.contains("\"role\":\"system\""),
        "system role expected:\n{raw}"
    );
    assert!(raw.contains("be brief"), "{raw}");
}

/// Vendor-declared session header (opencode-go routes by conversation):
/// present for a mapped vendor with a session id, absent otherwise.
#[tokio::test]
async fn openai_session_header_rides_mapped_vendor_only() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let mut req = request(dialect, "be brief");
    req.model_id = "opencode-go/kimi-k3".to_string();
    req.session_id = Some("sess-42".to_string());
    let _ = collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    assert!(
        raw.contains("x-opencode-session: sess-42"),
        "session header missing for opencode-go:\n{raw}"
    );
    assert!(
        raw.to_lowercase().contains("user-agent: ka/"),
        "wire must identify itself with the ka user agent:\n{raw}"
    );

    // unmapped vendor: the id must not leak under any header name
    let (addr2, captured2) = serve_sse(OPENAI_BASIC).await;
    let mut req2 = request(dialect_for("openai_chat", addr2, ""), "be brief");
    req2.session_id = Some("sess-42".to_string());
    let _ = collect(&OpenaiChat::new(), req2).await;
    let raw2 = captured2.lock().clone().unwrap();
    assert!(
        !raw2.contains("x-opencode-session"),
        "unexpected session header for unmapped vendor:\n{raw2}"
    );
}

#[tokio::test]
async fn openai_tool_call_fragments_accumulate() {
    let (addr, _cap) = serve_sse(OPENAI_TOOLS).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;

    let call = events.iter().find_map(|e| match e {
        StreamEvent::Call(c) => Some(c.clone()),
        _ => None,
    });
    let call = call.expect("expected a tool call");
    assert_eq!(call.id, "call_1");
    assert_eq!(call.tool, "read");
    assert_eq!(
        call.arguments.get("path").and_then(|v| v.as_str()),
        Some("src/x.rs")
    );
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Finished {
            stop: ka_protocol::Stop::Done,
            ..
        })
    ));
}

#[tokio::test]
async fn openai_malformed_chunk_is_dropped_not_fatal() {
    let (addr, _cap) = serve_sse(OPENAI_MALFORMED_CHUNK).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "good after");
}

#[tokio::test]
async fn openai_truncated_stream_is_retryable_error() {
    let (addr, _cap) = serve_sse(OPENAI_TRUNCATED).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;

    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Thought(t) if t == "still planning"))
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Finished { .. })),
        "a cut stream must never report Finished: {events:?}"
    );
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("without"), "{message}"),
        other => panic!("expected retryable network failure, got {other:?}"),
    }
}

#[tokio::test]
async fn openai_truncated_tool_call_is_not_emitted() {
    let (addr, _cap) = serve_sse(OPENAI_TRUNCATED_TOOL).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;

    assert!(
        !events.iter().any(|e| matches!(e, StreamEvent::Call(_))),
        "truncated call must not reach the engine: {events:?}"
    );
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            ..
        })
    ));
}

// ---------------------------------------------------------------- anthropic

#[tokio::test]
async fn anthropic_basic_stream_blocks_and_usage() {
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "cache = \"control\"");
    let events = collect(&AnthropicMessages::new(), request(dialect, "sys prompt")).await;

    assert_eq!(
        events,
        vec![
            StreamEvent::Text("Hel".into()),
            StreamEvent::Text("lo".into()),
            StreamEvent::Finished {
                stop: ka_protocol::Stop::Done,
                usage: ka_protocol::Usage {
                    input: 25,
                    output: 2,
                    cache_read: 10,
                    cache_write: 5,
                    cost: 0.0,
                },
            },
        ]
    );

    let raw = captured.lock().clone().unwrap();
    assert!(raw.contains("x-api-key: k-test-token"), "{raw}");
    assert!(raw.contains("anthropic-version:"), "{raw}");
    assert!(raw.contains("/v1/messages"), "{raw}");
    assert!(
        raw.contains("cache_control"),
        "cache=control must add breakpoint:\n{raw}"
    );
    assert!(raw.contains("sys prompt"), "{raw}");
    assert!(
        raw.contains("\"max_tokens\":"),
        "anthropic requires max_tokens:\n{raw}"
    );
}

#[tokio::test]
async fn anthropic_tool_results_then_ster_merge_into_one_user_message() {
    use ka_dialect::speaker::{ToolCall, ToolResult};

    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let mut req = request(dialect, "sys");
    req.messages = vec![
        TurnMessage {
            role: TurnRole::User,
            content: "go".into(),
            thinking: None,
            reasoning_blocks: Vec::new(),
            calls: Vec::new(),
            results: Vec::new(),
            images: Vec::new(),
        },
        TurnMessage {
            role: TurnRole::Assistant,
            content: String::new(),
            thinking: None,
            reasoning_blocks: Vec::new(),
            calls: vec![ToolCall {
                id: "c1".into(),
                tool: "bash".into(),
                arguments: serde_json::json!({"command": "make"}),
            }],
            results: Vec::new(),
            images: Vec::new(),
        },
        TurnMessage {
            role: TurnRole::Tool,
            content: String::new(),
            thinking: None,
            reasoning_blocks: Vec::new(),
            calls: Vec::new(),
            results: vec![ToolResult {
                call_id: "c1".into(),
                content: "built".into(),
                is_error: false,
                images: Vec::new(),
            }],
            images: Vec::new(),
        },
        TurnMessage {
            role: TurnRole::User,
            content: "[operator, while you were working]\nuse metric units".into(),
            thinking: None,
            reasoning_blocks: Vec::new(),
            calls: Vec::new(),
            results: Vec::new(),
            images: Vec::new(),
        },
    ];
    let _ = collect(&AnthropicMessages::new(), req).await;

    let raw = captured.lock().clone().unwrap();
    let body_start = raw.find("\r\n\r\n").unwrap() + 4;
    let body: serde_json::Value = serde_json::from_str(raw[body_start..].trim_end()).unwrap();
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(
        messages.len(),
        3,
        "tool results + steer must merge into one user message: {messages:?}"
    );
    assert_eq!(messages[0]["content"], serde_json::json!("go"));
    assert_eq!(messages[1]["role"], "assistant");
    let last = &messages[2];
    assert_eq!(last["role"], "user");
    let blocks = last["content"].as_array().unwrap();
    assert_eq!(blocks.len(), 2, "{blocks:?}");
    assert_eq!(blocks[0]["type"], "tool_result");
    assert_eq!(blocks[0]["tool_use_id"], "c1");
    assert_eq!(blocks[1]["type"], "text");
    assert_eq!(
        blocks[1]["text"],
        "[operator, while you were working]\nuse metric units"
    );
}

#[tokio::test]
async fn anthropic_thinking_and_truncated_tool_args_repaired() {
    let (addr, _cap) = serve_sse(ANTHROPIC_THINKING_TOOL).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;

    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Thought(t) if t == "pondering"))
    );
    let call = events.iter().find_map(|e| match e {
        StreamEvent::Call(c) => Some(c.clone()),
        _ => None,
    });
    let call = call.expect("expected repaired tool call");
    assert_eq!(call.id, "toolu_1");
    assert_eq!(call.tool, "edit");
    // streamed args were truncated mid-string: {"path": "a.rs","old": "x"
    assert_eq!(
        call.arguments.get("path").and_then(|v| v.as_str()),
        Some("a.rs")
    );
    assert_eq!(
        call.arguments.get("old").and_then(|v| v.as_str()),
        Some("x")
    );
}

#[tokio::test]
async fn anthropic_length_stop_maps_to_length() {
    let body = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"output_tokens\":9}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (addr, _cap) = serve_sse(body).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Finished {
            stop: ka_protocol::Stop::Length,
            ..
        })
    ));
}

#[tokio::test]
async fn anthropic_truncated_stream_is_retryable_error() {
    let (addr, _cap) = serve_sse(ANTHROPIC_TRUNCATED).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;

    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Text(t) if t == "partial"))
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Finished { .. })),
        "a cut stream must never report Finished: {events:?}"
    );
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("without"), "{message}"),
        other => panic!("expected retryable network failure, got {other:?}"),
    }
}

// ---------------------------------------------------------------- responses

const RESPONSES_BASIC: &str = r#"
data: {"type":"response.created","response":{"id":"resp_1"}}

data: {"type":"response.output_item.added","item":{"type":"message","id":"msg_1"}}

data: {"type":"response.output_text.delta","delta":"Hel"}

data: {"type":"response.output_text.delta","delta":"lo ka"}

data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":12,"output_tokens":3,"input_tokens_details":{"cached_tokens":4}}}}

"#;

const RESPONSES_REASONING_AND_TOOL: &str = r#"
data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1"}}

data: {"type":"response.reasoning_summary_text.delta","delta":"pondering"}

data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"read","arguments":""}}

data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"pa"}

data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"th\": \"src/x.rs\"}"}

data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"read","arguments":"{\"path\": \"src/x.rs\"}"}}

data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":40,"output_tokens":18}}}

"#;

const RESPONSES_INCOMPLETE: &str = r#"
data: {"type":"response.output_text.delta","delta":"partial"}

data: {"type":"response.incomplete","response":{"status":"incomplete","usage":{"input_tokens":5,"output_tokens":7}}}

"#;

const RESPONSES_FAILED: &str = r#"
data: {"type":"response.failed","response":{"error":{"code":"invalid_prompt","message":"bad prompt"}}}

"#;

const RESPONSES_SERVER_ERROR: &str = r#"
data: {"type":"response.failed","response":{"error":{"code":"server_error","message":"model overloaded"}}}

"#;

const RESPONSES_TRUNCATED: &str = r#"
data: {"type":"response.output_text.delta","delta":"partial"}

data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"read","arguments":""}}

data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"path\":\"src/x.rs\"}"}

"#;

#[tokio::test]
async fn responses_basic_text_and_usage() {
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let events = collect(&OpenaiResponses::new(), request(dialect, "be brief")).await;

    assert_eq!(
        events,
        vec![
            StreamEvent::Text("Hel".into()),
            StreamEvent::Text("lo ka".into()),
            StreamEvent::Finished {
                stop: ka_protocol::Stop::Done,
                // input excludes the cached 4 (billed separately)
                usage: ka_protocol::Usage {
                    input: 8,
                    output: 3,
                    cache_read: 4,
                    cache_write: 0,
                    cost: 0.0,
                },
            },
        ]
    );

    let raw = captured.lock().clone().unwrap();
    assert!(
        raw.contains("authorization: Bearer k-test-token"),
        "auth header missing:\n{raw}"
    );
    assert!(raw.contains("/v1/responses"), "endpoint:\n{raw}");
    assert!(
        raw.contains("\"instructions\":\"be brief\""),
        "system prompt rides instructions:\n{raw}"
    );
    assert!(raw.contains("\"store\":false"), "{raw}");
    // serde_json serializes keys alphabetically: assert per-item, not order
    assert!(raw.contains("\"input\":["), "input array:\n{raw}");
    assert!(raw.contains("\"type\":\"message\""), "{raw}");
    assert!(raw.contains("\"role\":\"user\""), "{raw}");
    assert!(raw.contains("\"content\":\"hi\""), "{raw}");
}

#[tokio::test]
async fn responses_reasoning_streams_and_tool_accumulates() {
    let (addr, captured) = serve_sse(RESPONSES_REASONING_AND_TOOL).await;
    // the Responses wire gates effort on the dialect publishing its
    // levels (mirroring the o-series seed rows)
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "efforts = [\"low\", \"medium\", \"high\"]\n",
    );
    let mut req = request(dialect, "");
    req.effort = Some("medium".to_string());
    let events = collect(&OpenaiResponses::new(), req).await;

    let thought: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Thought(t) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(thought, "pondering");

    let call = events.iter().find_map(|e| match e {
        StreamEvent::Call(c) => Some(c.clone()),
        _ => None,
    });
    let call = call.expect("expected a tool call");
    assert_eq!(call.id, "call_9");
    assert_eq!(call.tool, "read");
    assert_eq!(
        call.arguments.get("path").and_then(|v| v.as_str()),
        Some("src/x.rs")
    );

    let raw = captured.lock().clone().unwrap();
    assert!(
        raw.contains("\"reasoning\":{\"effort\":\"medium\"}"),
        "effort rides reasoning.effort:\n{raw}"
    );
}

#[tokio::test]
async fn responses_incomplete_maps_to_length() {
    let (addr, _cap) = serve_sse(RESPONSES_INCOMPLETE).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Finished {
            stop: ka_protocol::Stop::Length,
            ..
        })
    ));
}

#[tokio::test]
async fn responses_failed_event_is_an_error() {
    let (addr, _cap) = serve_sse(RESPONSES_FAILED).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Protocol,
            ..
        })
    ));
}

#[tokio::test]
async fn responses_truncated_stream_is_retryable_error() {
    let (addr, _cap) = serve_sse(RESPONSES_TRUNCATED).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;

    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Text(t) if t == "partial"))
    );
    assert!(
        !events.iter().any(|e| matches!(e, StreamEvent::Call(_))),
        "truncated call must not reach the engine: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Finished { .. })),
        "a cut stream must never report Finished: {events:?}"
    );
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("without"), "{message}"),
        other => panic!("expected retryable network failure, got {other:?}"),
    }
}

// ------------------------------------------------------- structured output

fn request_with_schema(mut req: SpeakRequest, schema: serde_json::Value) -> SpeakRequest {
    req.schema = Some(schema);
    req
}

fn answer_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": { "answer": { "type": "integer" } },
        "required": ["answer"],
        "additionalProperties": false
    })
}

#[tokio::test]
async fn openai_structured_output_attaches_response_format() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let req = request_with_schema(request(dialect, ""), answer_schema());
    let events = collect(&OpenaiChat::new(), req).await;
    assert!(events.iter().any(|e| matches!(e, StreamEvent::Text(_))));

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let rf = &body["response_format"];
    assert_eq!(rf["type"], "json_schema");
    assert_eq!(rf["json_schema"]["name"], "output");
    assert_eq!(rf["json_schema"]["strict"], true);
    assert_eq!(rf["json_schema"]["schema"]["type"], "object");
}

#[tokio::test]
async fn responses_structured_output_attaches_text_format() {
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let req = request_with_schema(request(dialect, ""), answer_schema());
    let events = collect(&OpenaiResponses::new(), req).await;
    assert!(events.iter().any(|e| matches!(e, StreamEvent::Text(_))));

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let fmt = &body["text"]["format"];
    assert_eq!(fmt["type"], "json_schema");
    assert_eq!(fmt["name"], "output");
    assert_eq!(fmt["strict"], true);
    assert_eq!(fmt["schema"]["properties"]["answer"]["type"], "integer");
}

const ANTHROPIC_STRUCTURED: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":20}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_s","name":"structured_output","input":{}}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"answer\":"}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"42}"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":8}}

data: {"type":"message_stop"}

"#;

#[tokio::test]
async fn anthropic_structured_output_forces_tool_and_parses_args_as_reply() {
    let (addr, captured) = serve_sse(ANTHROPIC_STRUCTURED).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let req = request_with_schema(request(dialect, ""), answer_schema());
    let events = collect(&AnthropicMessages::new(), req).await;

    // the forced tool's arguments ARE the reply text
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text, r#"{"answer":42}"#);
    assert!(
        !events.iter().any(|e| matches!(e, StreamEvent::Call(_))),
        "structured_output must not surface as a tool call"
    );

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let tools = body["tools"].as_array().unwrap();
    let forced = tools
        .iter()
        .find(|t| t["name"] == "structured_output")
        .expect("structured_output tool attached");
    assert_eq!(forced["input_schema"]["type"], "object");
    assert_eq!(
        body["tool_choice"],
        serde_json::json!({ "type": "tool", "name": "structured_output" })
    );
}

const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUg==";

fn image_request(dialect: Dialect) -> SpeakRequest {
    let mut req = request(dialect, "look");
    req.messages[0].images = vec![ka_dialect::ImagePart {
        data: PNG_B64.into(),
        media_type: "image/png".into(),
    }];
    req
}

#[tokio::test]
async fn openai_image_uses_data_url_part() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "input = [\"text\", \"image\"]");
    let events = collect(&OpenaiChat::new(), image_request(dialect)).await;
    assert!(events.iter().any(|e| matches!(e, StreamEvent::Text(_))));

    let raw = captured.lock().clone().unwrap();
    assert!(raw.contains("image_url"), "{raw}");
    assert!(
        raw.contains(&format!("data:image/png;base64,{PNG_B64}")),
        "{raw}"
    );
    assert!(raw.contains("\"type\":\"text\""), "{raw}");
}

#[tokio::test]
async fn openai_image_without_vision_is_rejected() {
    let (addr, _cap) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "input = [\"text\"]");
    let err = collect(&OpenaiChat::new(), image_request(dialect)).await;
    assert!(matches!(
        err.last(),
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Unsupported,
            ..
        })
    ));
}

const ANTHROPIC_VISION_OK: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"seen"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

data: {"type":"message_stop"}

"#;

#[tokio::test]
async fn anthropic_image_uses_base64_block() {
    let (addr, captured) = serve_sse(ANTHROPIC_VISION_OK).await;
    let dialect = dialect_for("anthropic_messages", addr, "input = [\"text\", \"image\"]");
    let events = collect(&AnthropicMessages::new(), image_request(dialect)).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Text(t) if t == "seen"))
    );

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let content = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "image");
    assert_eq!(content[0]["source"]["type"], "base64");
    assert_eq!(content[0]["source"]["media_type"], "image/png");
    assert_eq!(content[0]["source"]["data"], PNG_B64);
    assert_eq!(content[1]["type"], "text");
}

#[tokio::test]
async fn responses_image_uses_input_image() {
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for("openai_responses", addr, "input = [\"text\", \"image\"]");
    let events = collect(&OpenaiResponses::new(), image_request(dialect)).await;
    assert!(events.iter().any(|e| matches!(e, StreamEvent::Text(_))));

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let content = body["input"][0]["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "input_text");
    assert_eq!(content[1]["type"], "input_image");
    assert_eq!(
        content[1]["image_url"],
        format!("data:image/png;base64,{PNG_B64}")
    );
}

// ------------------------------------------------ native server search

fn tools_request(dialect: Dialect) -> SpeakRequest {
    let mut req = request(dialect, "");
    req.native_search = true;
    req.tools = vec![
        ka_dialect::speaker::ToolSpec {
            name: "web_search".into(),
            description: "ka-side search".into(),
            parameters: serde_json::json!({"type": "object"}),
        },
        ka_dialect::speaker::ToolSpec {
            name: "read".into(),
            description: "read files".into(),
            parameters: serde_json::json!({"type": "object"}),
        },
    ];
    req
}

const ANTHROPIC_SERVER_SEARCH: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":20}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Searching…"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"srvtool_1","name":"web_search","input":{}}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"rust async\"}"}}

data: {"type":"content_block_stop","index":1}

data: {"type":"content_block_start","index":2,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtool_1","content":[{"type":"web_search_result","title":"Async in Rust","url":"https://rust-lang.org/async"},{"type":"web_search_result","title":"Tokio docs","url":"https://tokio.rs"}]}}

data: {"type":"content_block_stop","index":2}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9}}

data: {"type":"message_stop"}

"#;

#[tokio::test]
async fn anthropic_native_search_swaps_the_tool_and_surfaces_sources() {
    let (addr, captured) = serve_sse(ANTHROPIC_SERVER_SEARCH).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".flags]\nserver_search = true\n",
    );
    let events = collect(&AnthropicMessages::new(), tools_request(dialect)).await;

    // the query the model asked + the provider's sources land as text
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert!(text.contains("[web_search: rust async]"), "{text}");
    assert!(
        text.contains("Async in Rust — https://rust-lang.org/async"),
        "{text}"
    );
    assert!(text.contains("Tokio docs — https://tokio.rs"), "{text}");
    // the provider-executed search is never surfaced as a ka tool call
    assert!(
        !events.iter().any(|e| matches!(e, StreamEvent::Call(_))),
        "{events:?}"
    );

    // request side: the client web_search hand is REPLACED by the
    // server tool; other tools ride along untouched
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let tools = body["tools"].as_array().unwrap();
    assert!(
        !tools.iter().any(
            |t| t.get("name").and_then(|n| n.as_str()) == Some("web_search")
                && t.get("input_schema").is_some()
        ),
        "client web_search hand must drop: {tools:?}"
    );
    let server_tool = tools
        .iter()
        .find(|t| t["type"] == "web_search_20250305")
        .expect("server tool injected");
    assert_eq!(server_tool["name"], "web_search");
    assert!(
        tools.iter().any(|t| t["name"] == "read"),
        "unrelated tools ride along: {tools:?}"
    );
}

const RESPONSES_SERVER_SEARCH: &str = r#"
data: {"type":"response.output_item.added","item":{"type":"web_search_call","id":"ws_1","action":{"type":"search","query":{"text":"rust async"}}}}

data: {"type":"response.output_text.delta","delta":"Here is what"}

data: {"type":"response.output_text.delta","delta":" I found."}

data: {"type":"response.completed","usage":{"input_tokens":15,"output_tokens":6}}

"#;

#[tokio::test]
async fn responses_native_search_injects_tool_and_notes_the_query() {
    let (addr, captured) = serve_sse(RESPONSES_SERVER_SEARCH).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "[dialects.\"test/m\".flags]\nserver_search = true\n",
    );
    let events = collect(&OpenaiResponses::new(), tools_request(dialect)).await;

    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert!(text.contains("[web_search: rust async]"), "{text}");
    assert!(text.contains("I found."), "{text}");

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let tools = body["tools"].as_array().unwrap();
    assert!(
        !tools
            .iter()
            .any(|t| t["type"] == "function" && t["name"] == "web_search"),
        "client web_search hand must drop: {tools:?}"
    );
    assert!(
        tools.iter().any(|t| t["type"] == "web_search"),
        "server web_search tool injected: {tools:?}"
    );
    assert!(
        tools
            .iter()
            .any(|t| t["type"] == "function" && t["name"] == "read"),
        "unrelated tools ride along: {tools:?}"
    );
}

#[tokio::test]
async fn chat_wire_refuses_server_search_instructively() {
    let (addr, _cap) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "[dialects.\"test/m\".flags]\nserver_search = true\n",
    );
    let events = collect(&OpenaiChat::new(), tools_request(dialect)).await;
    match events.last() {
        Some(StreamEvent::Failed { message, .. }) => assert!(
            message.contains("server_search is not supported on the openai_chat wire"),
            "{message}"
        ),
        other => panic!("expected instructive failure, got {other:?}"),
    }
}

// ------------------------------------------------- audit-fix fixtures

/// Serve one canned SSE response that writes headers then stalls before
/// the first stream chunk — the first-byte-timeout shape (headers arrive,
/// prefill never produces output). Only the wire's own `POST` consumes it:
/// stray connections — port probers on the host reach a fresh loopback
/// listener with bare `GET /` requests — are answered `404` and skipped.
async fn serve_headers_then_stall() -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                let read =
                    tokio::time::timeout(std::time::Duration::from_secs(10), sock.read(&mut tmp))
                        .await;
                let Ok(Ok(n)) = read else {
                    break;
                };
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if request_complete(&buf) {
                    break;
                }
            }
            if !buf.starts_with(b"POST ") {
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = sock.shutdown().await;
                continue;
            }
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            sock.write_all(headers.as_bytes()).await.unwrap();
            sock.flush().await.unwrap();
            // stall long past both deadlines under test
            tokio::time::sleep(std::time::Duration::from_secs(120)).await;
            sock.write_all(b"data: {}\n\n").await.ok();
            sock.shutdown().await.ok();
            return;
        }
    });
    addr
}

/// Stray connections never consume the stall fixture: a port prober's
/// `GET /` is answered `404` and a connection closed without a word is
/// dropped — the wire's own POST still gets headers, then silence.
#[tokio::test]
async fn headers_then_stall_skips_stray_connections() {
    let addr = serve_headers_then_stall().await;
    // a port prober's probe
    let mut probe = tokio::net::TcpStream::connect(addr).await.unwrap();
    probe
        .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        .await
        .unwrap();
    let mut probe_response = Vec::new();
    let _ = probe.read_to_end(&mut probe_response).await;
    let probe_response = String::from_utf8_lossy(&probe_response).into_owned();
    assert!(
        probe_response.starts_with("HTTP/1.1 404"),
        "{probe_response}"
    );
    // a connection closed without a word
    drop(tokio::net::TcpStream::connect(addr).await.unwrap());
    // the wire's own request still gets the headers, then the stall
    let dialect = dialect_for("openai_chat", addr, "first_byte_timeout_ms = 200\n");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(
            message.contains("headers arrived, stream stalled"),
            "the wire's own request must reach the stalled stream: {message}"
        ),
        other => panic!("expected first-byte timeout, got {other:?}"),
    }
}

const ANTHROPIC_OVERLOADED_ERROR: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}

data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}

"#;

const ANTHROPIC_INVALID_REQUEST_ERROR: &str = r#"
data: {"type":"error","error":{"type":"invalid_request_error","message":"max_tokens is required"}}

"#;

#[tokio::test]
async fn anthropic_overloaded_error_event_is_retryable() {
    let (addr, _cap) = serve_sse(ANTHROPIC_OVERLOADED_ERROR).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("Overloaded"), "{message}"),
        other => panic!("expected retryable network failure, got {other:?}"),
    }

    let (addr, _cap) = serve_sse(ANTHROPIC_INVALID_REQUEST_ERROR).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Protocol,
            retryable: false,
            ..
        }) => {}
        other => panic!("expected non-retryable protocol failure, got {other:?}"),
    }
}

#[tokio::test]
async fn responses_server_error_failed_event_is_retryable() {
    let (addr, _cap) = serve_sse(RESPONSES_SERVER_ERROR).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("overloaded"), "{message}"),
        other => panic!("expected retryable network failure, got {other:?}"),
    }
}

const ANTHROPIC_ABSURD_INDEX: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}

data: {"type":"content_block_start","index":2000000000,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"fine"}}

data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}

data: {"type":"message_stop"}

"#;

const OPENAI_ABSURD_INDEX: &str = r#"
data: {"choices":[{"delta":{"tool_calls":[{"index":2000000000,"id":"call_evil","function":{"name":"rm","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{"content":"fine"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#;

#[tokio::test]
async fn absurd_index_frame_is_ignored() {
    let (addr, _cap) = serve_sse(ANTHROPIC_ABSURD_INDEX).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Text(t) if t == "fine"))
    );
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));

    let (addr, _cap) = serve_sse(OPENAI_ABSURD_INDEX).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;
    assert!(
        !events.iter().any(|e| matches!(e, StreamEvent::Call(_))),
        "huge-index fragment must not materialize a call: {events:?}"
    );
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
}

#[tokio::test]
async fn openai_replays_reasoning_when_flag_set() {
    use ka_dialect::speaker::ToolCall;

    let assistant_turn = || TurnMessage {
        role: TurnRole::Assistant,
        content: "did the thing".into(),
        thinking: Some("step-by-step plan".into()),
        reasoning_blocks: Vec::new(),
        calls: vec![ToolCall {
            id: "c1".into(),
            tool: "bash".into(),
            arguments: serde_json::json!({"command": "make"}),
        }],
        results: Vec::new(),
        images: Vec::new(),
    };

    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "[dialects.\"test/m\".flags]\nreplay_reasoning = true\n",
    );
    let mut req = request(dialect, "");
    req.messages.push(assistant_turn());
    let _ = collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    assert!(
        raw.contains("\"reasoning_content\":\"step-by-step plan\""),
        "flag on must replay thinking as reasoning_content:\n{raw}"
    );

    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let mut req = request(dialect, "");
    req.messages.push(assistant_turn());
    let _ = collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    assert!(
        !raw.contains("reasoning_content"),
        "flag off must omit reasoning_content:\n{raw}"
    );
}

#[tokio::test]
async fn anthropic_image_only_turn_omits_empty_text_block() {
    let (addr, captured) = serve_sse(ANTHROPIC_VISION_OK).await;
    let dialect = dialect_for("anthropic_messages", addr, "input = [\"text\", \"image\"]");
    let mut req = request(dialect, "look");
    req.messages[0].content = String::new();
    req.messages[0].images = vec![ka_dialect::ImagePart {
        data: PNG_B64.into(),
        media_type: "image/png".into(),
    }];
    let _ = collect(&AnthropicMessages::new(), req).await;

    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let content = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(
        content.len(),
        1,
        "empty caption must not produce a text block: {content:?}"
    );
    assert_eq!(content[0]["type"], "image");
}

const OPENAI_TRAILING_USAGE: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}";

#[tokio::test]
async fn openai_trailing_usage_frame_counts() {
    let (addr, _cap) = serve_sse(OPENAI_TRAILING_USAGE).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Finished { usage, .. }) => {
            assert_eq!(usage.input, 10);
            assert_eq!(usage.output, 2);
        }
        other => panic!("expected Finished with usage, got {other:?}"),
    }
}

#[tokio::test]
async fn first_byte_timeout_fires_before_idle() {
    for wire in ["openai_chat", "anthropic_messages", "openai_responses"] {
        let addr = serve_headers_then_stall().await;
        let dialect = dialect_for(wire, addr, "first_byte_timeout_ms = 200\n");
        let events = match wire {
            "openai_chat" => collect(&OpenaiChat::new(), request(dialect, "")).await,
            "anthropic_messages" => collect(&AnthropicMessages::new(), request(dialect, "")).await,
            _ => collect(&OpenaiResponses::new(), request(dialect, "")).await,
        };
        match events.last() {
            Some(StreamEvent::Failed {
                class: ka_protocol::ErrorClass::Network,
                retryable: true,
                message,
            }) => assert!(
                message.contains("first byte"),
                "{wire} must name the first-byte deadline: {message}"
            ),
            other => panic!("{wire}: expected first-byte timeout, got {other:?}"),
        }
    }
}

const RESPONSES_PARALLEL_NO_CALL_ID: &str = r#"
data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","name":"read","arguments":""}}

data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_2","name":"bash","arguments":""}}

data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":2}}}

"#;

#[tokio::test]
async fn responses_parallel_calls_without_call_id_both_emit() {
    let (addr, _cap) = serve_sse(RESPONSES_PARALLEL_NO_CALL_ID).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    let calls: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Call(c) => Some(c.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 2, "both id-only calls must emit: {calls:?}");
    assert_eq!(calls[0].id, "fc_1");
    assert_eq!(calls[0].tool, "read");
    assert_eq!(calls[1].id, "fc_2");
    assert_eq!(calls[1].tool, "bash");
}

const ANTHROPIC_TOOL_INPUT_AT_START: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":5}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_9","name":"edit","input":{"path":"src/a.rs"}}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":4}}

data: {"type":"message_stop"}

"#;

#[tokio::test]
async fn tool_use_input_at_start_used_when_no_deltas() {
    let (addr, _cap) = serve_sse(ANTHROPIC_TOOL_INPUT_AT_START).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    let call = events.iter().find_map(|e| match e {
        StreamEvent::Call(c) => Some(c.clone()),
        _ => None,
    });
    let call = call.expect("expected a tool call");
    assert_eq!(call.id, "toolu_9");
    assert_eq!(call.tool, "edit");
    assert_eq!(
        call.arguments.get("path").and_then(|v| v.as_str()),
        Some("src/a.rs")
    );
}

// ------------------------------------------------- lote 11 fixtures

const ANY_SSE: &str = r#"
data: {"choices":[{"delta":{"content":"ok"}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#;

const ANTHROPIC_ANY_SSE: &str = r#"
event: message_start
data: {"type":"message_start","message":{"usage":{"input_tokens":3}}}

event: message_stop
data: {"type":"message_stop"}

"#;

/// MODEL-01: `auth = "passport"` + a token rides `Authorization: Bearer`
/// plus the OAuth beta header on the anthropic wire — never `x-api-key`
/// (an OAuth access token sent as x-api-key is rejected by the endpoint).
#[tokio::test]
async fn anthropic_passport_auth_sends_bearer_and_oauth_beta_header() {
    let (addr, captured) = serve_sse(ANTHROPIC_ANY_SSE).await;
    let dialect = dialect_for("anthropic_messages", addr, "auth = \"passport\"\n");
    let req = request(dialect, "");
    collect(&AnthropicMessages::new(), req).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        raw.contains("authorization: Bearer k-test-token"),
        "OAuth bearer header required: {raw}"
    );
    assert!(
        raw.contains("anthropic-beta: oauth-2025-04-20"),
        "OAuth beta header required: {raw}"
    );
    assert!(
        !raw.contains("x-api-key"),
        "no env-key header on passport rows: {raw}"
    );
}

/// The same wire WITHOUT `auth = "passport"` keeps the classic
/// `x-api-key` shape and no beta header.
#[tokio::test]
async fn anthropic_env_key_auth_stays_x_api_key() {
    let (addr, captured) = serve_sse(ANTHROPIC_ANY_SSE).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    collect(&AnthropicMessages::new(), request(dialect, "")).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        raw.contains("x-api-key: k-test-token"),
        "env-key shape: {raw}"
    );
    assert!(
        !raw.contains("anthropic-beta"),
        "no OAuth beta on env-key rows: {raw}"
    );
}

/// MODEL-03: `service_tier` rides the request body only when the
/// request carries it — on all three wires.
#[tokio::test]
async fn service_tier_rides_chat_body_when_set() {
    let (addr, captured) = serve_sse(ANY_SSE).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let mut req = request(dialect, "");
    req.service_tier = Some("flex".to_string());
    collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        raw.contains("\"service_tier\":\"flex\""),
        "tier in body: {raw}"
    );
}

#[tokio::test]
async fn service_tier_absent_from_chat_body_when_unset() {
    let (addr, captured) = serve_sse(ANY_SSE).await;
    let dialect = dialect_for("openai_chat", addr, "");
    collect(&OpenaiChat::new(), request(dialect, "")).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        !raw.contains("service_tier"),
        "unset tier must not appear: {raw}"
    );
}

#[tokio::test]
async fn service_tier_rides_anthropic_body_when_set() {
    let (addr, captured) = serve_sse(ANTHROPIC_ANY_SSE).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let mut req = request(dialect, "");
    req.service_tier = Some("standard".to_string());
    collect(&AnthropicMessages::new(), req).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        raw.contains("\"service_tier\":\"standard\""),
        "tier in body: {raw}"
    );
}

#[tokio::test]
async fn service_tier_rides_responses_body_when_set() {
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let mut req = request(dialect, "");
    req.service_tier = Some("flex".to_string());
    collect(&OpenaiResponses::new(), req).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        raw.contains("\"service_tier\":\"flex\""),
        "tier in body: {raw}"
    );
}

// ------------------------------------------------------------ refusals

/// Anthropic: a turn the safety classifier stops carries
/// `stop_reason: "refusal"` on `message_delta`, after its text deltas.
const ANTHROPIC_REFUSAL: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":341,"output_tokens":1}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"I'm"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null},"usage":{"output_tokens":15}}

data: {"type":"message_stop"}

"#;

/// A gateway that forwards neither `response.refusal.*` event: the
/// refusal lives only in the completed response's output.
const RESPONSES_REFUSAL_FINAL_ONLY: &str = r#"
data: {"type":"response.created","response":{"id":"resp_2","status":"in_progress"}}

data: {"type":"response.completed","response":{"id":"resp_2","status":"completed","output":[{"type":"message","id":"msg_2","role":"assistant","content":[{"type":"refusal","refusal":"I can't help with that."}]}],"usage":{"input_tokens":20,"output_tokens":7}}}

"#;

const OPENAI_CHAT_CONTENT_FILTER: &str = r#"
data: {"choices":[{"delta":{"role":"assistant","content":"I'"}}]}

data: {"choices":[{"delta":{},"finish_reason":"content_filter"}]}

data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}

data: [DONE]

"#;

const OPENAI_CHAT_REFUSAL_DELTA: &str = r#"
data: {"choices":[{"delta":{"refusal":"I can"}}]}

data: {"choices":[{"delta":{"refusal":"'t help with that."}}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]

"#;

const RESPONSES_REFUSAL: &str = r#"
data: {"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}

data: {"type":"response.refusal.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"I can"}

data: {"type":"response.refusal.done","item_id":"msg_1","output_index":0,"content_index":0,"refusal":"I can't help with that."}

"#;

/// A safety refusal is a non-retryable protocol failure on every wire:
/// the text that streamed before it still arrives, and the stream never
/// reports a clean `Finished`.
#[tokio::test]
async fn refusal_streams_fail_non_retryable_on_every_wire() {
    fn assert_refused(events: &[StreamEvent]) {
        match events.last() {
            Some(StreamEvent::Failed {
                class: ka_protocol::ErrorClass::Protocol,
                retryable: false,
                message,
            }) => assert!(message.contains("safety classifier refused"), "{message}"),
            other => panic!("expected a non-retryable refusal, got {other:?}"),
        }
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, StreamEvent::Finished { .. })),
            "a refusal never finishes cleanly: {events:?}"
        );
    }
    let (addr, _cap) = serve_sse(ANTHROPIC_REFUSAL).await;
    let events = collect(
        &AnthropicMessages::new(),
        request(dialect_for("anthropic_messages", addr, ""), ""),
    )
    .await;
    assert!(
        matches!(events.first(), Some(StreamEvent::Text(_))),
        "text before the refusal still streams: {events:?}"
    );
    assert_refused(&events);

    let (addr, _cap) = serve_sse(OPENAI_CHAT_CONTENT_FILTER).await;
    let events = collect(
        &OpenaiChat::new(),
        request(dialect_for("openai_chat", addr, ""), ""),
    )
    .await;
    assert_refused(&events);

    let (addr, _cap) = serve_sse(OPENAI_CHAT_REFUSAL_DELTA).await;
    let events = collect(
        &OpenaiChat::new(),
        request(dialect_for("openai_chat", addr, ""), ""),
    )
    .await;
    assert_refused(&events);

    let (addr, _cap) = serve_sse(RESPONSES_REFUSAL).await;
    let events = collect(
        &OpenaiResponses::new(),
        request(dialect_for("openai_responses", addr, ""), ""),
    )
    .await;
    assert_refused(&events);

    let (addr, _cap) = serve_sse(RESPONSES_REFUSAL_FINAL_ONLY).await;
    let events = collect(
        &OpenaiResponses::new(),
        request(dialect_for("openai_responses", addr, ""), ""),
    )
    .await;
    assert_refused(&events);
}

#[tokio::test]
async fn strict_tools_flag_emits_strict_on_openai_wires_only() {
    let make_req = |dialect: Dialect, native_search: bool| {
        let mut req = request(dialect, "");
        req.native_search = native_search;
        req.tools = vec![ka_dialect::speaker::ToolSpec {
            name: "edit".into(),
            description: "edit file".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"],
                "additionalProperties": false
            }),
        }];
        req
    };

    // openai_chat with strict_tools = true emits function.strict = true
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "[dialects.\"test/m\".flags]\nstrict_tools = true\n",
    );
    let _ = collect(&OpenaiChat::new(), make_req(dialect, false)).await;
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert_eq!(body["tools"][0]["function"]["strict"], true);

    // openai_chat default (strict_tools = false) omits strict
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let _ = collect(&OpenaiChat::new(), make_req(dialect, false)).await;
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert!(body["tools"][0]["function"].get("strict").is_none());

    // openai_responses with strict_tools = true emits strict = true on function tools,
    // and leaves server web_search untouched
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "[dialects.\"test/m\".flags]\nstrict_tools = true\nserver_search = true\n",
    );
    let _ = collect(&OpenaiResponses::new(), make_req(dialect, true)).await;
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let tools = body["tools"].as_array().unwrap();
    let func_tool = tools
        .iter()
        .find(|t| t["type"] == "function" && t["name"] == "edit")
        .expect("edit function tool");
    assert_eq!(func_tool["strict"], true);
    let search_tool = tools
        .iter()
        .find(|t| t["type"] == "web_search")
        .expect("server web_search tool");
    assert!(search_tool.get("strict").is_none());

    // anthropic_messages omits strict even when strict_tools = true
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".flags]\nstrict_tools = true\n",
    );
    let _ = collect(&AnthropicMessages::new(), make_req(dialect, false)).await;
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    assert!(body["tools"][0].get("strict").is_none());
}

// ------------------------------------------------ strict schema validity

/// REAL built-in tool parameter schemas, copied verbatim from
/// ka-engine hands (read.rs, write.rs, bash.rs, glob.rs, grep.rs,
/// map.rs, edit.rs). ka-dialect sits below ka-engine, so the specs
/// ride as fixtures here; the edit entries cover all three
/// ToolDialect variants. Strict-mode normalization must turn every
/// one of these into an OpenAI strict-valid schema.
fn real_builtin_tool_specs() -> Vec<ka_dialect::speaker::ToolSpec> {
    fn spec(
        name: &str,
        description: &str,
        parameters: serde_json::Value,
    ) -> ka_dialect::speaker::ToolSpec {
        ka_dialect::speaker::ToolSpec {
            name: name.to_string(),
            description: description.to_string(),
            parameters,
        }
    }
    vec![
        spec(
            "read",
            "Read a file.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "offset": { "type": "integer" },
                    "limit": { "type": "integer" },
                    "hashes": { "type": "boolean" },
                    "outline": { "type": "boolean" },
                    "symbol": { "type": "string" },
                    "archive_entry": { "type": "string" }
                },
                "required": ["path"]
            }),
        ),
        spec(
            "bash",
            "Run a shell command.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" },
                    "description": { "type": "string" },
                    "timeout_ms": { "type": "integer" },
                    "cwd": { "type": "string" },
                    "raw": { "type": "boolean" }
                },
                "required": ["command"]
            }),
        ),
        spec(
            "write",
            "Create or overwrite a file.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        ),
        spec(
            "glob",
            "Find files by glob pattern.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string" }
                },
                "required": ["pattern"]
            }),
        ),
        spec(
            "grep",
            "Search file contents.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string" },
                    "path": { "type": "string" },
                    "glob": { "type": "string" }
                },
                "required": ["pattern"]
            }),
        ),
        spec(
            "code_map",
            "Structural code map.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "symbol": { "type": "string" },
                    "max_files": { "type": "integer" },
                    "max_lines": { "type": "integer" }
                }
            }),
        ),
        spec(
            "edit (native)",
            "Edit files, native dialect.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old": { "type": "string" },
                    "new": { "type": "string" },
                    "replace_all": { "type": "boolean" },
                    "ops": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "op": { "type": "string", "enum": ["replace", "insert_after", "delete"] },
                                "start": { "type": "string" },
                                "end": { "type": "string" },
                                "after": { "type": "string" },
                                "content": { "type": "string" }
                            },
                            "required": ["op"]
                        }
                    },
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string" },
                                "old": { "type": "string" },
                                "new": { "type": "string" },
                                "replace_all": { "type": "boolean" },
                                "ops": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "op": { "type": "string", "enum": ["replace", "insert_after", "delete"] },
                                            "start": { "type": "string" },
                                            "end": { "type": "string" },
                                            "after": { "type": "string" },
                                            "content": { "type": "string" }
                                        },
                                        "required": ["op"]
                                    }
                                }
                            },
                            "required": ["path"]
                        }
                    }
                }
            }),
        ),
        spec(
            "edit (claude)",
            "Edit a file by exact replacement.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "file_path": { "type": "string" },
                    "old_string": { "type": "string" },
                    "new_string": { "type": "string" },
                    "replace_all": { "type": "boolean" }
                },
                "required": ["file_path", "old_string", "new_string"],
                "additionalProperties": false
            }),
        ),
        spec(
            "edit (codex)",
            "Edit files via patch.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "patch": { "type": "string" },
                    "path": { "type": "string" },
                    "old": { "type": "string" },
                    "new": { "type": "string" },
                    "replace_all": { "type": "boolean" }
                }
            }),
        ),
        // delegate / debug: the hands whose OPTIONAL enum properties
        // (delegate.agent, debug.mode) historically broke strict
        // normalization — mirrors of the real hand schemas
        // (delegate.rs `def()`, debug.rs `def()`).
        spec(
            "delegate",
            "Run a subagent.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "enum": ["quick", "deep"],
                        "description": "Which agent to run (required unless `tasks` is given)"
                    },
                    "task": { "type": "string" },
                    "background": { "type": "boolean" },
                    "tasks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent": {
                                    "type": "string",
                                    "enum": ["quick", "deep"],
                                    "description": "Which agent to run"
                                },
                                "task": { "type": "string" }
                            },
                            "required": ["agent", "task"]
                        },
                        "description": "Fan out: run several agents concurrently (max 4 at a time). Mutually exclusive with agent+task."
                    }
                },
                "required": []
            }),
        ),
        spec(
            "debug",
            "Drive the debugger.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["start", "probe", "break", "breaks", "clear", "continue", "next",
                                 "step_in", "step_out", "pause", "threads", "stack", "vars",
                                 "eval", "output", "sessions", "disconnect"]
                    },
                    "adapter": { "type": "string" },
                    "mode": { "type": "string", "enum": ["launch", "attach"], "description": "start (default launch)" },
                    "args": { "type": "array", "items": { "type": "string" } },
                    "breaks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file": { "type": "string" },
                                "lines": { "type": "array", "items": { "type": "integer" } }
                            },
                            "required": ["file", "lines"]
                        }
                    }
                },
                "required": ["action"]
            }),
        ),
    ]
}

/// Recursively assert OpenAI strict-mode validity against the ORIGINAL
/// (pre-normalization) schema: every object schema has
/// `additionalProperties: false`, `required` covers every property, and
/// every property that was optional in the original is nullable.
fn assert_strict_valid(schema: &serde_json::Value, original: &serde_json::Value, where_: &str) {
    let props = schema.get("properties");
    let is_object =
        schema.get("type").and_then(|v| v.as_str()) == Some("object") || props.is_some();
    if is_object {
        assert_eq!(
            schema.get("additionalProperties"),
            Some(&serde_json::json!(false)),
            "{where_}: object missing additionalProperties:false"
        );
        let props = props.and_then(|v| v.as_object()).expect("properties");
        let required = schema
            .get("required")
            .and_then(|v| v.as_array())
            .expect("required array");
        let orig_required: Vec<&str> = original
            .get("required")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|r| r.as_str()).collect())
            .unwrap_or_default();
        for (name, def) in props {
            assert!(
                required.iter().any(|r| r.as_str() == Some(name.as_str())),
                "{where_}: property {name} not in required"
            );
            let was_optional = !orig_required.contains(&name.as_str());
            let nullable = match def.get("type") {
                Some(serde_json::Value::String(t)) => t == "null",
                Some(serde_json::Value::Array(types)) => {
                    types.iter().any(|t| t.as_str() == Some("null"))
                }
                _ => def
                    .get("anyOf")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .any(|b| b.get("type").and_then(|t| t.as_str()) == Some("null"))
                    })
                    .unwrap_or(false),
            };
            assert!(
                !was_optional || nullable,
                "{where_}: optional property {name} must be nullable in strict mode"
            );
            // Arrays must carry `items` — strict mode fails closed on
            // itemless arrays, so a normalized schema never has one.
            let is_array = match def.get("type") {
                Some(serde_json::Value::String(t)) => t == "array",
                Some(serde_json::Value::Array(types)) => {
                    types.iter().any(|t| t.as_str() == Some("array"))
                }
                _ => false,
            };
            assert!(
                !is_array || def.get("items").is_some(),
                "{where_}: array property {name} missing items in strict mode"
            );
            // The property's OWN original schema. (An enum check against
            // the parent object schema never fires: the parent is an
            // object schema, so `original.get("enum")` is always None.)
            let orig_def = original
                .get("properties")
                .and_then(|v| v.as_object())
                .and_then(|p| p.get(name))
                .cloned()
                .unwrap_or(serde_json::Value::Null);
            // Optional enums keep their value domain across the nullable
            // encoding AND actually allow null: a type-array widening
            // beside an enum without null still forbids null by
            // intersection, so the encoding must carry a null enum value
            // or a `{"type":"null"}` union branch.
            if let Some(enum_vals) = orig_def.get("enum") {
                let branches = def.get("anyOf").and_then(|v| v.as_array());
                let kept = def.get("enum") == Some(enum_vals)
                    || branches.is_some_and(|a| a.iter().any(|b| b.get("enum") == Some(enum_vals)));
                assert!(
                    kept,
                    "{where_}/{name}: enum domain lost in strict normalization: {def}"
                );
                assert!(
                    !enum_vals.as_array().is_some_and(|a| a.is_empty()),
                    "{where_}/{name}: empty enum must fail closed, never normalize"
                );
                if was_optional {
                    let allows_null = def
                        .get("enum")
                        .and_then(|v| v.as_array())
                        .is_some_and(|a| a.iter().any(|v| v.is_null()))
                        || branches.is_some_and(|a| {
                            a.iter().any(|b| {
                                b.get("type").and_then(|t| t.as_str()) == Some("null")
                                    || b.get("enum")
                                        .and_then(|v| v.as_array())
                                        .is_some_and(|a| a.iter().any(|v| v.is_null()))
                            })
                        });
                    assert!(
                        allows_null,
                        "{where_}/{name}: optional enum must allow null (null enum \
                         value or anyOf null branch): {def}"
                    );
                }
            }
            assert_strict_valid(def, &orig_def, &format!("{where_}.{name}"));
        }
    }
    if let Some(items) = schema.get("items") {
        let orig_items = original
            .get("items")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        assert_strict_valid(items, &orig_items, &format!("{where_}[]"));
    }
}

/// strict_tools over the REAL built-in tool specs: both OpenAI wires
/// emit strict-valid normalized schemas (additionalProperties:false,
/// required covers all props, optional props nullable) instead of the
/// raw hand schemas that 400.
#[tokio::test]
async fn strict_tools_normalizes_real_builtin_tool_schemas() {
    for (wire, speaker) in [
        (
            "openai_chat",
            Box::new(OpenaiChat::new()) as Box<dyn ka_dialect::Speaker>,
        ),
        (
            "openai_responses",
            Box::new(OpenaiResponses::new()) as Box<dyn ka_dialect::Speaker>,
        ),
    ] {
        let fixture = if wire == "openai_chat" {
            OPENAI_BASIC
        } else {
            RESPONSES_BASIC
        };
        let (addr, captured) = serve_sse(fixture).await;
        let dialect = dialect_for(
            wire,
            addr,
            "[dialects.\"test/m\".flags]\nstrict_tools = true\n",
        );
        let mut req = request(dialect, "");
        req.tools = real_builtin_tool_specs();
        let _ = collect(speaker.as_ref(), req).await;
        let raw = captured.lock().clone().unwrap();
        let body: serde_json::Value =
            serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(
            tools.len(),
            11,
            "{wire}: all built-in tools ride the request"
        );
        for tool in tools {
            let (name, params) = if wire == "openai_chat" {
                let f = &tool["function"];
                assert_eq!(f["strict"], serde_json::json!(true));
                (f["name"].as_str().unwrap().to_string(), &f["parameters"])
            } else {
                assert_eq!(tool["strict"], serde_json::json!(true));
                (
                    tool["name"].as_str().unwrap().to_string(),
                    &tool["parameters"],
                )
            };
            assert_eq!(
                params["type"],
                serde_json::json!("object"),
                "{wire}/{name}: root must be an object schema"
            );
            let name_str = name.as_str();
            let orig = real_builtin_tool_specs()
                .into_iter()
                .find(|s| s.name == name_str)
                .unwrap_or_else(|| panic!("missing original spec for {name_str}"))
                .parameters;
            assert_strict_valid(params, &orig, &format!("{wire}/{name}"));
        }
        // Optional-property spot checks on the worst offenders.
        let edit = tools
            .iter()
            .find(|t| {
                let n = if wire == "openai_chat" {
                    &t["function"]["name"]
                } else {
                    &t["name"]
                };
                n == "edit (native)"
            })
            .unwrap();
        let edit_params = if wire == "openai_chat" {
            &edit["function"]["parameters"]
        } else {
            &edit["parameters"]
        };
        assert_eq!(
            edit_params["properties"]["ops"]["items"]["properties"]["op"]["enum"],
            serde_json::json!(["replace", "insert_after", "delete"]),
            "{wire}: enum carried through normalization"
        );
        let op_item = &edit_params["properties"]["ops"]["items"];
        assert_eq!(
            op_item["properties"]["end"]["type"],
            serde_json::json!(["string", "null"]),
            "{wire}: optional nested prop nullable via type array"
        );
        let edits_item = &edit_params["properties"]["edits"]["items"];
        assert_eq!(
            edits_item["properties"]["ops"]["type"],
            serde_json::json!(["array", "null"]),
            "{wire}: optional items prop normalized to array+null"
        );
        assert_eq!(
            edits_item["properties"]["ops"]["items"]["properties"]["op"]["enum"],
            serde_json::json!(["replace", "insert_after", "delete"]),
            "{wire}: batch ops items schema carried through"
        );
        // delegate.agent / debug.mode: optional enums normalize to the
        // anyOf(null-branch) shape — a type array beside an unchanged
        // enum would forbid null by intersection and break constrained
        // decoding of the optional property.
        let delegate = tools
            .iter()
            .find(|t| {
                let n = if wire == "openai_chat" {
                    &t["function"]["name"]
                } else {
                    &t["name"]
                };
                n == "delegate"
            })
            .unwrap_or_else(|| panic!("{wire}: delegate rides the request"));
        let delegate_params = if wire == "openai_chat" {
            &delegate["function"]["parameters"]
        } else {
            &delegate["parameters"]
        };
        let agent = &delegate_params["properties"]["agent"];
        assert_eq!(
            agent["anyOf"],
            serde_json::json!([
                {
                    "type": "string",
                    "enum": ["quick", "deep"],
                    "description": "Which agent to run (required unless `tasks` is given)"
                },
                { "type": "null" }
            ]),
            "{wire}: delegate.agent must normalize to anyOf with a null branch"
        );
        assert!(
            agent.get("type").is_none(),
            "{wire}: no type array beside the optional delegate.agent enum"
        );
        let debug = tools
            .iter()
            .find(|t| {
                let n = if wire == "openai_chat" {
                    &t["function"]["name"]
                } else {
                    &t["name"]
                };
                n == "debug"
            })
            .unwrap_or_else(|| panic!("{wire}: debug rides the request"));
        let debug_params = if wire == "openai_chat" {
            &debug["function"]["parameters"]
        } else {
            &debug["parameters"]
        };
        let mode = &debug_params["properties"]["mode"];
        assert_eq!(
            mode["anyOf"],
            serde_json::json!([
                {
                    "type": "string",
                    "enum": ["launch", "attach"],
                    "description": "start (default launch)"
                },
                { "type": "null" }
            ]),
            "{wire}: debug.mode must normalize to anyOf with a null branch"
        );
        // The REQUIRED enum (debug.action) stays untouched — no null
        // branch is added to a property the model must always supply.
        assert_eq!(
            debug_params["properties"]["action"]["enum"],
            serde_json::json!([
                "start",
                "probe",
                "break",
                "breaks",
                "clear",
                "continue",
                "next",
                "step_in",
                "step_out",
                "pause",
                "threads",
                "stack",
                "vars",
                "eval",
                "output",
                "sessions",
                "disconnect"
            ]),
            "{wire}: required debug.action enum carried verbatim"
        );
        assert!(
            debug_params["properties"]["action"].get("anyOf").is_none(),
            "{wire}: required enum gains no null branch"
        );
    }
}

/// Fallback: a tool whose schema cannot be normalized safely ($ref)
/// rides WITHOUT "strict" and with its parameters untouched — an
/// invalid strict request is never emitted.
#[tokio::test]
async fn strict_tools_skips_strict_for_unnormalizable_schema() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "[dialects.\"test/m\".flags]\nstrict_tools = true\n",
    );
    let mut req = request(dialect, "");
    req.tools = vec![ka_dialect::speaker::ToolSpec {
        name: "external".into(),
        description: "unnormalizable".into(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "a": { "$ref": "#/definitions/x" } }
        }),
    }];
    let _ = collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let f = &body["tools"][0]["function"];
    assert!(f.get("strict").is_none(), "strict must be skipped");
    assert_eq!(
        f["parameters"]["properties"]["a"]["$ref"],
        serde_json::json!("#/definitions/x"),
        "original schema rides unchanged"
    );
}

/// Structured output: a normalizable json_schema response schema is
/// strict-normalized (additionalProperties:false, all-required +
/// nullable) on both OpenAI wires.
#[tokio::test]
async fn structured_output_schema_is_strict_normalized() {
    for (wire, speaker, fixture) in [
        (
            "openai_chat",
            Box::new(OpenaiChat::new()) as Box<dyn ka_dialect::Speaker>,
            OPENAI_BASIC,
        ),
        (
            "openai_responses",
            Box::new(OpenaiResponses::new()) as Box<dyn ka_dialect::Speaker>,
            RESPONSES_BASIC,
        ),
    ] {
        let (addr, captured) = serve_sse(fixture).await;
        let dialect = dialect_for(wire, addr, "");
        let req = request_with_schema(
            request(dialect, ""),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "answer": { "type": "integer" },
                    "reason": { "type": "string" }
                },
                "required": ["answer"]
            }),
        );
        let _ = collect(speaker.as_ref(), req).await;
        let raw = captured.lock().clone().unwrap();
        let body: serde_json::Value =
            serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
        let schema = if wire == "openai_chat" {
            &body["response_format"]["json_schema"]["schema"]
        } else {
            &body["text"]["format"]["schema"]
        };
        let strict = if wire == "openai_chat" {
            &body["response_format"]["json_schema"]["strict"]
        } else {
            &body["text"]["format"]["strict"]
        };
        assert_eq!(*strict, serde_json::json!(true), "{wire}");
        assert_eq!(
            schema["additionalProperties"],
            serde_json::json!(false),
            "{wire}"
        );
        assert_eq!(
            schema["required"],
            serde_json::json!(["answer", "reason"]),
            "{wire}: all props required"
        );
        assert_eq!(
            schema["properties"]["reason"]["type"],
            serde_json::json!(["string", "null"]),
            "{wire}: optional prop nullable"
        );
    }
}

// ------------------------------------------ WP-05 · caching, replay, rotation

/// The JSON body of a captured request.
fn body_of(raw: &str) -> serde_json::Value {
    let body = raw.split("\r\n\r\n").nth(1).unwrap();
    serde_json::from_str(body.trim_end()).unwrap()
}

/// Header lines of a captured request, lowercased, without the request line.
fn header_lines(raw: &str) -> Vec<String> {
    raw.split("\r\n\r\n")
        .next()
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| l.trim().to_ascii_lowercase())
        .collect()
}

/// Every `cache_control` marker a request body carries, in document order.
fn cache_controls(v: &serde_json::Value) -> Vec<serde_json::Value> {
    fn walk(v: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
        match v {
            serde_json::Value::Object(map) => {
                if let Some(control) = map.get("cache_control") {
                    out.push(control.clone());
                }
                for v in map.values() {
                    walk(v, out);
                }
            }
            serde_json::Value::Array(items) => items.iter().for_each(|v| walk(v, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(v, &mut out);
    out
}

fn spec(name: &str) -> ka_dialect::speaker::ToolSpec {
    ka_dialect::speaker::ToolSpec {
        name: name.into(),
        description: format!("{name} tool"),
        parameters: serde_json::json!({ "type": "object", "properties": {} }),
    }
}

fn plain_msg(role: TurnRole, content: &str) -> TurnMessage {
    TurnMessage {
        role,
        content: content.into(),
        thinking: None,
        reasoning_blocks: Vec::new(),
        calls: Vec::new(),
        results: Vec::new(),
        images: Vec::new(),
    }
}

fn call_msg(content: &str, id: &str, tool: &str, arguments: serde_json::Value) -> TurnMessage {
    let mut m = plain_msg(TurnRole::Assistant, content);
    m.calls.push(ka_dialect::speaker::ToolCall {
        id: id.into(),
        tool: tool.into(),
        arguments,
    });
    m
}

fn result_msg(call_id: &str, content: &str) -> TurnMessage {
    let mut m = plain_msg(TurnRole::Tool, "");
    m.results.push(ka_dialect::speaker::ToolResult {
        call_id: call_id.into(),
        content: content.into(),
        is_error: false,
        images: Vec::new(),
    });
    m
}

/// Serve a stream that writes 200 headers, then each `(delay, chunk)`
/// after the previous one, then closes — the stream-stall shapes.
async fn serve_chunks(chunks: Vec<(std::time::Duration, &'static str)>) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                let read =
                    tokio::time::timeout(std::time::Duration::from_secs(10), sock.read(&mut tmp))
                        .await;
                let Ok(Ok(n)) = read else {
                    break;
                };
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if request_complete(&buf) {
                    break;
                }
            }
            if !buf.starts_with(b"POST ") {
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = sock.shutdown().await;
                continue;
            }
            let _ = sock
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                .await;
            for (delay, chunk) in chunks {
                tokio::time::sleep(delay).await;
                if sock.write_all(chunk.as_bytes()).await.is_err() {
                    break;
                }
            }
            let _ = sock.shutdown().await;
            return;
        }
    });
    addr
}

// ── Anthropic: multi-breakpoint prompt caching ─────────────────────────

/// Breakpoints sit on the system block, the LAST tool definition, the
/// latest message and the message before the current user prompt — the
/// four Anthropic allows, never more.
#[tokio::test]
async fn anthropic_cache_control_marks_system_tools_and_two_conversation_breakpoints() {
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "cache = \"control\"\n");
    let mut req = request(dialect, "stable system");
    req.tools = vec![spec("read"), spec("bash")];
    req.messages = vec![
        plain_msg(TurnRole::User, "one"),
        plain_msg(TurnRole::Assistant, "two"),
        plain_msg(TurnRole::User, "three"),
    ];
    let _ = collect(&AnthropicMessages::new(), req).await;

    let raw = captured.lock().clone().unwrap();
    let body = body_of(&raw);
    let controls = cache_controls(&body);
    assert_eq!(
        controls.len(),
        4,
        "system + tools + two conversation breakpoints: {body}"
    );
    assert!(
        controls
            .iter()
            .all(|c| c == &serde_json::json!({"type": "ephemeral"})),
        "{controls:?}"
    );
    // breakpoint 1: the system prompt
    assert_eq!(body["system"][0]["text"], "stable system");
    assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
    // breakpoint 2: the last tool definition caches the whole catalog
    assert_eq!(body["tools"][1]["name"], "bash");
    assert_eq!(body["tools"][1]["cache_control"]["type"], "ephemeral");
    assert!(
        body["tools"][0].get("cache_control").is_none(),
        "only the LAST tool definition carries the breakpoint: {}",
        body["tools"][0]
    );
    // breakpoint 3: the latest message (a string body becomes a text block)
    assert_eq!(
        body["messages"][2]["content"],
        serde_json::json!([
            { "type": "text", "text": "three", "cache_control": { "type": "ephemeral" } }
        ])
    );
    // breakpoint 4: the message before the current user prompt — the
    // previous turn's end
    assert_eq!(
        body["messages"][1]["content"],
        serde_json::json!([
            { "type": "text", "text": "two", "cache_control": { "type": "ephemeral" } }
        ])
    );
    assert_eq!(body["messages"][0]["content"], "one");
}

/// In a tool loop the latest tool-result message carries the rolling
/// breakpoint; once a previous turn exists, its closing message carries
/// the second one. A request with nothing to cache marks nothing.
#[tokio::test]
async fn anthropic_conversation_breakpoints_roll_with_the_tool_loop() {
    // turn 1: the first user prompt has no message before it
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "cache = \"control\"\n");
    let mut req = request(dialect, "");
    req.tools = vec![spec("bash")];
    req.messages = vec![
        plain_msg(TurnRole::User, "one"),
        call_msg("", "c1", "bash", serde_json::json!({"command": "make"})),
        result_msg("c1", "built"),
    ];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        cache_controls(&body).len(),
        2,
        "tools + the latest tool-result message: {body}"
    );
    assert_eq!(body["messages"][0]["content"], "one");
    assert_eq!(body["messages"][1]["content"][0]["type"], "tool_use");
    assert!(
        body["messages"][1]["content"][0]
            .get("cache_control")
            .is_none(),
        "an assistant message right after the first prompt is not a turn end"
    );
    assert_eq!(body["messages"][2]["content"][0]["type"], "tool_result");
    assert_eq!(
        body["messages"][2]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );

    // turn 2: the turn-1 closing message and the latest tool result
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "cache = \"control\"\n");
    let mut req = request(dialect, "");
    req.messages = vec![
        plain_msg(TurnRole::User, "one"),
        plain_msg(TurnRole::Assistant, "two"),
        plain_msg(TurnRole::User, "three"),
        call_msg("", "c2", "bash", serde_json::json!({"command": "test"})),
        result_msg("c2", "ok"),
    ];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(cache_controls(&body).len(), 2, "{body}");
    assert_eq!(body["messages"][1]["content"][0]["text"], "two");
    assert_eq!(
        body["messages"][1]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );
    assert!(
        body["messages"][2]["content"]
            .get("cache_control")
            .is_none()
    );
    assert!(
        body["messages"][3]["content"][0]
            .get("cache_control")
            .is_none()
    );
    assert_eq!(
        body["messages"][4]["content"][0]["cache_control"]["type"],
        "ephemeral"
    );

    // a dialect without breakpoint caching marks nothing
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let mut req = request(dialect, "sys");
    req.tools = vec![spec("bash")];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert!(cache_controls(&body).is_empty(), "{body}");
    assert_eq!(body["system"], "sys");
}

/// `cache_ttl` rides every breakpoint as `ttl` and unlocks the extended
/// TTL beta; a passport row joins it with the OAuth beta in the one
/// `anthropic-beta` header.
#[tokio::test]
async fn anthropic_cache_ttl_rides_every_breakpoint_and_the_extended_ttl_beta() {
    let extra = "cache = \"control\"\ncache_ttl = \"1h\"\n";
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, extra);
    let mut req = request(dialect, "sys");
    req.tools = vec![spec("bash")];
    req.messages = vec![
        plain_msg(TurnRole::User, "one"),
        plain_msg(TurnRole::Assistant, "two"),
        plain_msg(TurnRole::User, "three"),
    ];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    let body = body_of(&raw);
    let controls = cache_controls(&body);
    assert_eq!(controls.len(), 4);
    assert!(
        controls
            .iter()
            .all(|c| c == &serde_json::json!({"type": "ephemeral", "ttl": "1h"})),
        "{controls:?}"
    );
    assert!(
        header_lines(&raw).contains(&"anthropic-beta: extended-cache-ttl-2025-04-11".to_string()),
        "{raw}"
    );

    // passport row: both betas in one comma-joined header
    let (addr, captured) = serve_sse(ANTHROPIC_ANY_SSE).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "auth = \"passport\"\ncache = \"control\"\ncache_ttl = \"1h\"\n",
    );
    let _ = collect(&AnthropicMessages::new(), request(dialect, "sys")).await;
    let raw = captured.lock().clone().unwrap();
    let headers = header_lines(&raw);
    assert!(
        headers.contains(
            &"anthropic-beta: oauth-2025-04-20,extended-cache-ttl-2025-04-11".to_string()
        ),
        "{raw}"
    );
    assert_eq!(
        headers
            .iter()
            .filter(|h| h.starts_with("anthropic-beta:"))
            .count(),
        1,
        "one joined header, never two"
    );

    // the default TTL: no beta header on an env-key row, no `ttl` key
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "cache = \"control\"\n");
    let _ = collect(&AnthropicMessages::new(), request(dialect, "sys")).await;
    let raw = captured.lock().clone().unwrap();
    assert!(
        !header_lines(&raw)
            .iter()
            .any(|h| h.starts_with("anthropic-beta:")),
        "{raw}"
    );
    assert_eq!(
        body_of(&raw)["system"][0]["cache_control"],
        serde_json::json!({"type": "ephemeral"})
    );
}

// ── Anthropic: signed thinking replay ──────────────────────────────────

// A redacted block, a signed thinking block, text and a tool call: the
// shape a Claude 5 tool-use turn has.
const ANTHROPIC_SIGNED_THINKING: &str = r#"
data: {"type":"message_start","message":{"usage":{"input_tokens":40}}}

data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"EqQBCgIYAhIMredacted"}}

data: {"type":"content_block_stop","index":0}

data: {"type":"content_block_start","index":1,"content_block":{"type":"thinking","thinking":""}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"pondering"}}

data: {"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"EqQBCgIYAhIM1gbcDa9GJw"}}

data: {"type":"content_block_stop","index":1}

data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}

data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"running"}}

data: {"type":"content_block_stop","index":2}

data: {"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_9","name":"bash","input":{}}}

data: {"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"command\": \"make\"}"}}

data: {"type":"content_block_stop","index":3}

data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":30}}

data: {"type":"message_stop"}

"#;

/// `signature_delta` and `redacted_thinking` blocks are captured in
/// arrival order and replayed — signed blocks first, exactly as the model
/// produced them — ahead of the text and `tool_use` blocks. Without the
/// replay flag nothing is captured or replayed.
#[tokio::test]
async fn anthropic_signed_thinking_and_redacted_blocks_replay_in_order() {
    let (addr, _cap) = serve_sse(ANTHROPIC_SIGNED_THINKING).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".flags]\nreplay_reasoning = true\n",
    );
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    let blocks: Vec<serde_json::Value> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningBlock(b) => Some(b.clone()),
            _ => None,
        })
        .collect();
    let signed = serde_json::json!({
        "type": "thinking",
        "thinking": "pondering",
        "signature": "EqQBCgIYAhIM1gbcDa9GJw",
    });
    let redacted = serde_json::json!({
        "type": "redacted_thinking",
        "data": "EqQBCgIYAhIMredacted",
    });
    assert_eq!(blocks, vec![redacted.clone(), signed.clone()]);
    // the reasoning text still streams to the surface
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Thought(t) if t == "pondering"))
    );
    let call = events
        .iter()
        .find_map(|e| match e {
            StreamEvent::Call(c) => Some(c.clone()),
            _ => None,
        })
        .expect("tool call");
    assert_eq!(call.tool, "bash");
    assert_eq!(call.arguments, serde_json::json!({"command": "make"}));

    // the follow-up request replays the blocks BEFORE text and tool_use
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".flags]\nreplay_reasoning = true\n",
    );
    let mut assistant = call_msg(
        "running",
        "toolu_9",
        "bash",
        serde_json::json!({"command": "make"}),
    );
    assistant.thinking = Some("pondering".into());
    assistant.reasoning_blocks = blocks.clone();
    let mut req = request(dialect, "");
    req.messages = vec![
        plain_msg(TurnRole::User, "build it"),
        assistant,
        result_msg("toolu_9", "built"),
    ];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        body["messages"][1]["content"],
        serde_json::json!([
            redacted,
            signed,
            { "type": "text", "text": "running" },
            { "type": "tool_use", "id": "toolu_9", "name": "bash", "input": {"command": "make"} },
        ]),
        "blocks replay in arrival order ahead of text and tool_use"
    );

    // replay off: no capture ...
    let (addr, _cap) = serve_sse(ANTHROPIC_SIGNED_THINKING).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::ReasoningBlock(_))),
        "flag off must not capture: {events:?}"
    );
    // ... and no replay, even when history carries blocks
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, "");
    let mut assistant = call_msg(
        "running",
        "toolu_9",
        "bash",
        serde_json::json!({"command": "make"}),
    );
    assistant.reasoning_blocks = blocks;
    let mut req = request(dialect, "");
    req.messages = vec![plain_msg(TurnRole::User, "build it"), assistant];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        body["messages"][1]["content"],
        serde_json::json!([
            { "type": "text", "text": "running" },
            { "type": "tool_use", "id": "toolu_9", "name": "bash", "input": {"command": "make"} },
        ])
    );
    // a block that is not a signed thinking / redacted block never rides
    // the wire (a corrupted record), and an unsigned one is skipped
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".flags]\nreplay_reasoning = true\n",
    );
    let mut assistant = call_msg("running", "toolu_9", "bash", serde_json::json!({}));
    assistant.reasoning_blocks = vec![
        serde_json::json!({ "type": "thinking", "thinking": "unsigned" }),
        serde_json::json!({ "type": "text", "text": "not a reasoning block" }),
        serde_json::json!({ "type": "redacted_thinking" }),
    ];
    let mut req = request(dialect, "");
    req.messages = vec![plain_msg(TurnRole::User, "build it"), assistant];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(body["messages"][1]["content"][0]["type"], "text", "{body}");
    assert_eq!(body["messages"][1]["content"].as_array().unwrap().len(), 2);
}

/// Malformed replay frames never panic or fabricate a block: a signature
/// for an unknown block, a redacted block without data, a thinking block
/// that never gets signed.
#[tokio::test]
async fn anthropic_malformed_replay_frames_are_ignored() {
    let body = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":3}}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":7,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"orphan\"}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"redacted_thinking\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"unsigned\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":1}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    let (addr, _cap) = serve_sse(body).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".flags]\nreplay_reasoning = true\n",
    );
    let events = collect(&AnthropicMessages::new(), request(dialect, "")).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::ReasoningBlock(_))),
        "{events:?}"
    );
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
}

/// Adaptive thinking rows send `thinking: {type: adaptive, display:
/// summarized}` plus `output_config.effort` — never a token budget, which
/// Claude 4.7+ rejects. "off" sends nothing; manual rows keep the budget.
#[tokio::test]
async fn anthropic_adaptive_thinking_steers_with_effort_levels() {
    let adaptive = "efforts = [\"low\", \"medium\", \"high\"]\n[dialects.\"test/m\".flags]\nadaptive_thinking = true\n";
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, adaptive);
    let mut req = request(dialect, "");
    req.effort = Some("high".into());
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        body["thinking"],
        serde_json::json!({ "type": "adaptive", "display": "summarized" })
    );
    assert_eq!(
        body["output_config"],
        serde_json::json!({ "effort": "high" })
    );
    assert!(!body.to_string().contains("budget_tokens"), "{body}");

    // an unlisted level resolves to the highest published one
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for("anthropic_messages", addr, adaptive);
    let mut req = request(dialect, "");
    req.effort = Some("max".into());
    let _ = collect(&AnthropicMessages::new(), req).await;
    assert_eq!(
        body_of(&captured.lock().clone().unwrap())["output_config"]["effort"],
        "high"
    );

    // "off" and unset: the model's own default, no thinking fields at all
    for effort in [Some("off".to_string()), None] {
        let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
        let dialect = dialect_for("anthropic_messages", addr, adaptive);
        let mut req = request(dialect, "");
        req.effort = effort.clone();
        let _ = collect(&AnthropicMessages::new(), req).await;
        let body = body_of(&captured.lock().clone().unwrap());
        assert!(body.get("thinking").is_none(), "{effort:?}: {body}");
        assert!(body.get("output_config").is_none(), "{effort:?}: {body}");
    }

    // a manual row keeps the legacy budget
    let (addr, captured) = serve_sse(ANTHROPIC_BASIC).await;
    let dialect = dialect_for(
        "anthropic_messages",
        addr,
        "[dialects.\"test/m\".effort_budgets]\nlow = 2048\nhigh = 8192\n",
    );
    let mut req = request(dialect, "");
    req.effort = Some("low".into());
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        body["thinking"],
        serde_json::json!({ "type": "enabled", "budget_tokens": 2048 })
    );
    assert!(body.get("output_config").is_none());
}

/// Structured output's forced tool is a tool definition too: the catalog
/// breakpoint lands on it, after every hand.
#[tokio::test]
async fn anthropic_structured_output_tool_takes_the_tool_breakpoint() {
    let (addr, captured) = serve_sse(ANTHROPIC_STRUCTURED).await;
    let dialect = dialect_for("anthropic_messages", addr, "cache = \"control\"\n");
    let mut req = request_with_schema(request(dialect, "sys"), answer_schema());
    req.tools = vec![spec("bash")];
    let _ = collect(&AnthropicMessages::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    let tools = body["tools"].as_array().unwrap();
    assert_eq!(tools.last().unwrap()["name"], "structured_output");
    assert_eq!(tools.last().unwrap()["cache_control"]["type"], "ephemeral");
    assert!(tools[0].get("cache_control").is_none());
    assert_eq!(
        cache_controls(&body).len(),
        3,
        "system + tools + the latest message"
    );
}

// ── stream idle timeout ────────────────────────────────────────────────

/// The idle bound between stream chunks is a dialect knob (default
/// 300 000 ms, 0 = unbounded) instead of a hard-coded 300 s.
#[tokio::test]
async fn stream_idle_timeout_is_a_dialect_knob() {
    let first = "data: {\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n";
    let rest =
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
    assert_eq!(
        dialect_for("openai_chat", "127.0.0.1:1".parse().unwrap(), "").stream_idle_timeout_ms,
        300_000
    );

    // 200 ms bound against a 600 ms gap: retryable network failure naming it
    let addr = serve_chunks(vec![
        (std::time::Duration::ZERO, first),
        (std::time::Duration::from_millis(600), rest),
    ])
    .await;
    let dialect = dialect_for("openai_chat", addr, "stream_idle_timeout_ms = 200\n");
    let events = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        collect(&OpenaiChat::new(), request(dialect, "")),
    )
    .await
    .expect("the idle bound must fire");
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("idle timeout: 200ms"), "{message}"),
        other => panic!("expected the idle timeout, got {other:?}"),
    }

    // 0 = unbounded: the same gap completes the stream
    let addr = serve_chunks(vec![
        (std::time::Duration::ZERO, first),
        (std::time::Duration::from_millis(600), rest),
    ])
    .await;
    let dialect = dialect_for("openai_chat", addr, "stream_idle_timeout_ms = 0\n");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "{events:?}"
    );

    // the other wires read the same knob
    for wire in ["anthropic_messages", "openai_responses"] {
        let addr = serve_chunks(vec![
            (std::time::Duration::ZERO, ANY_SSE),
            (std::time::Duration::from_secs(5), ""),
        ])
        .await;
        let dialect = dialect_for(wire, addr, "stream_idle_timeout_ms = 200\n");
        let events = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            match wire {
                "anthropic_messages" => {
                    collect(&AnthropicMessages::new(), request(dialect, "")).await
                }
                _ => collect(&OpenaiResponses::new(), request(dialect, "")).await,
            }
        })
        .await
        .expect("the idle bound must fire");
        assert!(
            matches!(events.last(), Some(StreamEvent::Failed { class: ka_protocol::ErrorClass::Network, retryable: true, message }) if message.contains("idle timeout: 200ms")),
            "{wire}: {events:?}"
        );
    }
}

// ── OpenAI: prompt_cache_key, reasoning field, OpenRouter, key rings ───

/// Key-cached dialects carry a stable per-strand `prompt_cache_key` and
/// the optional `prompt_cache_retention`; other cache modes carry neither.
#[tokio::test]
async fn openai_prompt_cache_key_and_retention_follow_the_cache_mode() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "cache = \"key\"\ncache_ttl = \"24h\"\n",
    );
    let mut req = request(dialect, "");
    req.cache_key = Some("ka-strand-42".into());
    let _ = collect(&OpenaiChat::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(body["prompt_cache_key"], "ka-strand-42");
    assert_eq!(body["prompt_cache_retention"], "24h");

    // no key supplied: the retention hint still rides, the key does not
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "cache = \"key\"\ncache_ttl = \"24h\"\n",
    );
    let _ = collect(&OpenaiChat::new(), request(dialect, "")).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert!(body.get("prompt_cache_key").is_none(), "{body}");
    assert_eq!(body["prompt_cache_retention"], "24h");

    // breakpoint caching and no caching: nothing, even with a key at hand
    for extra in ["", "cache = \"control\"\ncache_ttl = \"1h\"\n"] {
        let (addr, captured) = serve_sse(OPENAI_BASIC).await;
        let dialect = dialect_for("openai_chat", addr, extra);
        let mut req = request(dialect, "");
        req.cache_key = Some("ka-strand-42".into());
        let _ = collect(&OpenaiChat::new(), req).await;
        let body = body_of(&captured.lock().clone().unwrap());
        assert!(body.get("prompt_cache_key").is_none(), "{body}");
        assert!(body.get("prompt_cache_retention").is_none(), "{body}");
    }
}

/// `flags.reasoning_field` names the wire field(s): a scalar level
/// (`reasoning_effort`), OpenRouter's `reasoning: {effort}`, a thinking
/// toggle (`thinking`, `enable_thinking`), or several at once.
#[tokio::test]
async fn openai_reasoning_field_shapes_follow_the_dialect() {
    let cases: [(&str, serde_json::Value, Vec<&str>); 6] = [
        (
            "reasoning_effort",
            serde_json::json!({ "reasoning_effort": "high" }),
            vec![],
        ),
        ("effort", serde_json::json!({ "effort": "high" }), vec![]),
        (
            "reasoning",
            serde_json::json!({ "reasoning": { "effort": "high" } }),
            vec!["reasoning_effort"],
        ),
        (
            "thinking",
            serde_json::json!({ "thinking": { "type": "enabled" } }),
            vec!["reasoning_effort"],
        ),
        (
            "enable_thinking",
            serde_json::json!({ "enable_thinking": true }),
            vec!["reasoning_effort"],
        ),
        (
            "thinking, reasoning_effort",
            serde_json::json!({ "thinking": { "type": "enabled" }, "reasoning_effort": "high" }),
            vec![],
        ),
    ];
    for (field, want, absent) in cases {
        let (addr, captured) = serve_sse(OPENAI_BASIC).await;
        let dialect = dialect_for(
            "openai_chat",
            addr,
            &format!(
                "efforts = [\"low\", \"high\"]\n[dialects.\"test/m\".flags]\nreasoning_field = \"{field}\"\n"
            ),
        );
        let mut req = request(dialect, "");
        req.effort = Some("high".into());
        let _ = collect(&OpenaiChat::new(), req).await;
        let body = body_of(&captured.lock().clone().unwrap());
        for (key, value) in want.as_object().unwrap() {
            assert_eq!(&body[key], value, "{field}: {body}");
        }
        for key in &absent {
            assert!(body.get(*key).is_none(), "{field}: {body}");
        }
        // "off" sends nothing at all
        let (addr, captured) = serve_sse(OPENAI_BASIC).await;
        let dialect = dialect_for(
            "openai_chat",
            addr,
            &format!(
                "efforts = [\"low\", \"high\"]\n[dialects.\"test/m\".flags]\nreasoning_field = \"{field}\"\n"
            ),
        );
        let mut req = request(dialect, "");
        req.effort = Some("off".into());
        let _ = collect(&OpenaiChat::new(), req).await;
        let body = body_of(&captured.lock().clone().unwrap());
        for key in [
            "reasoning",
            "reasoning_effort",
            "thinking",
            "enable_thinking",
            "effort",
        ] {
            assert!(body.get(key).is_none(), "{field} off: {body}");
        }
    }
    // a dialect without a reasoning field never sends one
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "efforts = [\"low\", \"high\"]\n");
    let mut req = request(dialect, "");
    req.effort = Some("high".into());
    let _ = collect(&OpenaiChat::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert!(body.get("reasoning_effort").is_none(), "{body}");
}

/// OpenRouter rows identify the app (`HTTP-Referer`, `X-Title`) and carry
/// the effort level in the gateway's `reasoning` object; Claude models
/// behind it get the Anthropic `cache_control` passthrough on the system
/// prompt, and a billed `usage.cost` is kept.
#[tokio::test]
async fn openrouter_rows_send_attribution_reasoning_object_and_cache_control() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "efforts = [\"low\", \"high\", \"max\"]\n[dialects.\"test/m\".flags]\nreasoning_field = \"reasoning\"\n",
    );
    let mut req = request(dialect, "sys");
    req.model_id = "openrouter/z-ai/glm-5.4".into();
    req.effort = Some("high".into());
    let _ = collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    let headers = header_lines(&raw);
    assert!(
        headers.contains(&"http-referer: https://github.com/jaltez/ka-harness".to_string()),
        "{raw}"
    );
    assert!(headers.contains(&"x-title: ka".to_string()), "{raw}");
    let body = body_of(&raw);
    assert_eq!(body["reasoning"], serde_json::json!({ "effort": "high" }));
    assert_eq!(body["model"], "z-ai/glm-5.4");
    assert!(body.get("reasoning_effort").is_none(), "{body}");

    // any other vendor: no attribution headers
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let _ = collect(
        &OpenaiChat::new(),
        request(dialect_for("openai_chat", addr, ""), ""),
    )
    .await;
    let headers = header_lines(&captured.lock().clone().unwrap());
    assert!(!headers.iter().any(|h| h.starts_with("http-referer:")));
    assert!(!headers.iter().any(|h| h.starts_with("x-title:")));

    // Claude behind the gateway: cache_control rides the system prompt
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "cache = \"control\"\n");
    let mut req = request(dialect, "sys");
    req.model_id = "openrouter/anthropic/claude-sonnet-4.6".into();
    let _ = collect(&OpenaiChat::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        body["messages"][0],
        serde_json::json!({
            "role": "system",
            "content": [{ "type": "text", "text": "sys", "cache_control": { "type": "ephemeral" } }],
        })
    );
    // a plain dialect keeps the string system prompt
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let _ = collect(
        &OpenaiChat::new(),
        request(dialect_for("openai_chat", addr, ""), "sys"),
    )
    .await;
    assert_eq!(
        body_of(&captured.lock().clone().unwrap())["messages"][0]["content"],
        "sys"
    );
}

/// OpenRouter bills the request itself: a finite, non-negative
/// `usage.cost` (or `total_cost`) is kept for the engine to prefer over
/// its own estimate; anything else stays 0.
#[tokio::test]
async fn openrouter_reported_usage_cost_is_kept() {
    let body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"cost\":0.001234}}\n\n",
        "data: [DONE]\n\n",
    );
    let (addr, _cap) = serve_sse(body).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let events = collect(&OpenaiChat::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Finished { usage, .. }) => {
            assert!((usage.cost - 0.001234).abs() < 1e-12);
            assert_eq!((usage.input, usage.output), (10, 2));
        }
        other => panic!("expected Finished, got {other:?}"),
    }
    // `total_cost` is the legacy alias
    let body = body.replace("\"cost\":0.001234", "\"total_cost\":0.5");
    let (addr, _cap) = serve_sse_owned(body).await;
    let events = collect(
        &OpenaiChat::new(),
        request(dialect_for("openai_chat", addr, ""), ""),
    )
    .await;
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { usage, .. }) if usage.cost == 0.5)
    );
    // malformed costs never become money
    for junk in ["\"cost\":\"cheap\"", "\"cost\":-1", "\"cost\":null"] {
        let body = format!(
            "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":1,{junk}}}}}\n\ndata: [DONE]\n\n"
        );
        let (addr, _cap) = serve_sse_owned(body).await;
        let events = collect(
            &OpenaiChat::new(),
            request(dialect_for("openai_chat", addr, ""), ""),
        )
        .await;
        assert!(
            matches!(events.last(), Some(StreamEvent::Finished { usage, .. }) if usage.cost == 0.0),
            "{junk}"
        );
    }
}

/// A comma-separated key ring fails over: a 401 on the first key moves
/// the wire to the next one at once, and the provider sees it.
#[tokio::test]
async fn key_ring_fails_over_on_401_without_spares_failing() {
    // the fixture answers 401 unless the bearer is the second key
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_srv = seen.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                let n = sock.read(&mut tmp).await.unwrap();
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if request_complete(&buf) {
                    break;
                }
            }
            if !buf.starts_with(b"POST ") {
                let _ = sock
                    .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                    .await;
                continue;
            }
            let raw = String::from_utf8_lossy(&buf).to_ascii_lowercase();
            seen_srv.lock().push(
                raw.lines()
                    .find(|l| l.starts_with("authorization:"))
                    .unwrap_or("")
                    .to_string(),
            );
            let good = raw.contains("authorization: bearer k-second");
            let response = if good {
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            } else {
                "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            };
            let _ = sock.write_all(response.as_bytes()).await;
            if good {
                let _ = sock.write_all(OPENAI_BASIC.as_bytes()).await;
                let _ = sock.shutdown().await;
                return;
            }
            let _ = sock.shutdown().await;
        }
    });
    let dialect = dialect_for("openai_chat", addr, "");
    let mut req = request(dialect, "");
    req.token = Some("k-first".into());
    req.alt_tokens = vec!["k-second".into()];
    let events = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        collect(&OpenaiChat::new(), req),
    )
    .await
    .expect("failover must not back off");
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "{events:?}"
    );
    assert_eq!(
        *seen.lock(),
        vec![
            "authorization: bearer k-first".to_string(),
            "authorization: bearer k-second".to_string(),
        ]
    );

    // no spare key: the 401 keeps its plain meaning — a non-retryable
    // auth failure after a single request
    let addr = serve_raw(vec![
        "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    ])
    .await;
    let mut req = request(dialect_for("openai_chat", addr, ""), "");
    req.token = Some("k-only".into());
    let events = collect(&OpenaiChat::new(), req).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Auth,
            retryable,
            ..
        }) => assert!(!retryable),
        other => panic!("expected an auth failure, got {other:?}"),
    }
}

// ── OpenAI Responses: encrypted reasoning replay ───────────────────────

const RESPONSES_ENCRYPTED_REASONING: &str = r#"
data: {"type":"response.created","response":{"id":"resp_1"}}

data: {"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1"}}

data: {"type":"response.reasoning_summary_text.delta","delta":"pondering"}

data: {"type":"response.output_item.done","item":{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"pondering"}],"encrypted_content":"gAAAAABk9pM3","status":"completed"}}

data: {"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"read","arguments":""}}

data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"path\": \"src/x.rs\"}"}

data: {"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"call_9","name":"read","arguments":"{\"path\": \"src/x.rs\"}"}}

data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":40,"output_tokens":18}}}

"#;

/// With `store: false` the wire asks for `reasoning.encrypted_content`
/// whenever reasoning is on, keeps each reasoning item as it closes and
/// replays the items ahead of the message and `function_call` items.
#[tokio::test]
async fn responses_encrypted_reasoning_items_are_captured_and_replayed() {
    let extra =
        "efforts = [\"low\", \"medium\"]\n[dialects.\"test/m\".flags]\nreplay_reasoning = true\n";
    let (addr, captured) = serve_sse(RESPONSES_ENCRYPTED_REASONING).await;
    let dialect = dialect_for("openai_responses", addr, extra);
    let mut req = request(dialect, "");
    req.effort = Some("medium".into());
    let events = collect(&OpenaiResponses::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    let body = body_of(&raw);
    assert_eq!(body["store"], false);
    assert_eq!(
        body["include"],
        serde_json::json!(["reasoning.encrypted_content"])
    );
    assert_eq!(body["reasoning"], serde_json::json!({ "effort": "medium" }));
    let blocks: Vec<serde_json::Value> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningBlock(b) => Some(b.clone()),
            _ => None,
        })
        .collect();
    let item = serde_json::json!({
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{ "type": "summary_text", "text": "pondering" }],
        "encrypted_content": "gAAAAABk9pM3",
    });
    assert_eq!(
        blocks,
        vec![item.clone()],
        "status is per-stream and stays out"
    );
    // the block arrives before the call it precedes
    let first_block = events
        .iter()
        .position(|e| matches!(e, StreamEvent::ReasoningBlock(_)))
        .unwrap();
    let first_call = events
        .iter()
        .position(|e| matches!(e, StreamEvent::Call(_)))
        .unwrap();
    assert!(first_block < first_call, "{events:?}");

    // the follow-up request replays the item ahead of the call
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for("openai_responses", addr, extra);
    let mut assistant = call_msg(
        "",
        "call_9",
        "read",
        serde_json::json!({"path": "src/x.rs"}),
    );
    assistant.reasoning_blocks = blocks.clone();
    let mut req = request(dialect, "");
    req.effort = Some("medium".into());
    req.messages = vec![
        plain_msg(TurnRole::User, "look"),
        assistant,
        result_msg("call_9", "contents"),
    ];
    let _ = collect(&OpenaiResponses::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    let input = body["input"].as_array().unwrap();
    assert_eq!(input[0]["type"], "message");
    assert_eq!(input[1], item, "the reasoning item replays verbatim");
    assert_eq!(input[2]["type"], "function_call");
    assert_eq!(input[3]["type"], "function_call_output");
    assert_eq!(input.len(), 4);

    // replay off: the include still rides (reasoning is on) but nothing
    // is captured, and history blocks never reach the wire
    let (addr, captured) = serve_sse(RESPONSES_ENCRYPTED_REASONING).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "efforts = [\"low\", \"medium\"]\n",
    );
    let mut req = request(dialect, "");
    req.effort = Some("medium".into());
    let events = collect(&OpenaiResponses::new(), req).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::ReasoningBlock(_)))
    );
    assert_eq!(
        body_of(&captured.lock().clone().unwrap())["include"],
        serde_json::json!(["reasoning.encrypted_content"])
    );
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "efforts = [\"low\", \"medium\"]\n",
    );
    let mut assistant = call_msg(
        "",
        "call_9",
        "read",
        serde_json::json!({"path": "src/x.rs"}),
    );
    assistant.reasoning_blocks = blocks;
    let mut req = request(dialect, "");
    req.messages = vec![plain_msg(TurnRole::User, "look"), assistant];
    let _ = collect(&OpenaiResponses::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert!(
        !body["input"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["type"] == "reasoning"),
        "{body}"
    );

    // no effort (reasoning off): no include, nothing to preserve
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "efforts = [\"low\", \"medium\"]\n",
    );
    let _ = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert!(body.get("include").is_none(), "{body}");
    assert!(body.get("reasoning").is_none(), "{body}");
}

/// A reasoning item without `encrypted_content` (a proxy that dropped
/// it, or a stream cut before the item closed) is never kept — replaying
/// a bare id would be rejected.
#[tokio::test]
async fn responses_malformed_reasoning_items_are_not_kept() {
    let body = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\"}}\n\n",
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"id\":\"rs_bare\",\"summary\":[]}}\n\n",
        "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"id\":\"rs_empty\",\"encrypted_content\":\"\",\"status\":\"completed\"}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
    );
    let (addr, _cap) = serve_sse(body).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "[dialects.\"test/m\".flags]\nreplay_reasoning = true\n",
    );
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::ReasoningBlock(_))),
        "{events:?}"
    );
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
}

/// The Responses wire carries the same `prompt_cache_key` /
/// `prompt_cache_retention` pair for key-cached dialects.
#[tokio::test]
async fn responses_prompt_cache_key_and_retention_follow_the_cache_mode() {
    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for(
        "openai_responses",
        addr,
        "cache = \"key\"\ncache_ttl = \"24h\"\n",
    );
    let mut req = request(dialect, "");
    req.cache_key = Some("ka-strand-7".into());
    let _ = collect(&OpenaiResponses::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(body["prompt_cache_key"], "ka-strand-7");
    assert_eq!(body["prompt_cache_retention"], "24h");

    let (addr, captured) = serve_sse(RESPONSES_BASIC).await;
    let dialect = dialect_for("openai_responses", addr, "");
    let mut req = request(dialect, "");
    req.cache_key = Some("ka-strand-7".into());
    let _ = collect(&OpenaiResponses::new(), req).await;
    let body = body_of(&captured.lock().clone().unwrap());
    assert!(body.get("prompt_cache_key").is_none(), "{body}");
    assert!(body.get("prompt_cache_retention").is_none(), "{body}");
}

// ── json_repair: streams cut mid-token ─────────────────────────────────

/// Tool arguments cut inside a key, a bare literal, a number or a `\u`
/// escape salvage every complete pair — never `{}` — on every wire.
#[tokio::test]
async fn truncated_tool_arguments_salvage_every_complete_pair() {
    let cuts: [(&str, serde_json::Value); 6] = [
        (
            r#"{"path": "src/x.rs", "old"#,
            serde_json::json!({"path": "src/x.rs"}),
        ),
        (
            r#"{"path": "src/x.rs", "overwrite": tru"#,
            serde_json::json!({"path": "src/x.rs", "overwrite": true}),
        ),
        (
            r#"{"path": "src/x.rs", "limit": 1e"#,
            serde_json::json!({"path": "src/x.rs", "limit": 1}),
        ),
        (
            r#"{"path": "src/x.rs", "note": "caf\u00e"#,
            serde_json::json!({"path": "src/x.rs", "note": "caf"}),
        ),
        (
            r#"{"path": "src/x.rs", "limit": -"#,
            serde_json::json!({"path": "src/x.rs", "limit": null}),
        ),
        (
            r#"{"path": "src/x.rs", "deep": {"a": 1, "b"#,
            serde_json::json!({"path": "src/x.rs", "deep": {"a": 1}}),
        ),
    ];
    for (cut, want) in cuts {
        // chat completions
        let args = serde_json::to_string(cut).unwrap();
        let body = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_1\",\"function\":{{\"name\":\"edit\",\"arguments\":\"\"}}}}]}}}}]}}\n\ndata: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":{args}}}}}]}}}}]}}\n\ndata: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}]}}\n\ndata: [DONE]\n\n"
        );
        let (addr, _cap) = serve_sse_owned(body).await;
        let events = collect(
            &OpenaiChat::new(),
            request(dialect_for("openai_chat", addr, ""), ""),
        )
        .await;
        let call = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::Call(c) => Some(c.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{cut}: {events:?}"));
        assert_eq!(call.arguments, want, "chat: {cut}");

        // anthropic messages
        let partial = serde_json::to_string(cut).unwrap();
        let body = format!(
            "data: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"edit\",\"input\":{{}}}}}}\n\ndata: {{\"type\":\"content_block_delta\",\"index\":0,\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{partial}}}}}\n\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"tool_use\"}},\"usage\":{{\"output_tokens\":3}}}}\n\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        let (addr, _cap) = serve_sse_owned(body).await;
        let events = collect(
            &AnthropicMessages::new(),
            request(dialect_for("anthropic_messages", addr, ""), ""),
        )
        .await;
        let call = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::Call(c) => Some(c.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{cut}: {events:?}"));
        assert_eq!(call.arguments, want, "anthropic: {cut}");

        // responses
        let body = format!(
            "data: {{\"type\":\"response.output_item.added\",\"item\":{{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_9\",\"name\":\"edit\",\"arguments\":\"\"}}}}\n\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"delta\":{args}}}\n\ndata: {{\"type\":\"response.completed\",\"response\":{{\"status\":\"completed\",\"usage\":{{\"input_tokens\":1,\"output_tokens\":1}}}}}}\n\n"
        );
        let (addr, _cap) = serve_sse_owned(body).await;
        let events = collect(
            &OpenaiResponses::new(),
            request(dialect_for("openai_responses", addr, ""), ""),
        )
        .await;
        let call = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::Call(c) => Some(c.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("{cut}: {events:?}"));
        assert_eq!(call.arguments, want, "responses: {cut}");
    }
}

// ── runtime catalog refresh round-trip ─────────────────────────────────

/// models.dev JSON → catalog document → `<data>/catalog.json` → loaded
/// and merged ahead of the embedded rows, behind user overlays, never
/// over curated selectors.
#[test]
fn models_dev_refresh_roundtrips_through_the_runtime_catalog() {
    use ka_dialect::dialects::{
        Cache, Catalog, ToolDialect, convert_models_dev_json_at, load_runtime_catalog,
        store_runtime_catalog,
    };
    let root =
        std::env::temp_dir().join(format!("ka-wires-runtime-catalog-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let raw = serde_json::json!({
        "deepseek": { "id": "deepseek", "api": "https://api.deepseek.com", "env": ["DEEPSEEK_API_KEY"],
            "models": {
                "deepseek-v4-pro": { "id": "deepseek-v4-pro", "tool_call": true, "reasoning": true,
                    "reasoning_options": [{"type": "effort", "values": ["low", "max"]}],
                    "modalities": {"input": ["text"]}, "limit": {"context": 1048576, "output": 393216},
                    "cost": {"input": 0.66, "output": 1.98, "cache_read": 0.022} },
                "deepseek-flash": { "id": "deepseek-flash", "tool_call": true }
            } },
        "openrouter": { "id": "openrouter", "api": "https://openrouter.ai/api/v1", "env": ["OPENROUTER_API_KEY"],
            "models": {
                "anthropic/claude-sonnet-4.6": { "id": "anthropic/claude-sonnet-4.6", "tool_call": true,
                    "reasoning": true, "modalities": {"input": ["text", "image"]},
                    "cost": {"input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75} }
            } }
    });
    let doc = convert_models_dev_json_at(&raw, "2026.12.16").unwrap();
    store_runtime_catalog(&root, &doc).unwrap();
    assert!(root.join("catalog.json").exists());
    let runtime = load_runtime_catalog(&root);
    assert!(runtime.is_some(), "the stored refresh loads");
    let overlay = "[dialects.\"deepseek/deepseek-v4-pro\"]\ncontext = 1\n";
    let merged = Catalog::merged_embedded_with_runtime(runtime.as_ref(), [overlay]).unwrap();
    // ahead of the embedded rows: refreshed models exist, fully typed
    let pro = merged
        .get("deepseek/deepseek-v4-pro")
        .expect("refreshed row merged");
    assert_eq!(pro.context, 1, "the user overlay still wins");
    assert_eq!(pro.cache, Cache::Key);
    assert_eq!(pro.max_output, 393_216);
    assert_eq!(pro.price.cache_read_per_mtok, Some(0.022));
    let claude = merged
        .get("openrouter/anthropic/claude-sonnet-4.6")
        .unwrap();
    assert_eq!(claude.cache, Cache::Control);
    assert_eq!(claude.price.cache_write_rate(Cache::Control), 3.75);
    assert_eq!(claude.flags.tool_dialect, ToolDialect::ClaudeEdit);
    // curated selectors are never refreshed over
    let flash = merged.get("deepseek/deepseek-flash").unwrap();
    assert_eq!(flash.price.input_per_mtok, 0.30);
    // a stale document is ignored: the embedded catalog stands alone
    store_runtime_catalog(
        &root,
        &serde_json::json!({ "version": "0.0.1", "dialects": {} }),
    )
    .unwrap();
    assert!(load_runtime_catalog(&root).is_none());
    let _ = std::fs::remove_dir_all(&root);
}

// ── tiered cache pricing ───────────────────────────────────────────────

/// Every wire reports cache reads and writes as their own usage buckets
/// (input stays cache-exclusive), and a row's tiers default from its
/// cache mode — so a cache read bills at 0.1× input, never 1.0×.
#[tokio::test]
async fn usage_buckets_and_price_tiers_feed_tiered_cache_pricing() {
    use ka_dialect::dialects::{Cache, Price};
    let (addr, _cap) = serve_sse(ANTHROPIC_BASIC).await;
    let events = collect(
        &AnthropicMessages::new(),
        request(dialect_for("anthropic_messages", addr, ""), ""),
    )
    .await;
    let StreamEvent::Finished {
        usage: anthropic, ..
    } = events.last().unwrap()
    else {
        panic!("{events:?}")
    };
    // 25 uncached, 10 read, 5 written: three buckets, never one sum
    assert_eq!(
        (anthropic.input, anthropic.cache_read, anthropic.cache_write),
        (25, 10, 5)
    );
    let (addr, _cap) = serve_sse(OPENAI_BASIC).await;
    let events = collect(
        &OpenaiChat::new(),
        request(dialect_for("openai_chat", addr, ""), ""),
    )
    .await;
    let StreamEvent::Finished { usage: chat, .. } = events.last().unwrap() else {
        panic!("{events:?}")
    };
    assert_eq!(
        (chat.input, chat.cache_read),
        (8, 4),
        "cached tokens leave the input bucket"
    );
    let (addr, _cap) = serve_sse(RESPONSES_BASIC).await;
    let events = collect(
        &OpenaiResponses::new(),
        request(dialect_for("openai_responses", addr, ""), ""),
    )
    .await;
    let StreamEvent::Finished {
        usage: responses, ..
    } = events.last().unwrap()
    else {
        panic!("{events:?}")
    };
    assert_eq!((responses.input, responses.cache_read), (8, 4));

    // tier defaults: Anthropic's 0.1× read / 1.25× write, key caching's
    // 0.1× read / 1.0× write; a published tier always wins
    let base = Price {
        input_per_mtok: 2.0,
        output_per_mtok: 10.0,
        ..Price::default()
    };
    assert!((base.cache_read_rate() - 0.2).abs() < 1e-12);
    assert!((base.cache_write_rate(Cache::Control) - 2.5).abs() < 1e-12);
    assert!((base.cache_write_rate(Cache::Key) - 2.0).abs() < 1e-12);
    let sonnet = Catalog::embedded()
        .get("anthropic/claude-sonnet-5")
        .unwrap()
        .price;
    assert_eq!(sonnet.cache_read_per_mtok, Some(0.2));
    assert_eq!(sonnet.cache_read_rate(), 0.2);
    assert_eq!(sonnet.cache_write_rate(Cache::Control), 2.5);
}

/// Structured output: an unnormalizable schema ($ref) rides with
/// strict = false and unchanged — an invalid strict request is never
/// emitted.
#[tokio::test]
async fn structured_output_skips_strict_for_unnormalizable_schema() {
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let req = request_with_schema(
        request(dialect, ""),
        serde_json::json!({
            "type": "object",
            "properties": { "a": { "$ref": "#/definitions/x" } }
        }),
    );
    let _ = collect(&OpenaiChat::new(), req).await;
    let raw = captured.lock().clone().unwrap();
    let body: serde_json::Value =
        serde_json::from_str(raw.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let js = &body["response_format"]["json_schema"];
    assert_eq!(
        js["strict"],
        serde_json::json!(false),
        "strict must be skipped"
    );
    assert_eq!(
        js["schema"]["properties"]["a"]["$ref"],
        serde_json::json!("#/definitions/x"),
        "original schema rides unchanged"
    );
}

// ═════════════════════════════════ WP-09 · Gemini / Bedrock / Azure ══════

const GEMINI_BASIC: &str = r#"
data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}

"#;

const GEMINI_TOOL_STREAM: &str = r#"
data: {"candidates":[{"content":{"role":"model","parts":[{"text":"pondering","thought":true,"thoughtSignature":"sig-thought-1"}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hel"}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"text":"lo"}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read","args":{"path":"src/x.rs"}},"thoughtSignature":"sig-call-1"}]}}]}

data: {"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":18,"cachedContentTokenCount":40,"thoughtsTokenCount":5,"totalTokenCount":143}}

"#;

const GEMINI_MALFORMED: &str = r#"
data: {"candidates":[{"content":{"role":"model","parts":[{"text":"good"}]}}]}

data: !!not-json!!

data: {"candidates":[{"content":{"role":"model","parts":[{"text":" after"}]},"finishReason":"STOP"}]}

"#;

const GEMINI_TRUNCATED: &str = r#"
data: {"candidates":[{"content":{"role":"model","parts":[{"text":"partial"}]}}]}

"#;

const GEMINI_SAFETY: &str = r#"
data: {"candidates":[{"content":{"role":"model","parts":[]},"finishReason":"SAFETY"}]}

"#;

const GEMINI_ERROR_EVENT: &str = r#"
data: {"error":{"code":429,"message":"quota exhausted","status":"RESOURCE_EXHAUSTED"}}

"#;

const GEMINI_DIALECT_EXTRA: &str = "max_output = 16000\nefforts = [\"low\", \"medium\", \"high\"]\ninput = [\"text\", \"image\"]\n[dialects.\"test/m\".effort_budgets]\nlow = 1024\nmedium = 4096\nhigh = 12000\n";

#[tokio::test]
async fn gemini_stream_thought_signature_tool_usage_and_replay() {
    let (addr, captured) = serve_sse(GEMINI_TOOL_STREAM).await;
    let dialect = dialect_for("google_gemini", addr, GEMINI_DIALECT_EXTRA);
    let mut req = request(dialect.clone(), "sys prompt");
    req.effort = Some("high".into());
    let events = collect(&GoogleGemini::new(), req).await;

    let raw = captured.lock().clone().expect("request captured");
    let first = raw.lines().next().unwrap();
    assert!(
        first.starts_with("POST /v1/v1beta/models/m:streamGenerateContent?alt=sse "),
        "{first}"
    );
    let headers = header_lines(&raw);
    assert!(
        headers.iter().any(|l| l == "x-goog-api-key: k-test-token"),
        "{raw}"
    );
    let body = body_of(&raw);
    assert_eq!(
        body["systemInstruction"],
        serde_json::json!({"parts":[{"text":"sys prompt"}]})
    );
    assert_eq!(
        body["contents"][0],
        serde_json::json!({"role":"user","parts":[{"text":"hi"}]})
    );
    assert_eq!(body["generationConfig"]["maxOutputTokens"], 16000);
    assert_eq!(
        body["generationConfig"]["thinkingConfig"],
        serde_json::json!({"includeThoughts": true, "thinkingBudget": 12000})
    );

    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Thought(t) if t == "pondering")),
        "{events:?}"
    );
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hello");
    let blocks: Vec<serde_json::Value> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningBlock(b) => Some(b.clone()),
            _ => None,
        })
        .collect();
    let call = events
        .iter()
        .find_map(|e| match e {
            StreamEvent::Call(c) => Some(c.clone()),
            _ => None,
        })
        .expect("tool call");
    assert_eq!(call.tool, "read");
    assert_eq!(call.arguments, serde_json::json!({"path": "src/x.rs"}));
    assert_eq!(
        blocks,
        vec![
            serde_json::json!({
                "type": "gemini_thinking",
                "text": "pondering",
                "thoughtSignature": "sig-thought-1",
            }),
            serde_json::json!({
                "type": "gemini_tool_signature",
                "call_id": call.id,
                "tool": "read",
                "thoughtSignature": "sig-call-1",
            }),
        ]
    );
    let StreamEvent::Finished { usage, .. } = events.last().unwrap() else {
        panic!("expected Finished: {events:?}");
    };
    assert_eq!(usage.input, 80);
    assert_eq!(usage.output, 23);
    assert_eq!(usage.cache_read, 40);

    // Follow-up turn: both thoughtSignature values replay verbatim on their
    // matching thought / functionCall parts, and the tool result maps back
    // to the function name via the assistant call id.
    let (addr, captured) = serve_sse(GEMINI_BASIC).await;
    let dialect = dialect_for("google_gemini", addr, GEMINI_DIALECT_EXTRA);
    let mut assistant = call_msg("Hello", &call.id, "read", call.arguments.clone());
    assistant.reasoning_blocks = blocks;
    let mut req = request(dialect, "sys prompt");
    req.effort = Some("high".into());
    req.messages = vec![
        plain_msg(TurnRole::User, "look"),
        assistant,
        result_msg(&call.id, "file contents"),
    ];
    let events = collect(&GoogleGemini::new(), req).await;
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "{events:?}"
    );
    let body = body_of(&captured.lock().clone().unwrap());
    let contents = body["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 3, "{contents:?}");
    assert_eq!(contents[1]["role"], "model");
    let parts = contents[1]["parts"].as_array().unwrap();
    assert_eq!(
        parts[0],
        serde_json::json!({
            "thought": true,
            "text": "pondering",
            "thoughtSignature": "sig-thought-1",
        })
    );
    assert_eq!(parts[1], serde_json::json!({"text": "Hello"}));
    assert_eq!(parts[2]["functionCall"]["name"], "read");
    assert_eq!(
        parts[2]["functionCall"]["args"],
        serde_json::json!({"path": "src/x.rs"})
    );
    assert_eq!(parts[2]["thoughtSignature"], "sig-call-1");
    assert_eq!(contents[2]["role"], "user");
    let fr = &contents[2]["parts"][0]["functionResponse"];
    assert_eq!(fr["name"], "read");
    assert_eq!(fr["response"]["content"], "file contents");
}

#[tokio::test]
async fn gemini_request_shapes_system_tools_inline_images_pdf_and_schema() {
    use ka_dialect::ImagePart;
    use ka_dialect::speaker::ToolSpec;

    let (addr, captured) = serve_sse(GEMINI_BASIC).await;
    let dialect = dialect_for(
        "google_gemini",
        addr,
        "input = [\"text\", \"image\"]\nmax_output = 4096\n",
    );
    let schema = serde_json::json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "path": { "type": "string" },
            "opt": { "type": ["string", "null"] }
        },
        "required": ["path"]
    });
    let mut req = request(dialect, "sys prompt");
    req.tools = vec![ToolSpec {
        name: "read".into(),
        description: "read a file".into(),
        parameters: schema.clone(),
    }];
    req.schema = Some(schema);
    req.messages = vec![TurnMessage::user_with_images(
        "look at these",
        vec![
            ImagePart {
                data: PNG_B64.into(),
                media_type: "image/png".into(),
            },
            ImagePart {
                data: "JVBERi0xLjQ=".into(),
                media_type: "application/pdf".into(),
            },
        ],
    )];
    let events = collect(&GoogleGemini::new(), req).await;
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "{events:?}"
    );
    let body = body_of(&captured.lock().clone().unwrap());
    assert_eq!(
        body["systemInstruction"],
        serde_json::json!({"parts":[{"text":"sys prompt"}]})
    );
    let parts = body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts[0], serde_json::json!({"text":"look at these"}));
    assert_eq!(
        parts[1],
        serde_json::json!({
            "inlineData": {"mimeType":"image/png","data": PNG_B64}
        })
    );
    assert_eq!(
        parts[2],
        serde_json::json!({
            "inlineData": {"mimeType":"application/pdf","data":"JVBERi0xLjQ="}
        })
    );
    let decl = &body["tools"][0]["functionDeclarations"][0];
    assert_eq!(decl["name"], "read");
    assert!(decl["parameters"].get("$schema").is_none(), "{decl}");
    assert!(
        decl["parameters"].get("additionalProperties").is_none(),
        "{decl}"
    );
    assert_eq!(
        decl["parameters"]["properties"]["opt"],
        serde_json::json!({"type":"string","nullable":true})
    );
    assert_eq!(
        body["generationConfig"]["responseMimeType"],
        "application/json"
    );
    assert!(
        body["generationConfig"]["responseSchema"]
            .get("$schema")
            .is_none()
    );
    assert!(
        body["generationConfig"]
            .get("responseSchema")
            .unwrap()
            .get("additionalProperties")
            .is_none()
    );
    assert_eq!(body["generationConfig"]["maxOutputTokens"], 4096);
    assert!(body["generationConfig"].get("thinkingConfig").is_none());
}

#[tokio::test]
async fn gemini_vision_gate_and_malformed_truncated_safety_error_paths() {
    // vision gate refuses image turns on a text-only dialect
    let (addr, _cap) = serve_sse(GEMINI_BASIC).await;
    let dialect = dialect_for("google_gemini", addr, "");
    let mut req = request(dialect, "");
    req.messages = vec![TurnMessage::user_with_images(
        "img",
        vec![ka_dialect::ImagePart {
            data: PNG_B64.into(),
            media_type: "image/png".into(),
        }],
    )];
    let events = collect(&GoogleGemini::new(), req).await;
    assert!(
        matches!(
            events.last(),
            Some(StreamEvent::Failed {
                class: ka_protocol::ErrorClass::Unsupported,
                retryable: false,
                ..
            })
        ),
        "{events:?}"
    );

    // malformed chunks are dropped, streaming continues to Finished
    let (addr, _cap) = serve_sse(GEMINI_MALFORMED).await;
    let dialect = dialect_for("google_gemini", addr, "");
    let events = collect(&GoogleGemini::new(), request(dialect, "")).await;
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "good after");
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));

    // cut before finishReason -> retryable
    let (addr, _cap) = serve_sse(GEMINI_TRUNCATED).await;
    let dialect = dialect_for("google_gemini", addr, "");
    let events = collect(&GoogleGemini::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("finishReason"), "{message}"),
        other => panic!("expected retryable truncation failure, got {other:?}"),
    }

    // safety finishReason -> non-retryable refusal
    let (addr, _cap) = serve_sse(GEMINI_SAFETY).await;
    let dialect = dialect_for("google_gemini", addr, "");
    let events = collect(&GoogleGemini::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Protocol,
            retryable: false,
            message,
        }) => assert!(message.contains("SAFETY"), "{message}"),
        other => panic!("expected safety refusal, got {other:?}"),
    }

    // mid-stream RESOURCE_EXHAUSTED error event -> retryable network failure
    let (addr, _cap) = serve_sse(GEMINI_ERROR_EVENT).await;
    let dialect = dialect_for("google_gemini", addr, "");
    let events = collect(&GoogleGemini::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("quota"), "{message}"),
        other => panic!("expected retryable stream error, got {other:?}"),
    }
}

// ── Bedrock fixtures: binary AWS EventStream frames ──────────────────────

fn test_crc32(data: &[u8]) -> u32 {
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

fn eventstream_frame(headers: &[(&str, &str)], payload: &[u8]) -> Vec<u8> {
    let mut header_bytes = Vec::new();
    for (name, value) in headers {
        let name = name.as_bytes();
        let value = value.as_bytes();
        header_bytes.push(name.len() as u8);
        header_bytes.extend_from_slice(name);
        header_bytes.push(7); // string header value
        header_bytes.extend_from_slice(&(value.len() as u16).to_be_bytes());
        header_bytes.extend_from_slice(value);
    }
    let total = 16 + header_bytes.len() + payload.len();
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(&(total as u32).to_be_bytes());
    frame.extend_from_slice(&(header_bytes.len() as u32).to_be_bytes());
    let prelude_crc = test_crc32(&frame[..8]);
    frame.extend_from_slice(&prelude_crc.to_be_bytes());
    frame.extend_from_slice(&header_bytes);
    frame.extend_from_slice(payload);
    let message_crc = test_crc32(&frame);
    frame.extend_from_slice(&message_crc.to_be_bytes());
    frame
}

fn event_frame(event_type: &str, payload: serde_json::Value) -> Vec<u8> {
    let text = payload.to_string();
    eventstream_frame(
        &[
            (":event-type", event_type),
            (":content-type", "application/json"),
            (":message-type", "event"),
        ],
        text.as_bytes(),
    )
}

fn exception_frame(kind: &str, message: &str) -> Vec<u8> {
    eventstream_frame(
        &[
            (":message-type", "exception"),
            (":exception-type", kind),
            (":error-message", message),
        ],
        b"{}",
    )
}

fn bedrock_fixture() -> Vec<u8> {
    let frames = [
        event_frame("messageStart", serde_json::json!({"role":"assistant"})),
        event_frame(
            "contentBlockStart",
            serde_json::json!({"contentBlockIndex":0,"start":{}}),
        ),
        event_frame(
            "contentBlockDelta",
            serde_json::json!({"contentBlockIndex":0,"delta":{"text":"Hel"}}),
        ),
        event_frame(
            "contentBlockDelta",
            serde_json::json!({"contentBlockIndex":0,"delta":{"text":"lo"}}),
        ),
        event_frame(
            "contentBlockStop",
            serde_json::json!({"contentBlockIndex":0}),
        ),
        event_frame(
            "contentBlockStart",
            serde_json::json!({
                "contentBlockIndex":1,
                "start":{"toolUse":{"toolUseId":"toolu_b1","name":"read"}}
            }),
        ),
        event_frame(
            "contentBlockDelta",
            serde_json::json!({
                "contentBlockIndex":1,
                "delta":{"toolUse":{"input":"{\"path\":"}}
            }),
        ),
        event_frame(
            "contentBlockDelta",
            serde_json::json!({
                "contentBlockIndex":1,
                "delta":{"toolUse":{"input":"\"src/b.rs\"}"}}
            }),
        ),
        event_frame(
            "contentBlockStop",
            serde_json::json!({"contentBlockIndex":1}),
        ),
        event_frame("messageStop", serde_json::json!({"stopReason":"tool_use"})),
        event_frame(
            "metadata",
            serde_json::json!({
                "usage": {
                    "inputTokens": 50,
                    "outputTokens": 12,
                    "cacheReadInputTokens": 20,
                    "cacheWriteInputTokens": 5
                }
            }),
        ),
    ];
    let mut bytes = Vec::new();
    for frame in frames {
        bytes.extend_from_slice(&frame);
    }
    bytes
}

fn bedrock_text_fixture() -> Vec<u8> {
    let frames = [
        event_frame("messageStart", serde_json::json!({"role":"assistant"})),
        event_frame(
            "contentBlockStart",
            serde_json::json!({"contentBlockIndex":0,"start":{}}),
        ),
        event_frame(
            "contentBlockDelta",
            serde_json::json!({"contentBlockIndex":0,"delta":{"text":"ok"}}),
        ),
        event_frame(
            "contentBlockStop",
            serde_json::json!({"contentBlockIndex":0}),
        ),
        event_frame("messageStop", serde_json::json!({"stopReason":"end_turn"})),
        event_frame(
            "metadata",
            serde_json::json!({"usage":{"inputTokens":5,"outputTokens":1}}),
        ),
    ];
    let mut bytes = Vec::new();
    for frame in frames {
        bytes.extend_from_slice(&frame);
    }
    bytes
}

/// Serve one binary HTTP response to the wire's own `POST`, capturing the
/// request text. Stray connections are answered `404` and skipped.
async fn serve_bytes(response: Vec<u8>) -> (std::net::SocketAddr, Arc<Mutex<Option<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let captured: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cap = captured.clone();
    tokio::spawn(async move {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                let read =
                    tokio::time::timeout(std::time::Duration::from_secs(10), sock.read(&mut tmp))
                        .await;
                let Ok(Ok(n)) = read else {
                    break;
                };
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if request_complete(&buf) {
                    break;
                }
            }
            if !buf.starts_with(b"POST ") {
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                let _ = sock.shutdown().await;
                continue;
            }
            *cap.lock() = Some(String::from_utf8_lossy(&buf).into_owned());
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response.len()
            );
            let _ = sock.write_all(head.as_bytes()).await;
            let _ = sock.write_all(&response).await;
            let _ = sock.shutdown().await;
            return;
        }
    });
    (addr, captured)
}

#[test]
fn bedrock_sigv4_known_answer_vector() {
    use ka_dialect::wire_bedrock::{
        canonical_request, compute_signature, sha256_hex, sign_v4, string_to_sign,
    };
    let headers = vec![
        ("Host".to_string(), "example.amazonaws.com".to_string()),
        ("X-Amz-Date".to_string(), "20150830T123600Z".to_string()),
    ];
    let payload_hash = sha256_hex(b"");
    assert_eq!(
        payload_hash,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let (canonical, signed_headers) = canonical_request("GET", "/", "", &headers, &payload_hash);
    assert_eq!(signed_headers, "host;x-amz-date");
    assert_eq!(
        canonical,
        "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    let scope = "20150830/us-east-1/service/aws4_request";
    let sts = string_to_sign("20150830T123600Z", scope, &canonical);
    assert_eq!(
        sts,
        "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63"
    );
    let signature = compute_signature(
        "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        "20150830",
        "us-east-1",
        "service",
        &sts,
    );
    assert_eq!(
        signature,
        "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
    );

    // The full Bedrock signer emits the canonical signed-header set and
    // the session token header with the same deterministic timestamp.
    let signed = sign_v4(
        "POST",
        "bedrock-runtime.us-east-1.amazonaws.com",
        "/model/anthropic.claude-sonnet-4-6-v1%3A0/converse-stream",
        "",
        "application/json",
        br#"{"x":1}"#,
        "us-east-1",
        "bedrock",
        "20150830T123600Z",
        "AKIDEXAMPLE",
        "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        Some("session-token"),
    )
    .unwrap();
    let get = |name: &str| {
        signed
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(get("x-amz-date"), Some("20150830T123600Z"));
    assert_eq!(get("x-amz-security-token"), Some("session-token"));
    let auth = get("authorization").unwrap();
    assert!(
        auth.starts_with(
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/bedrock/aws4_request, SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token, Signature="
        ),
        "{auth}"
    );
    assert_eq!(auth.rsplit("Signature=").next().unwrap().len(), 64);
}

#[test]
fn bedrock_eventstream_decoder_handles_byte_by_byte_chunks() {
    use ka_dialect::wire_bedrock::EventStreamDecoder;
    let bytes = bedrock_fixture();
    let mut decoder = EventStreamDecoder::new();
    let mut messages = Vec::new();
    for byte in bytes {
        messages.extend(decoder.feed(&[byte]).unwrap());
    }
    decoder.finish().unwrap();
    assert_eq!(messages.len(), 11, "{messages:?}");
    assert_eq!(messages[0].header(":event-type"), Some("messageStart"));
    assert_eq!(messages[9].header(":event-type"), Some("messageStop"));
    assert_eq!(messages[10].header(":event-type"), Some("metadata"));
    assert_eq!(
        messages[10].header(":content-type"),
        Some("application/json")
    );
}

#[tokio::test]
async fn bedrock_converse_stream_fixture_text_tool_usage_and_cache_tokens() {
    let (addr, captured) = serve_bytes(bedrock_fixture()).await;
    let dialect = dialect_for(
        "aws_bedrock",
        addr,
        "api_key_env = \"AWS_BEARER_TOKEN_BEDROCK\"\nmax_output = 2048\n",
    );
    let events = collect(&AwsBedrock::new(), request(dialect, "sys prompt")).await;
    let raw = captured.lock().clone().expect("request captured");
    assert!(
        raw.starts_with("POST /v1/model/m/converse-stream "),
        "{raw}"
    );
    let headers = header_lines(&raw);
    assert!(
        headers
            .iter()
            .any(|l| l == "authorization: bearer k-test-token"),
        "{raw}"
    );
    let body = body_of(&raw);
    assert_eq!(
        body["system"],
        serde_json::json!([
            {"text":"sys prompt"},
            {"cachePoint":{"type":"default"}}
        ])
    );
    assert_eq!(
        body["messages"][0],
        serde_json::json!({
            "role":"user",
            "content":[
                {"text":"hi"},
                {"cachePoint":{"type":"default"}}
            ]
        })
    );
    assert_eq!(
        body["inferenceConfig"],
        serde_json::json!({"maxTokens":2048})
    );

    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Hello");
    let call = events
        .iter()
        .find_map(|e| match e {
            StreamEvent::Call(c) => Some(c.clone()),
            _ => None,
        })
        .expect("tool call");
    assert_eq!(call.id, "toolu_b1");
    assert_eq!(call.tool, "read");
    assert_eq!(call.arguments, serde_json::json!({"path":"src/b.rs"}));
    let StreamEvent::Finished { stop, usage } = events.last().unwrap() else {
        panic!("expected Finished: {events:?}");
    };
    assert_eq!(*stop, ka_protocol::Stop::Done);
    assert_eq!(usage.input, 50);
    assert_eq!(usage.output, 12);
    assert_eq!(usage.cache_read, 20);
    assert_eq!(usage.cache_write, 5);
}

#[tokio::test]
async fn bedrock_request_shapes_tools_images_history_and_thinking() {
    use ka_dialect::ImagePart;
    let (addr, captured) = serve_bytes(bedrock_text_fixture()).await;
    let extra = "wire_model = \"anthropic.claude-sonnet-4-6-v1:0\"\napi_key_env = \"AWS_BEARER_TOKEN_BEDROCK\"\nmax_output = 2048\nefforts = [\"low\", \"medium\", \"high\"]\ninput = [\"text\", \"image\"]\n[dialects.\"test/m\".effort_budgets]\nhigh = 1500\n";
    let dialect = dialect_for("aws_bedrock", addr, extra);
    let mut req = request(dialect, "sys prompt");
    req.effort = Some("high".into());
    req.tools = vec![spec("read")];
    let mut assistant = call_msg(
        "checking",
        "toolu_1",
        "read",
        serde_json::json!({"path":"a"}),
    );
    assistant.thinking = Some("pondering".into());
    req.messages = vec![
        TurnMessage::user_with_images(
            "look",
            vec![
                ImagePart {
                    data: PNG_B64.into(),
                    media_type: "image/png".into(),
                },
                ImagePart {
                    data: "JVBERi0xLjQ=".into(),
                    media_type: "application/pdf".into(),
                },
            ],
        ),
        assistant,
        result_msg("toolu_1", "data"),
    ];
    let events = collect(&AwsBedrock::new(), req).await;
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "{events:?}"
    );
    let raw = captured.lock().clone().unwrap();
    assert!(
        raw.starts_with("POST /v1/model/anthropic.claude-sonnet-4-6-v1%3A0/converse-stream "),
        "{raw}"
    );
    let body = body_of(&raw);
    assert_eq!(
        body["system"].as_array().unwrap().last().unwrap(),
        &serde_json::json!({"cachePoint":{"type":"default"}})
    );
    let m0 = body["messages"][0]["content"].as_array().unwrap();
    assert_eq!(m0[0], serde_json::json!({"text":"look"}));
    assert_eq!(
        m0[1],
        serde_json::json!({
            "image":{"format":"png","source":{"bytes": PNG_B64}}
        })
    );
    assert_eq!(
        m0[2],
        serde_json::json!({
            "document":{"name":"document","format":"pdf","source":{"bytes":"JVBERi0xLjQ="}}
        })
    );
    let m1 = body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(m1[0], serde_json::json!({"text":"checking"}));
    assert_eq!(
        m1[1],
        serde_json::json!({
            "toolUse":{"toolUseId":"toolu_1","name":"read","input":{"path":"a"}}
        })
    );
    let m2 = body["messages"][2]["content"].as_array().unwrap();
    assert_eq!(
        m2[0],
        serde_json::json!({
            "toolResult":{"toolUseId":"toolu_1","content":[{"text":"data"}]}
        })
    );
    assert_eq!(
        m2.last().unwrap(),
        &serde_json::json!({"cachePoint":{"type":"default"}})
    );
    let tools = body["toolConfig"]["tools"].as_array().unwrap();
    assert_eq!(tools[0]["toolSpec"]["name"], "read");
    assert_eq!(
        tools[0]["toolSpec"]["inputSchema"]["json"],
        serde_json::json!({"type":"object","properties":{}})
    );
    assert_eq!(
        tools.last().unwrap(),
        &serde_json::json!({"cachePoint":{"type":"default"}})
    );
    assert_eq!(
        body["additionalModelRequestFields"],
        serde_json::json!({"thinking":{"type":"enabled","budget_tokens":1500}})
    );
}

#[tokio::test]
async fn bedrock_exception_truncated_crc_and_malformed_frame_paths() {
    // throttling exception frame -> retryable network failure
    let (addr, _cap) = serve_bytes(exception_frame("ThrottlingException", "slow down")).await;
    let dialect = dialect_for("aws_bedrock", addr, "");
    let events = collect(&AwsBedrock::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("ThrottlingException"), "{message}"),
        other => panic!("expected retryable exception, got {other:?}"),
    }

    // incomplete frame at EOF -> retryable network failure
    let mut truncated = bedrock_fixture();
    truncated.truncate(20);
    let (addr, _cap) = serve_bytes(truncated).await;
    let dialect = dialect_for("aws_bedrock", addr, "");
    let events = collect(&AwsBedrock::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("truncated"), "{message}"),
        other => panic!("expected truncation failure, got {other:?}"),
    }

    // corrupted message CRC -> non-retryable protocol failure
    let mut corrupt = event_frame("messageStop", serde_json::json!({"stopReason":"end_turn"}));
    let len = corrupt.len();
    corrupt[len - 5] ^= 0xFF;
    let (addr, _cap) = serve_bytes(corrupt).await;
    let dialect = dialect_for("aws_bedrock", addr, "");
    let events = collect(&AwsBedrock::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Protocol,
            retryable: false,
            message,
        }) => assert!(message.contains("CRC"), "{message}"),
        other => panic!("expected CRC failure, got {other:?}"),
    }

    // malformed JSON event payload dropped; later well-formed frames finish
    let mut bytes = Vec::new();
    bytes.extend(eventstream_frame(
        &[
            (":event-type", "contentBlockDelta"),
            (":message-type", "event"),
        ],
        b"!!not json!!",
    ));
    bytes.extend(event_frame(
        "contentBlockStart",
        serde_json::json!({"contentBlockIndex":0,"start":{}}),
    ));
    bytes.extend(event_frame(
        "contentBlockDelta",
        serde_json::json!({"contentBlockIndex":0,"delta":{"text":"ok"}}),
    ));
    bytes.extend(event_frame(
        "contentBlockStop",
        serde_json::json!({"contentBlockIndex":0}),
    ));
    bytes.extend(event_frame(
        "messageStop",
        serde_json::json!({"stopReason":"end_turn"}),
    ));
    let (addr, _cap) = serve_bytes(bytes).await;
    let dialect = dialect_for("aws_bedrock", addr, "");
    let events = collect(&AwsBedrock::new(), request(dialect, "")).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Text(t) if t == "ok")),
        "{events:?}"
    );
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));

    // no messageStop -> retryable truncation failure
    let (addr, _cap) = serve_bytes(event_frame(
        "contentBlockDelta",
        serde_json::json!({"contentBlockIndex":0,"delta":{"text":"partial"}}),
    ))
    .await;
    let dialect = dialect_for("aws_bedrock", addr, "");
    let events = collect(&AwsBedrock::new(), request(dialect, "")).await;
    match events.last() {
        Some(StreamEvent::Failed {
            class: ka_protocol::ErrorClass::Network,
            retryable: true,
            message,
        }) => assert!(message.contains("messageStop"), "{message}"),
        other => panic!("expected messageStop truncation, got {other:?}"),
    }
}

// ── Azure OpenAI / Foundry ──────────────────────────────────────────────

#[tokio::test]
async fn azure_api_key_header_and_api_version_query_ride_every_wire() {
    for wire in ["openai_chat", "openai_responses", "anthropic_messages"] {
        let (addr, captured) = match wire {
            "openai_chat" => serve_sse(ANY_SSE).await,
            "openai_responses" => serve_sse(RESPONSES_BASIC).await,
            _ => serve_sse(ANTHROPIC_ANY_SSE).await,
        };
        let dialect = dialect_for(
            wire,
            addr,
            "[dialects.\"test/m\".flags]\nauth_header = \"api-key\"\napi_version = \"2025-04-01-preview\"\n",
        );
        let events = match wire {
            "openai_chat" => collect(&OpenaiChat::new(), request(dialect, "")).await,
            "openai_responses" => collect(&OpenaiResponses::new(), request(dialect, "")).await,
            _ => collect(&AnthropicMessages::new(), request(dialect, "")).await,
        };
        assert!(
            matches!(events.last(), Some(StreamEvent::Finished { .. })),
            "{wire}: {events:?}"
        );
        let raw = captured.lock().clone().expect("request captured");
        let first = raw.lines().next().unwrap();
        assert!(
            first.contains("?api-version=2025-04-01-preview "),
            "{wire}: {first}"
        );
        let headers = header_lines(&raw);
        assert!(
            headers.iter().any(|l| l == "api-key: k-test-token"),
            "{wire}: {raw}"
        );
        assert!(
            !raw.to_ascii_lowercase().contains("authorization:"),
            "{wire}: {raw}"
        );
        assert!(
            !raw.to_ascii_lowercase().contains("x-api-key:"),
            "{wire}: {raw}"
        );
    }
}

#[tokio::test]
async fn azure_entra_jwt_rides_bearer_and_vendor_detection_uses_api_key() {
    // an Entra-issued JWT must ride Authorization: Bearer even with
    // auth_header = "api-key"
    let jwt = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJrYSJ9.c2lnbmF0dXJl";
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for(
        "openai_chat",
        addr,
        "[dialects.\"test/m\".flags]\nauth_header = \"api-key\"\napi_version = \"2025-04-01-preview\"\n",
    );
    let mut req = request(dialect, "");
    req.token = Some(jwt.into());
    let events = collect(&OpenaiChat::new(), req).await;
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
    let raw = captured.lock().clone().unwrap();
    let headers = header_lines(&raw);
    assert!(
        headers
            .iter()
            .any(|l| l == &format!("authorization: bearer {}", jwt.to_ascii_lowercase())),
        "{raw}"
    );
    assert!(!headers.iter().any(|l| l.starts_with("api-key:")), "{raw}");

    // vendor `azure`/`azure-foundry` triggers api-key even without flags
    let (addr, captured) = serve_sse(OPENAI_BASIC).await;
    let dialect = dialect_for("openai_chat", addr, "");
    let mut req = request(dialect, "");
    req.model_id = "azure/deployment".into();
    let events = collect(&OpenaiChat::new(), req).await;
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
    let raw = captured.lock().clone().unwrap();
    let headers = header_lines(&raw);
    assert!(
        headers.iter().any(|l| l == "api-key: k-test-token"),
        "{raw}"
    );
    assert!(!raw.to_ascii_lowercase().contains("api-version="), "{raw}");
}

#[test]
fn azure_provider_metadata_and_catalog_flags() {
    use ka_dialect::providers;
    let azure = providers::find("azure").expect("azure provider");
    assert_eq!(azure.key_env, Some("AZURE_OPENAI_API_KEY"));
    assert_eq!(azure.base_url_env, Some("AZURE_OPENAI_ENDPOINT"));
    let d = providers::synthetic_dialect(azure, "deployment");
    assert_eq!(d.api_key_env.as_deref(), Some("AZURE_OPENAI_API_KEY"));
    assert_eq!(d.flags.auth_header.as_deref(), Some("api-key"));
    assert_eq!(d.flags.api_version.as_deref(), Some("2025-04-01-preview"));

    let foundry = providers::find("azure-foundry").expect("azure-foundry provider");
    assert_eq!(foundry.key_env, Some("AZURE_FOUNDRY_API_KEY"));
    assert_eq!(foundry.base_url_env, Some("AZURE_FOUNDRY_ENDPOINT"));
    let d = providers::synthetic_dialect(foundry, "deployment");
    assert_eq!(d.api_key_env.as_deref(), Some("AZURE_FOUNDRY_API_KEY"));
    assert_eq!(d.flags.auth_header.as_deref(), Some("api-key"));

    // endpoint recognition + Entra token shape helpers
    assert!(providers::is_azure_endpoint(
        "https://res.openai.azure.com/openai/v1",
        "custom"
    ));
    assert!(providers::is_azure_endpoint(
        "https://res.services.ai.azure.com/openai/v1",
        "custom"
    ));
    assert!(!providers::is_azure_endpoint(
        "https://api.openai.com/v1",
        "openai"
    ));
    assert!(providers::is_entra_token(
        "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJrYSJ9.sig"
    ));
    assert!(!providers::is_entra_token("sk-plain-key"));
    let catalog = Catalog::parse(
        "[dialects.\"azure/deploy\"]\nwire = \"openai_chat\"\nbase_url = \"https://res.openai.azure.com/openai/v1\"\n[dialects.\"azure/deploy\".flags]\nauth_header = \"api-key\"\napi_version = \"2025-04-01-preview\"\n",
    )
    .unwrap();
    let d = catalog.get("azure/deploy").unwrap();
    let (header, prefix) = providers::auth_header_for(
        "authorization",
        d,
        "https://res.openai.azure.com/openai/v1",
        "azure",
        "sk-key",
    );
    assert_eq!((header, prefix), ("api-key", ""));
    assert_eq!(
        providers::with_api_version(
            "https://res.openai.azure.com/openai/v1/chat/completions".to_string(),
            d
        ),
        "https://res.openai.azure.com/openai/v1/chat/completions?api-version=2025-04-01-preview"
    );
    assert_eq!(
        providers::with_api_version("https://x/y?foo=1".to_string(), d),
        "https://x/y?foo=1&api-version=2025-04-01-preview"
    );
}

#[test]
fn google_provider_registry_uses_the_native_gemini_wire() {
    use ka_dialect::providers;
    let p = providers::find("google").expect("google provider");
    assert_eq!(p.wire, ka_dialect::Wire::GoogleGemini);
    assert_eq!(p.base_url, "https://generativelanguage.googleapis.com");
    let d = providers::synthetic_dialect(p, "gemini-2.5-pro");
    assert_eq!(d.wire, ka_dialect::Wire::GoogleGemini);
}

// ------------------------------------------------- websocket transport

/// One accepted TCP connection with a tiny buffered reader so the fixtures
/// can parse HTTP heads and RFC 6455 frames off the same socket.
struct FixtureConn {
    sock: tokio::net::TcpStream,
    buf: Vec<u8>,
}

impl FixtureConn {
    fn new(sock: tokio::net::TcpStream) -> Self {
        Self {
            sock,
            buf: Vec::new(),
        }
    }

    async fn fill(&mut self) -> bool {
        let mut tmp = [0u8; 8192];
        let read =
            tokio::time::timeout(std::time::Duration::from_secs(5), self.sock.read(&mut tmp)).await;
        match read {
            Ok(Ok(n)) if n > 0 => {
                self.buf.extend_from_slice(&tmp[..n]);
                true
            }
            _ => false,
        }
    }

    async fn read_exact_n(&mut self, n: usize) -> Option<Vec<u8>> {
        while self.buf.len() < n {
            if !self.fill().await {
                return None;
            }
        }
        Some(self.buf.drain(..n).collect())
    }

    async fn read_http_head(&mut self) -> Option<String> {
        loop {
            if let Some(pos) = self.buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head: Vec<u8> = self.buf.drain(..pos + 4).collect();
                return String::from_utf8(head).ok();
            }
            if !self.fill().await {
                return None;
            }
        }
    }

    async fn read_client_frame(&mut self) -> Option<(bool, u8, Vec<u8>)> {
        let head = self.read_exact_n(2).await?;
        let fin = head[0] & 0x80 != 0;
        let opcode = head[0] & 0x0f;
        let masked = head[1] & 0x80 != 0;
        let len_code = head[1] & 0x7f;
        let len = if len_code < 126 {
            len_code as usize
        } else if len_code == 126 {
            let bytes: [u8; 2] = self.read_exact_n(2).await?.try_into().unwrap();
            u16::from_be_bytes(bytes) as usize
        } else {
            let bytes: [u8; 8] = self.read_exact_n(8).await?.try_into().unwrap();
            u64::from_be_bytes(bytes) as usize
        };
        let mask = if masked {
            Some(self.read_exact_n(4).await?)
        } else {
            None
        };
        let mut payload = self.read_exact_n(len).await?;
        if let Some(mask) = mask {
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= mask[i % 4];
            }
        }
        Some((fin, opcode, payload))
    }
}

/// Unmasked server-to-client frame (FIN bit + opcode + RFC 6455 length).
fn server_frame(fin: bool, opcode: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.push(if fin { 0x80 } else { 0 } | opcode);
    let len = payload.len();
    if len < 126 {
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

fn server_text(text: &str) -> Vec<u8> {
    server_frame(true, 0x1, text.as_bytes())
}

/// Validate the client's upgrade request and reply with a correct
/// `Sec-WebSocket-Accept`; returns the request target.
async fn upgrade_conn(conn: &mut FixtureConn) -> Option<String> {
    let head = conn.read_http_head().await?;
    let mut lines = head.lines();
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    assert_eq!(parts.next(), Some("GET"));
    let target = parts.next()?.to_string();
    let mut headers = std::collections::HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    assert_eq!(
        headers.get("upgrade").map(String::as_str),
        Some("websocket"),
        "{head}"
    );
    assert!(
        headers
            .get("connection")
            .is_some_and(|v| v.to_ascii_lowercase().contains("upgrade")),
        "{head}"
    );
    assert_eq!(
        headers.get("sec-websocket-version").map(String::as_str),
        Some("13"),
        "{head}"
    );
    assert_eq!(
        headers.get("authorization").map(String::as_str),
        Some("Bearer k-test-token"),
        "{head}"
    );
    let key = headers
        .get("sec-websocket-key")
        .expect("Sec-WebSocket-Key header");
    let accept = ka_dialect::ws::accept_key(key);
    let response = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    );
    conn.sock.write_all(response.as_bytes()).await.unwrap();
    Some(target)
}

struct WsTestLog {
    connections: AtomicUsize,
    close_received: AtomicBool,
    close_notify: tokio::sync::Notify,
    bodies: Mutex<Vec<serde_json::Value>>,
}

impl WsTestLog {
    fn new() -> Self {
        Self {
            connections: AtomicUsize::new(0),
            close_received: AtomicBool::new(false),
            close_notify: tokio::sync::Notify::new(),
            bodies: Mutex::new(Vec::new()),
        }
    }
}

#[tokio::test]
async fn responses_websocket_reuses_connection_across_turns_and_sends_close_on_drop() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let log = Arc::new(WsTestLog::new());
    let srv_log = log.clone();
    let server = tokio::spawn(async move {
        while let Ok((sock, _)) = listener.accept().await {
            srv_log.connections.fetch_add(1, Ordering::SeqCst);
            let conn_log = srv_log.clone();
            tokio::spawn(async move {
                let mut conn = FixtureConn::new(sock);
                let Some(target) = upgrade_conn(&mut conn).await else {
                    return;
                };
                assert_eq!(target, "/v1/responses");
                let mut turn = 0usize;
                loop {
                    let Some((_fin, opcode, payload)) = conn.read_client_frame().await else {
                        return;
                    };
                    match opcode {
                        0x1 => {
                            let value: serde_json::Value =
                                serde_json::from_slice(&payload).unwrap();
                            assert_eq!(value["type"], "response.create");
                            assert_eq!(value["model"], "m");
                            turn += 1;
                            conn_log.bodies.lock().push(value);
                            let events = [
                                format!(
                                    r#"{{"type":"response.output_text.delta","delta":"turn-{turn}"}}"#
                                ),
                                r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":1,"output_tokens":1}}}"#.to_string(),
                            ];
                            for evt in events {
                                conn.sock.write_all(&server_text(&evt)).await.unwrap();
                            }
                        }
                        0x8 => {
                            conn_log.close_received.store(true, Ordering::SeqCst);
                            conn_log.close_notify.notify_one();
                            let _ = conn.sock.write_all(&server_frame(true, 0x8, &[])).await;
                            let _ = conn.sock.shutdown().await;
                            return;
                        }
                        _ => return,
                    }
                }
            });
        }
    });

    let dialect = dialect_for(
        "openai_responses",
        addr,
        "[dialects.\"test/m\".flags]\ntransport = \"websocket\"\n",
    );
    let speaker = OpenaiResponses::new();
    let first = collect(&speaker, request(dialect.clone(), "first")).await;
    let second = collect(&speaker, request(dialect, "second")).await;
    let text_of = |events: &[StreamEvent]| -> String {
        events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    };
    assert_eq!(text_of(&first), "turn-1");
    assert_eq!(text_of(&second), "turn-2");
    assert!(matches!(first.last(), Some(StreamEvent::Finished { .. })));
    assert!(matches!(second.last(), Some(StreamEvent::Finished { .. })));
    assert_eq!(
        log.connections.load(Ordering::SeqCst),
        1,
        "both turns must reuse one TCP connection"
    );
    let bodies = log.bodies.lock().clone();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["instructions"], "first");
    assert_eq!(bodies[1]["instructions"], "second");
    assert_eq!(bodies[0]["input"][0]["content"], "hi");

    drop(speaker);
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        log.close_notify.notified(),
    )
    .await
    .expect("client must send a close frame when dropped");
    assert!(log.close_received.load(Ordering::SeqCst));
    server.abort();
}

#[tokio::test]
async fn responses_websocket_handles_ping_pong_and_large_fragmented_frames() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let pongs: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
    let srv_pongs = pongs.clone();
    let big = "k".repeat(70_000);
    let big_expected = big.clone();
    let server = tokio::spawn(async move {
        let (sock, _) = listener.accept().await.unwrap();
        let mut conn = FixtureConn::new(sock);
        assert_eq!(
            upgrade_conn(&mut conn).await.as_deref(),
            Some("/v1/responses")
        );
        let (_fin, opcode, _payload) = conn.read_client_frame().await.unwrap();
        assert_eq!(opcode, 0x1);

        let event = serde_json::json!({
            "type": "response.output_text.delta",
            "delta": big,
        })
        .to_string();
        let bytes = event.as_bytes();
        // first fragment > 65 KiB exercises the 64-bit length encoding
        let first = 66_000.min(bytes.len());
        let second = 69_000.min(bytes.len());
        conn.sock
            .write_all(&server_frame(false, 0x1, &bytes[..first]))
            .await
            .unwrap();
        conn.sock
            .write_all(&server_frame(true, 0x9, b"ka-ping"))
            .await
            .unwrap();
        // client must answer the ping while reassembling the message
        let Some((_fin, pong_opcode, pong_payload)) = conn.read_client_frame().await else {
            panic!("client did not answer ping");
        };
        assert_eq!(pong_opcode, 0xA);
        assert_eq!(pong_payload.as_slice(), b"ka-ping");
        srv_pongs.lock().push(pong_payload);
        conn.sock
            .write_all(&server_frame(false, 0x0, &bytes[first..second]))
            .await
            .unwrap();
        conn.sock
            .write_all(&server_frame(true, 0x0, &bytes[second..]))
            .await
            .unwrap();
        let completed = r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":2,"output_tokens":2}}}"#;
        conn.sock.write_all(&server_text(completed)).await.unwrap();
        let _ = conn.read_client_frame().await;
    });

    let dialect = dialect_for(
        "openai_responses",
        addr,
        "[dialects.\"test/m\".flags]\ntransport = \"auto\"\n",
    );
    let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, big_expected);
    assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
    let pongs = pongs.lock();
    assert_eq!(pongs.len(), 1);
    assert_eq!(pongs[0].as_slice(), b"ka-ping");
    drop(pongs);
    server.abort();
}

#[derive(Clone, Copy)]
enum WsReject {
    Status(u16),
    ConnectionError,
    BadAccept,
}

/// Accept connections until dropped: GET upgrades get the configured
/// rejection (or a broken handshake), POST requests get the canned SSE body.
async fn serve_ws_reject_then_sse(
    reject: WsReject,
) -> (std::net::SocketAddr, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let srv_log = log.clone();
    tokio::spawn(async move {
        while let Ok((sock, _)) = listener.accept().await {
            let log = srv_log.clone();
            tokio::spawn(async move {
                let mut conn = FixtureConn::new(sock);
                let Some(head) = conn.read_http_head().await else {
                    return;
                };
                let request_line = head.lines().next().unwrap_or_default().to_string();
                let mut parts = request_line.split_whitespace();
                let method = parts.next().unwrap_or_default().to_string();
                let target = parts.next().unwrap_or_default().to_string();
                if method == "GET" {
                    log.lock().push(format!("GET {target}"));
                    match reject {
                        WsReject::Status(status) => {
                            let response = format!(
                                "HTTP/1.1 {status} Rejected\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = conn.sock.write_all(response.as_bytes()).await;
                            let _ = conn.sock.shutdown().await;
                        }
                        WsReject::ConnectionError => {
                            let _ = conn.sock.shutdown().await;
                        }
                        WsReject::BadAccept => {
                            let response = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: invalid-accept\r\n\r\n";
                            let _ = conn.sock.write_all(response.as_bytes()).await;
                            // A client that accepted the bad handshake would
                            // send a frame here; record that rather than hang.
                            if let Ok(Some(_frame)) = tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                conn.read_exact_n(2),
                            )
                            .await
                            {
                                log.lock().push("bad-accept-client-frame".into());
                            }
                            let _ = conn.sock.shutdown().await;
                        }
                    }
                } else if method == "POST" {
                    log.lock().push(format!("POST {target}"));
                    let content_len = head
                        .lines()
                        .find_map(|l| {
                            l.split_once(':').and_then(|(k, v)| {
                                k.trim()
                                    .eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                        })
                        .unwrap_or(0);
                    let _ = conn.read_exact_n(content_len).await;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{RESPONSES_BASIC}"
                    );
                    let _ = conn.sock.write_all(response.as_bytes()).await;
                    let _ = conn.sock.shutdown().await;
                }
            });
        }
    });
    (addr, log)
}

fn text_events(events: &[StreamEvent]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn responses_websocket_falls_back_to_sse_on_upgrade_failures() {
    for mode in ["auto", "websocket"] {
        for status in [404u16, 426, 501] {
            let (addr, log) = serve_ws_reject_then_sse(WsReject::Status(status)).await;
            let dialect = dialect_for(
                "openai_responses",
                addr,
                &format!("[dialects.\"test/m\".flags]\ntransport = \"{mode}\"\n"),
            );
            let events = collect(&OpenaiResponses::new(), request(dialect, "fallback")).await;
            assert_eq!(
                text_events(&events),
                "Hello ka",
                "{mode}/{status}: {events:?}"
            );
            assert!(
                matches!(events.last(), Some(StreamEvent::Finished { .. })),
                "{mode}/{status}: {events:?}"
            );
            let entries = log.lock().clone();
            assert!(
                entries.iter().any(|e| e == "GET /v1/responses"),
                "{mode}/{status}: {entries:?}"
            );
            assert!(
                entries.iter().any(|e| e == "POST /v1/responses"),
                "{mode}/{status}: {entries:?}"
            );
        }
    }
}

#[tokio::test]
async fn responses_websocket_falls_back_on_connection_error_and_bad_accept() {
    for reject in [WsReject::ConnectionError, WsReject::BadAccept] {
        let (addr, log) = serve_ws_reject_then_sse(reject).await;
        let dialect = dialect_for(
            "openai_responses",
            addr,
            "[dialects.\"test/m\".flags]\ntransport = \"websocket\"\n",
        );
        let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
        assert_eq!(text_events(&events), "Hello ka", "{events:?}");
        assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
        let entries = log.lock().clone();
        assert!(
            entries.iter().any(|e| e == "GET /v1/responses"),
            "{entries:?}"
        );
        assert!(
            entries.iter().any(|e| e == "POST /v1/responses"),
            "{entries:?}"
        );
        assert!(
            !entries.iter().any(|e| e == "bad-accept-client-frame"),
            "client must verify Sec-WebSocket-Accept: {entries:?}"
        );
    }
}

#[tokio::test]
async fn responses_default_and_sse_transport_never_upgrade() {
    for extra in ["", "[dialects.\"test/m\".flags]\ntransport = \"sse\"\n"] {
        let (addr, log) = serve_ws_reject_then_sse(WsReject::Status(426)).await;
        let dialect = dialect_for("openai_responses", addr, extra);
        let events = collect(&OpenaiResponses::new(), request(dialect, "")).await;
        assert_eq!(text_events(&events), "Hello ka", "{events:?}");
        assert!(matches!(events.last(), Some(StreamEvent::Finished { .. })));
        let entries = log.lock().clone();
        assert!(
            entries.iter().any(|e| e == "POST /v1/responses"),
            "{entries:?}"
        );
        assert!(
            !entries.iter().any(|e| e.starts_with("GET ")),
            "sse transport must not attempt a WebSocket upgrade: {entries:?}"
        );
    }
}
