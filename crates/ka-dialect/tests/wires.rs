//! Wire conformance tests: recorded SSE transcripts replayed through a
//! local socket, exercising the full request/build → stream → decode path
//! with zero provider keys. These are the CI fixture suites Phase 1
//! mandates.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use parking_lot::Mutex;
use std::sync::Arc;

use ka_dialect::dialects::{Catalog, Dialect};
use ka_dialect::speaker::{SpeakRequest, Speaker, StreamEvent, TurnMessage, TurnRole};
use ka_dialect::wire_responses::OpenaiResponses;
use ka_dialect::{AnthropicMessages, OpenaiChat};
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
    serve_sse_waiting(response, std::time::Duration::from_secs(10)).await
}

/// [`serve_sse`] with an explicit read timeout: a connection that never
/// speaks is dropped once it expires instead of blocking the listener.
async fn serve_sse_waiting(
    response: &'static str,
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
            images: Vec::new(),
        }],
        tools: Vec::new(),
        token: Some("k-test-token".to_string()),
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
    let (addr, captured) =
        serve_sse_waiting(OPENAI_BASIC, std::time::Duration::from_millis(50)).await;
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
            calls: Vec::new(),
            results: Vec::new(),
            images: Vec::new(),
        },
        TurnMessage {
            role: TurnRole::Assistant,
            content: String::new(),
            thinking: None,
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
