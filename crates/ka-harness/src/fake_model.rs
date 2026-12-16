//! Test-only loopback model endpoint: answers OpenAI-chat requests from a
//! script so engine-level surfaces (ACP, serve) can be driven through a
//! real tool call — and so through a real permission ask — without a
//! provider or a key.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// One scripted response an endpoint hands out.
#[derive(Clone)]
pub struct Reply {
    /// `(tool, arguments JSON)` the assistant calls instead of replying
    /// with text (`None` = a final text reply).
    pub tool_call: Option<(String, String)>,
    /// Text of a final reply.
    pub text: String,
}

/// A running endpoint: where it listens, the catalog overlay that points
/// a `test/m` dialect at it, and how many requests it has answered.
#[allow(dead_code)]
pub struct FakeModel {
    pub addr: SocketAddr,
    /// Strict-TOML `[dialects."test/m"]` overlay text.
    pub overlay: String,
    requests: Arc<AtomicUsize>,
}

#[allow(dead_code)]
impl FakeModel {
    /// Requests answered so far.
    pub fn requests(&self) -> usize {
        self.requests.load(Ordering::Relaxed)
    }
}

/// A final text reply.
pub fn text(text: &str) -> Reply {
    Reply {
        tool_call: None,
        text: text.to_string(),
    }
}

/// A tool call: `tool` invoked with `arguments` (a JSON value).
pub fn call(tool: &str, arguments: serde_json::Value) -> Reply {
    Reply {
        tool_call: Some((tool.to_string(), arguments.to_string())),
        text: String::new(),
    }
}

/// Start an endpoint whose FIRST request is answered with a `bash` tool
/// call running `command`, every later request with a final text reply.
pub async fn bash_then_text(command: &str) -> FakeModel {
    start(&[
        call("bash", serde_json::json!({ "command": command })),
        text("all done"),
    ])
    .await
}

/// Start an endpoint handing out `script` in order; the last entry
/// repeats once the script runs out.
pub async fn start(script: &[Reply]) -> FakeModel {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|e| panic!("bind fake model: {e}"));
    let addr = listener
        .local_addr()
        .unwrap_or_else(|e| panic!("fake model addr: {e}"));
    let requests = Arc::new(AtomicUsize::new(0));
    let served = Arc::new(script.to_vec());
    let counter = Arc::clone(&requests);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            let script = Arc::clone(&served);
            let counter = Arc::clone(&counter);
            tokio::spawn(async move {
                if read_request(&mut socket).await.is_none() {
                    return;
                }
                let n = counter.fetch_add(1, Ordering::Relaxed);
                let sse = sse_reply(&script[n.min(script.len() - 1)]);
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    sse.len()
                );
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(sse.as_bytes()).await;
                let _ = socket.shutdown().await;
            });
        }
    });
    FakeModel {
        addr,
        overlay: format!(
            "[dialects.\"test/m\"]\nwire = \"openai_chat\"\nbase_url = \"http://{addr}\"\ncontext = 1000000\n"
        ),
        requests,
    }
}

/// The OpenAI-chat SSE stream for one scripted reply: a tool-call delta
/// closed by `finish_reason: "tool_calls"`, or text closed by `"stop"`.
fn sse_reply(reply: &Reply) -> String {
    let mut out = String::new();
    if let Some((tool, arguments)) = &reply.tool_call {
        out.push_str(&format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":tool,"arguments":arguments}}]}}]})
        ));
        out.push_str("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n");
    } else {
        out.push_str(&format!(
            "data: {}\n\n",
            serde_json::json!({"choices":[{"delta":{"role":"assistant","content":reply.text}}]})
        ));
        out.push_str("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
    }
    out.push_str(
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n",
    );
    out.push_str("data: [DONE]\n\n");
    out
}

/// Read one request head + Content-Length body; `None` on a transport
/// error or a malformed head.
async fn read_request(socket: &mut tokio::net::TcpStream) -> Option<()> {
    let mut raw: Vec<u8> = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = tokio::time::timeout(std::time::Duration::from_secs(10), socket.read(&mut buf))
            .await
            .ok()?
            .ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&buf[..n]);
        let head_end = raw.windows(4).position(|w| w == b"\r\n\r\n")?;
        let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
        let content_len = head.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })?;
        if raw.len() >= head_end + 4 + content_len {
            return Some(());
        }
    }
}
