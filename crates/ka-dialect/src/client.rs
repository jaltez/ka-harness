//! Shared HTTP plumbing: request building, status classification, retries
//! with backoff. Retrying happens at status level only — once deltas are on
//! the wire, mid-stream failures surface as retryable `Failed` events
//! without an automatic re-request (partial output must not be duplicated).

use std::time::Duration;

use ka_protocol::ErrorClass;

/// A wire-level failure with classification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireError {
    /// Classification for the engine.
    pub class: ErrorClass,
    /// Whether a retry could help.
    pub retryable: bool,
    /// Human-readable detail.
    pub message: String,
}

impl WireError {
    /// Build a retryable network error.
    pub fn network(message: impl Into<String>) -> Self {
        Self {
            class: ErrorClass::Network,
            retryable: true,
            message: message.into(),
        }
    }
}

enum Attempt {
    Ok(reqwest::Response),
    Err(reqwest::Error),
    Timeout,
}

/// Classify an HTTP error status (+ response body snippet).
pub fn classify_status(status: reqwest::StatusCode, body: &str) -> WireError {
    let snippet: String = body.chars().take(400).collect();
    let message = if snippet.is_empty() {
        format!("HTTP {}", status.as_u16())
    } else {
        format!("HTTP {}: {}", status.as_u16(), snippet)
    };
    match status.as_u16() {
        401 | 403 => WireError {
            class: ErrorClass::Auth,
            retryable: false,
            message,
        },
        408 => WireError {
            class: ErrorClass::Network,
            retryable: true,
            message,
        },
        429 => WireError {
            class: ErrorClass::RateLimit,
            retryable: true,
            message,
        },
        400 => {
            let lower = message.to_lowercase();
            let overflowish = lower.contains("context length")
                || lower.contains("context_length_exceeded")
                || lower.contains("context window")
                || lower.contains("too long")
                || lower.contains("prompt is too")
                || lower.contains("maximum context")
                || lower.contains("input token count")
                || lower.contains("exceeded the model's context");
            WireError {
                class: if overflowish {
                    ErrorClass::Overflow
                } else {
                    ErrorClass::Protocol
                },
                retryable: false,
                message,
            }
        }
        500..=599 => WireError {
            class: ErrorClass::Network,
            retryable: true,
            message,
        },
        _ => WireError {
            class: ErrorClass::Protocol,
            retryable: false,
            message,
        },
    }
}

/// POST a JSON body and return the streaming response, retrying
/// status-level failures with jittered exponential backoff (and
/// `Retry-After` when present). `first_byte_timeout_ms` of 0 means
/// unbounded (local prefill).
pub async fn post_sse(
    client: &reqwest::Client,
    url: &str,
    headers: &[(String, String)],
    body: String,
    first_byte_timeout_ms: u64,
    attempts: u32,
) -> Result<reqwest::Response, WireError> {
    let header_map = clone_headers(headers)?;
    let mut attempt = 0;
    loop {
        attempt += 1;
        let request = client
            .post(url)
            .headers(header_map.clone())
            .body(body.clone());
        let sent = if first_byte_timeout_ms == 0 {
            match request.send().await {
                Ok(r) => Attempt::Ok(r),
                Err(e) => Attempt::Err(e),
            }
        } else {
            match tokio::time::timeout(Duration::from_millis(first_byte_timeout_ms), request.send())
                .await
            {
                Ok(Ok(r)) => Attempt::Ok(r),
                Ok(Err(e)) => Attempt::Err(e),
                Err(_) => Attempt::Timeout,
            }
        };
        match sent {
            Attempt::Ok(resp) if resp.status().is_success() => return Ok(resp),
            Attempt::Ok(resp) => {
                let status = resp.status();
                let retry_after = resp
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.trim().parse::<u64>().ok());
                let body = read_error_body(resp).await;
                let err = classify_status(status, &body);
                if !err.retryable || attempt >= attempts {
                    return Err(err);
                }
                tokio::time::sleep(retry_delay(attempt, retry_after)).await;
            }
            Attempt::Err(e) => {
                let raw = error_chain(&e);
                if let Some(host) = local_refused_host(url, &raw) {
                    return Err(WireError {
                        class: ErrorClass::Network,
                        retryable: false,
                        message: format!(
                            "nothing is listening at {host} (connection refused — start your local server or check base_url)"
                        ),
                    });
                }
                let err = WireError::network(raw);
                if attempt >= attempts {
                    return Err(err);
                }
                tokio::time::sleep(retry_delay(attempt, None)).await;
            }
            Attempt::Timeout => {
                let err = WireError::network(format!(
                    "no first byte within {first_byte_timeout_ms}ms (connect or prefill stalled)"
                ));
                if attempt >= attempts {
                    return Err(err);
                }
                tokio::time::sleep(retry_delay(attempt, None)).await;
            }
        }
    }
}

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
const ERROR_BODY_TIMEOUT: Duration = Duration::from_secs(5);

async fn read_error_body(mut resp: reqwest::Response) -> String {
    let mut buf = Vec::new();
    let _ = tokio::time::timeout(ERROR_BODY_TIMEOUT, async {
        while let Ok(Some(chunk)) = resp.chunk().await {
            let remaining = MAX_ERROR_BODY_BYTES.saturating_sub(buf.len());
            if remaining == 0 {
                break;
            }
            let take = chunk.len().min(remaining);
            buf.extend_from_slice(&chunk[..take]);
            if buf.len() >= MAX_ERROR_BODY_BYTES {
                break;
            }
        }
    })
    .await;
    String::from_utf8_lossy(&buf).into_owned()
}

fn clone_headers(headers: &[(String, String)]) -> Result<reqwest::header::HeaderMap, WireError> {
    let mut map = reqwest::header::HeaderMap::new();
    for (k, v) in headers {
        let name = match reqwest::header::HeaderName::try_from(k.as_str()) {
            Ok(n) => n,
            Err(_) => return Err(unencodable_header(k, v, false)),
        };
        let value = match reqwest::header::HeaderValue::try_from(v.as_str()) {
            Ok(val) => val,
            Err(_) => return Err(unencodable_header(k, v, true)),
        };
        map.insert(name, value);
    }
    Ok(map)
}

/// A header name or value containing characters HTTP headers cannot
/// carry (control bytes, DEL). Multibyte UTF-8 is legal obs-text and
/// still sends. Never silently dropped: an omitted auth header would
/// surface as an undiagnosable 401.
fn unencodable_header(name: &str, value: &str, value_is_culprit: bool) -> WireError {
    // control bytes must not ride the diagnostic (a BEL beeps, a
    // newline breaks the message across lines) — show U+FFFD instead
    let sanitize = |s: &str| {
        s.chars()
            .map(|c| if c.is_control() { '\u{FFFD}' } else { c })
            .take(16)
            .collect::<String>()
    };
    let (kind, shown) = if value_is_culprit {
        ("value", sanitize(value))
    } else {
        ("name", sanitize(name))
    };
    WireError {
        class: ErrorClass::Protocol,
        retryable: false,
        message: format!(
            "header `{name}` cannot be sent: the {kind} `{shown}` contains control \
             characters not representable in an HTTP header (check the token for \
             stray newlines or non-printable characters)"
        ),
    }
}

fn retry_delay(attempt: u32, retry_after: Option<u64>) -> Duration {
    if let Some(secs) = retry_after {
        return Duration::from_secs(secs.min(60));
    }
    let base_ms = 500u64.saturating_mul(1 << (attempt - 1).min(5));
    let jitter = pseudo_jitter_ms(250);
    Duration::from_millis(base_ms.min(8_000) + jitter)
}

/// Deterministic-ish jitter without a rand dependency.
fn pseudo_jitter_ms(bound: u64) -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    if bound == 0 { 0 } else { nanos % bound }
}

/// When `url` targets a loopback/local host AND `err_msg` indicates
/// connection refused, return the target authority (`host[:port]`) so
/// `post_sse` fails fast instead of waiting out full retry backoff.
fn local_refused_host(url: &str, err_msg: &str) -> Option<String> {
    let lower = err_msg.to_ascii_lowercase();
    let refused = lower.contains("connection refused")
        || lower.contains("actively refused")
        || lower.contains("os error 111")
        || lower.contains("os error 61")
        || lower.contains("os error 10061")
        || lower.contains("econnrefused");
    if !refused {
        return None;
    }
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host_port = authority.split('@').next_back().unwrap_or(authority);
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    }
    .to_ascii_lowercase();
    // a loopback or unspecified IP literal, or the name `localhost` — a
    // hostname that merely starts like one (`127.ws.example`) is remote
    let is_local = host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.to_canonical().is_loopback() || ip.is_unspecified());
    is_local.then(|| host_port.to_string())
}

/// `reqwest::Error`'s `Display` names only the kind and the URL: the
/// cause chain (DNS, TLS, "Connection refused (os error 111)") lives in
/// `source()` and never reaches `to_string()`. Join the chain so the
/// loopback fail-fast sees the real failure and every other network
/// error tells the user what actually went wrong.
fn error_chain(error: &(dyn std::error::Error + 'static)) -> String {
    let mut out = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        out.push_str(": ");
        out.push_str(&cause.to_string());
        source = cause.source();
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[test]
    fn status_classification() {
        assert_eq!(
            classify_status(reqwest::StatusCode::UNAUTHORIZED, "").class,
            ErrorClass::Auth
        );
        let rl = classify_status(reqwest::StatusCode::TOO_MANY_REQUESTS, "");
        assert_eq!((rl.class, rl.retryable), (ErrorClass::RateLimit, true));
        let overflow = classify_status(
            reqwest::StatusCode::BAD_REQUEST,
            "prompt is too long: 200000 tokens > 128000 maximum",
        );
        assert_eq!(overflow.class, ErrorClass::Overflow);
        assert!(!overflow.retryable);
        let bad = classify_status(reqwest::StatusCode::BAD_REQUEST, "unknown field: wat");
        assert_eq!(bad.class, ErrorClass::Protocol);
        let server = classify_status(reqwest::StatusCode::BAD_GATEWAY, "");
        assert_eq!(
            (server.class, server.retryable),
            (ErrorClass::Network, true)
        );
    }

    #[test]
    fn overflow_bodies_classify_as_overflow() {
        // the phrasings that joined the overflow set
        for body in [
            "{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"request rejected\"}}",
            "Your request: the input token count (190000) is larger than the limit",
            "This request exceeded the model's context, please shorten it",
        ] {
            let err = classify_status(reqwest::StatusCode::BAD_REQUEST, body);
            assert_eq!(err.class, ErrorClass::Overflow, "{body}");
            assert!(!err.retryable, "{body}");
        }
    }

    /// Accept connections until one opens with `request_line` — the method
    /// and path the code under test sends — and return its socket with the
    /// request drained. Anything else that reaches the port is answered
    /// `404` and skipped: port probers on the host reach a fresh loopback
    /// listener with bare `GET /` requests, and a stray must never consume
    /// a canned response (or count as a request under a deadline).
    async fn accept_request(
        listener: &tokio::net::TcpListener,
        request_line: &str,
    ) -> (tokio::net::TcpStream, Vec<u8>) {
        accept_request_waiting(listener, request_line, Duration::from_secs(10)).await
    }

    /// [`accept_request`] with an explicit read timeout: a connection that
    /// never speaks is dropped once the timeout expires instead of holding
    /// the canned response for the real request behind it.
    async fn accept_request_waiting(
        listener: &tokio::net::TcpListener,
        request_line: &str,
        read_timeout: Duration,
    ) -> (tokio::net::TcpStream, Vec<u8>) {
        loop {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf: Vec<u8> = Vec::new();
            let mut tmp = [0u8; 8192];
            loop {
                // a stray that keeps dribbling bytes is dropped rather
                // than drained forever
                if buf.len() >= 64 * 1024 {
                    break;
                }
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
                // bail as soon as the buffered prefix can no longer be
                // the request the code under test sends
                let line = request_line.as_bytes();
                if !(buf.starts_with(line) || line.starts_with(&buf)) {
                    break;
                }
            }
            if buf.starts_with(request_line.as_bytes()) {
                return (sock, buf);
            }
            let _ = sock
                .write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .await;
            let _ = sock.shutdown().await;
        }
    }

    /// Whether `buf` holds a whole request: its head plus the body a
    /// `Content-Length` header announces.
    fn request_complete(buf: &[u8]) -> bool {
        let Ok(s) = std::str::from_utf8(buf) else {
            return false;
        };
        let Some(pos) = s.find("\r\n\r\n") else {
            return false;
        };
        s.to_ascii_lowercase()
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse::<usize>().ok())
            .is_none_or(|cl| buf.len().saturating_sub(pos + 4) >= cl)
    }

    /// An oversized `Content-Length` must not overflow the completeness
    /// check: the request simply is not complete yet.
    #[test]
    fn request_complete_rejects_an_oversized_content_length() {
        let req = format!(
            "POST /x HTTP/1.1\r\nContent-Length: {}\r\n\r\nbody",
            usize::MAX
        );
        assert!(!request_complete(req.as_bytes()));
    }

    /// Stray connections never consume a canned response: a port prober's
    /// `GET /`, a connection closed without a word, and one held open past
    /// the read timeout are each skipped — the wire's own POST still gets
    /// the body. Under a deadline (the must-not-connect shape) a stray
    /// does not count as a request; the wire's own POST does.
    #[tokio::test]
    async fn accept_request_skips_stray_connections() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) =
                accept_request_waiting(&listener, "POST /x", Duration::from_millis(50)).await;
            sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await
                .unwrap();
        });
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
        let client = reqwest::Client::new();
        let resp = post_sse(
            &client,
            &format!("http://{addr}/x"),
            &[],
            "{}".to_string(),
            5_000,
            3,
        )
        .await
        .unwrap();
        drop(held);
        assert_eq!(resp.text().await.unwrap(), "ok");

        // under a deadline only the wire's own request counts: the stray
        // is answered `404` and the wait still runs out
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut probe = tokio::net::TcpStream::connect(addr).await.unwrap();
        probe
            .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let mut probe_response = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let (own, read) = tokio::join!(
            tokio::time::timeout_at(deadline, accept_request(&listener, "POST /x")),
            probe.read_to_end(&mut probe_response),
        );
        assert!(
            own.is_err(),
            "a stray connection must not count as a request"
        );
        read.unwrap();
        assert!(
            probe_response.starts_with(b"HTTP/1.1 404"),
            "the stray was answered: {probe_response:?}"
        );
        // the wire's own request does
        let mut own = tokio::net::TcpStream::connect(addr).await.unwrap();
        own.write_all(b"POST /x HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
            .await
            .unwrap();
        let (_, request) =
            tokio::time::timeout(Duration::from_secs(5), accept_request(&listener, "POST /x"))
                .await
                .unwrap();
        assert!(
            request.starts_with(b"POST /x HTTP/1.1"),
            "{}",
            String::from_utf8_lossy(&request)
        );
    }

    #[tokio::test]
    async fn retries_then_succeeds() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for body in [
                "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok",
            ] {
                let (mut sock, _) = accept_request(&listener, "POST /x").await;
                sock.write_all(body.as_bytes()).await.unwrap();
            }
        });
        let client = reqwest::Client::new();
        let resp = post_sse(
            &client,
            &format!("http://{addr}/x"),
            &[],
            "{}".to_string(),
            5_000,
            3,
        )
        .await
        .unwrap();
        assert!(resp.status().is_success());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn non_retryable_fails_fast() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = accept_request(&listener, "POST /x").await;
            sock.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
        });
        let client = reqwest::Client::new();
        let err = post_sse(
            &client,
            &format!("http://{addr}/x"),
            &[],
            "{}".to_string(),
            5_000,
            3,
        )
        .await
        .unwrap_err();
        assert_eq!(err.class, ErrorClass::Auth);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn invalid_token_header_is_protocol_error() {
        // a control character in a token must hard-error naming the
        // header, never silently drop the auth header (undiagnosable
        // 401); multibyte UTF-8 is legal obs-text and still sends
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client = reqwest::Client::new();
        let err = post_sse(
            &client,
            &format!("http://{addr}/x"),
            &[("x-api-key".to_string(), "bad\u{7}key".to_string())],
            "{}".to_string(),
            5_000,
            3,
        )
        .await
        .unwrap_err();
        assert_eq!(
            err.class,
            ErrorClass::Protocol,
            "unexpected class; message: {}",
            err.message
        );
        assert!(!err.retryable);
        assert!(err.message.contains("x-api-key"), "got: {}", err.message);
        // no request was sent: nothing of the wire's own reaches the
        // listener (stray connections are answered `404` and skipped)
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        assert!(
            tokio::time::timeout_at(deadline, accept_request(&listener, "POST /x"))
                .await
                .is_err(),
            "no request must reach the server"
        );
    }

    #[test]
    fn local_refused_host_matches_loopback_only() {
        assert_eq!(
            local_refused_host(
                "http://127.0.0.1:11434/v1/chat/completions",
                "tcp connect error: Connection refused (os error 111)"
            ),
            Some("127.0.0.1:11434".to_string())
        );
        assert_eq!(
            local_refused_host("http://localhost:8000/v1", "connection refused"),
            Some("localhost:8000".to_string())
        );
        assert_eq!(
            local_refused_host("http://[::1]:1234/v1", "os error 61"),
            Some("[::1]:1234".to_string())
        );
        assert_eq!(
            local_refused_host("http://[::ffff:127.0.0.1]:8080/v1", "connection refused"),
            Some("[::ffff:127.0.0.1]:8080".to_string())
        );
        assert_eq!(
            local_refused_host("http://0.0.0.0:8000/v1", "connection refused"),
            Some("0.0.0.0:8000".to_string())
        );
        // loopback is an address, not a prefix
        assert_eq!(
            local_refused_host("http://127.ws.example:8080/v1", "connection refused"),
            None
        );
        // remote hosts keep normal retry behavior
        assert_eq!(
            local_refused_host("https://api.openai.com/v1", "connection refused"),
            None
        );
        // non-refused local errors keep normal retry behavior
        assert_eq!(
            local_refused_host("http://127.0.0.1:11434/v1", "timed out"),
            None
        );
    }

    #[tokio::test]
    async fn loopback_connection_refused_fails_fast_without_retrying() {
        // a loopback port that was listening a moment ago and is not
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let client = reqwest::Client::new();
        let started = std::time::Instant::now();
        let err = post_sse(
            &client,
            &format!("http://{addr}/v1/chat/completions"),
            &[],
            "{}".to_string(),
            5_000,
            3,
        )
        .await
        .unwrap_err();
        assert_eq!(err.class, ErrorClass::Network);
        assert!(!err.retryable, "nothing to retry against: {}", err.message);
        assert!(
            err.message.starts_with("nothing is listening at "),
            "got: {}",
            err.message
        );
        // the first retry backoff lasts seconds; fail-fast returns at once
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn error_chain_joins_the_causes_display_drops() {
        #[derive(Debug)]
        struct Cause;
        impl std::fmt::Display for Cause {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("tcp connect error: Connection refused (os error 111)")
            }
        }
        impl std::error::Error for Cause {}
        // reqwest's shape: the Display names the kind, `source()` holds the cause
        #[derive(Debug)]
        struct Request(Cause);
        impl std::fmt::Display for Request {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("error sending request for url (http://127.0.0.1:1)")
            }
        }
        impl std::error::Error for Request {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }
        let text = error_chain(&Request(Cause));
        assert_eq!(
            text,
            "error sending request for url (http://127.0.0.1:1): \
             tcp connect error: Connection refused (os error 111)"
        );
        assert!(local_refused_host("http://127.0.0.1:1/v1", &text).is_some());
        let plain = std::io::Error::other("plain");
        assert_eq!(error_chain(&plain), "plain");
    }
}
