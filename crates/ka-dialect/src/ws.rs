//! Minimal client-only RFC 6455 WebSocket transport.
//!
//! The client speaks masked text frames over `ws://` (plain TCP) or
//! `wss://` (rustls + webpki-roots, reusing the TLS stack reqwest already
//! links), verifies `Sec-WebSocket-Accept`, reassembles fragmented
//! messages, and answers pings automatically. SHA-1 and base64 for the
//! handshake are implemented here so the wire adds zero crate names.

use std::fmt;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HEADER_BYTES: usize = 32 * 1024;
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;

const OP_CONT: u8 = 0x0;
const OP_TEXT: u8 = 0x1;
const OP_BINARY: u8 = 0x2;
const OP_CLOSE: u8 = 0x8;
const OP_PING: u8 = 0x9;
const OP_PONG: u8 = 0xA;

/// A transport-level WebSocket failure (handshake, IO, protocol).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WsError {
    pub(crate) message: String,
}

impl WsError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    fn io(what: &str, err: io::Error) -> Self {
        Self::new(format!("{what}: {err}"))
    }

    fn closed(what: &str) -> Self {
        Self::new(what.to_string())
    }

    pub(crate) fn timeout(message: impl Into<String>) -> Self {
        Self::new(message)
    }
}

impl fmt::Display for WsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for WsError {}

enum WsStream {
    Plain(TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl AsyncRead for WsStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            WsStream::Plain(stream) => Pin::new(stream).poll_read(cx, buf),
            WsStream::Tls(stream) => Pin::new(stream.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for WsStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            WsStream::Plain(stream) => Pin::new(stream).poll_write(cx, buf),
            WsStream::Tls(stream) => Pin::new(stream.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            WsStream::Plain(stream) => Pin::new(stream).poll_flush(cx),
            WsStream::Tls(stream) => Pin::new(stream.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            WsStream::Plain(stream) => Pin::new(stream).poll_shutdown(cx),
            WsStream::Tls(stream) => Pin::new(stream.as_mut()).poll_shutdown(cx),
        }
    }
}

/// One persistent client WebSocket connection.
pub(crate) struct WsConn {
    stream: WsStream,
    /// Bytes read past the handshake head / current frame, if any.
    buf: Vec<u8>,
    pos: usize,
    closed: bool,
    url: String,
    headers: Vec<(String, String)>,
}

impl fmt::Debug for WsConn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WsConn")
            .field("url", &self.url)
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

impl WsConn {
    /// Open a TCP/TLS connection and perform the RFC 6455 upgrade.
    pub(crate) async fn connect(
        url_str: &str,
        headers: &[(String, String)],
    ) -> Result<Self, WsError> {
        let url = reqwest::Url::parse(url_str)
            .map_err(|e| WsError::new(format!("invalid websocket url: {e}")))?;
        let secure = match url.scheme() {
            "wss" => true,
            "ws" => false,
            other => {
                return Err(WsError::new(format!(
                    "unsupported websocket scheme {other:?}"
                )));
            }
        };
        let host = url
            .host_str()
            .ok_or_else(|| WsError::new("websocket url has no host"))?
            .to_string();
        let default_port = if secure { 443 } else { 80 };
        let port = url.port().unwrap_or(default_port);
        let host_header = match url.port() {
            Some(_) => format!("{host}:{port}"),
            None => host.clone(),
        };
        let tcp_host = host.trim_start_matches('[').trim_end_matches(']');

        let tcp = TcpStream::connect((tcp_host, port))
            .await
            .map_err(|e| WsError::io("connect websocket", e))?;
        let stream = if secure {
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let config = rustls::ClientConfig::builder_with_provider(std::sync::Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .map_err(|e| WsError::new(format!("websocket TLS config: {e}")))?
            .with_root_certificates(roots)
            .with_no_client_auth();
            let connector = tokio_rustls::TlsConnector::from(std::sync::Arc::new(config));
            let server_name = rustls::pki_types::ServerName::try_from(tcp_host.to_string())
                .map_err(|e| WsError::new(format!("invalid websocket server name: {e}")))?;
            let tls = connector
                .connect(server_name, tcp)
                .await
                .map_err(|e| WsError::io("websocket TLS handshake", e))?;
            WsStream::Tls(Box::new(tls))
        } else {
            WsStream::Plain(tcp)
        };

        let mut target = url.path().to_string();
        if target.is_empty() {
            target.push('/');
        }
        if let Some(query) = url.query() {
            target.push('?');
            target.push_str(query);
        }

        let mut key_bytes = [0u8; 16];
        getrandom::fill(&mut key_bytes)
            .map_err(|e| WsError::new(format!("websocket key randomness: {e}")))?;
        let key = base64_encode(&key_bytes);

        let mut request = format!(
            "GET {target} HTTP/1.1\r\nHost: {host_header}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
        );
        for (name, value) in headers {
            if is_managed_header(name) {
                continue;
            }
            if !valid_header_name(name) || value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
            {
                return Err(WsError::new(format!(
                    "invalid websocket handshake header {name:?}"
                )));
            }
            request.push_str(name);
            request.push_str(": ");
            request.push_str(value);
            request.push_str("\r\n");
        }
        request.push_str("\r\n");

        let mut stream = stream;
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|e| WsError::io("write websocket handshake", e))?;
        stream
            .flush()
            .await
            .map_err(|e| WsError::io("flush websocket handshake", e))?;

        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_header_end(&buf) {
                break pos;
            }
            if buf.len() > MAX_HEADER_BYTES {
                return Err(WsError::new("websocket handshake headers too large"));
            }
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| WsError::io("read websocket handshake", e))?;
            if n == 0 {
                return Err(WsError::closed(
                    "websocket connection closed during handshake",
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };

        let head = std::str::from_utf8(&buf[..header_end])
            .map_err(|_| WsError::new("websocket handshake response is not UTF-8"))?;
        let mut lines = head.split("\r\n");
        let status_line = lines.next().unwrap_or_default();
        let mut parts = status_line.split_whitespace();
        let version = parts.next().unwrap_or_default();
        let status = parts
            .next()
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or(0);
        if !version.starts_with("HTTP/") {
            return Err(WsError::new("invalid websocket handshake status line"));
        }
        if status != 101 {
            return Err(WsError::new(format!(
                "websocket upgrade rejected: HTTP {status}"
            )));
        }

        let expected_accept = accept_key(&key);
        let mut accept_ok = false;
        let mut upgrade_ok = false;
        let mut connection_ok = false;
        for line in lines {
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            match name.trim().to_ascii_lowercase().as_str() {
                "sec-websocket-accept" => accept_ok = value == expected_accept,
                "upgrade" => {
                    upgrade_ok = value
                        .split(',')
                        .any(|token| token.trim().eq_ignore_ascii_case("websocket"));
                }
                "connection" => {
                    connection_ok = value
                        .split(',')
                        .any(|token| token.trim().eq_ignore_ascii_case("upgrade"));
                }
                _ => {}
            }
        }
        if !accept_ok {
            return Err(WsError::new(
                "websocket handshake failed: Sec-WebSocket-Accept mismatch",
            ));
        }
        if !upgrade_ok || !connection_ok {
            return Err(WsError::new(
                "websocket handshake failed: missing Upgrade/Connection headers",
            ));
        }

        Ok(Self {
            stream,
            buf: buf[header_end + 4..].to_vec(),
            pos: 0,
            closed: false,
            url: url_str.to_string(),
            headers: headers.to_vec(),
        })
    }

    /// Whether this connection was opened for the same endpoint + headers.
    pub(crate) fn matches(&self, url: &str, headers: &[(String, String)]) -> bool {
        self.url == url && self.headers == headers
    }

    /// Send one masked client text frame.
    pub(crate) async fn send_text(&mut self, text: &str) -> Result<(), WsError> {
        self.write_frame(OP_TEXT, text.as_bytes()).await
    }

    /// Send a close frame and shut the underlying stream down.
    pub(crate) async fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let _ = self.write_frame(OP_CLOSE, &[]).await;
        let _ = self.stream.shutdown().await;
    }

    async fn write_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<(), WsError> {
        let mut mask = [0u8; 4];
        getrandom::fill(&mut mask)
            .map_err(|e| WsError::new(format!("websocket mask randomness: {e}")))?;
        let mut header = Vec::with_capacity(14);
        header.push(0x80 | (opcode & 0x0f));
        let len = payload.len();
        if len < 126 {
            header.push(0x80 | len as u8);
        } else if len <= u16::MAX as usize {
            header.push(0x80 | 126);
            header.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            header.push(0x80 | 127);
            header.extend_from_slice(&(len as u64).to_be_bytes());
        }
        header.extend_from_slice(&mask);
        self.stream
            .write_all(&header)
            .await
            .map_err(|e| WsError::io("write websocket frame header", e))?;
        let mut chunk = [0u8; 8192];
        let mut offset = 0usize;
        for part in payload.chunks(chunk.len()) {
            for (i, byte) in part.iter().enumerate() {
                chunk[i] = byte ^ mask[(offset + i) % 4];
            }
            self.stream
                .write_all(&chunk[..part.len()])
                .await
                .map_err(|e| WsError::io("write websocket frame payload", e))?;
            offset += part.len();
        }
        self.stream
            .flush()
            .await
            .map_err(|e| WsError::io("flush websocket frame", e))?;
        Ok(())
    }

    async fn read_into(&mut self, out: &mut [u8]) -> Result<(), WsError> {
        let mut filled = 0usize;
        let avail = (self.buf.len() - self.pos).min(out.len());
        if avail > 0 {
            out[..avail].copy_from_slice(&self.buf[self.pos..self.pos + avail]);
            self.pos += avail;
            filled = avail;
            if self.pos == self.buf.len() {
                self.buf.clear();
                self.pos = 0;
            }
        }
        while filled < out.len() {
            let n = self
                .stream
                .read(&mut out[filled..])
                .await
                .map_err(|e| WsError::io("read websocket frame", e))?;
            if n == 0 {
                return Err(WsError::closed("websocket connection closed"));
            }
            filled += n;
        }
        Ok(())
    }

    async fn read_array<const N: usize>(&mut self) -> Result<[u8; N], WsError> {
        let mut out = [0u8; N];
        self.read_into(&mut out).await?;
        Ok(out)
    }

    async fn read_frame(&mut self) -> Result<(bool, u8, Vec<u8>), WsError> {
        let head = self.read_array::<2>().await?;
        if head[0] & 0x70 != 0 {
            return Err(WsError::new("websocket protocol error: reserved bits set"));
        }
        let fin = head[0] & 0x80 != 0;
        let opcode = head[0] & 0x0f;
        if !matches!(
            opcode,
            OP_CONT | OP_TEXT | OP_BINARY | OP_CLOSE | OP_PING | OP_PONG
        ) {
            return Err(WsError::new(format!(
                "websocket protocol error: unknown opcode {opcode}"
            )));
        }
        let masked = head[1] & 0x80 != 0;
        let len_code = head[1] & 0x7f;
        let len: usize = if len_code < 126 {
            len_code as usize
        } else if len_code == 126 {
            let bytes = self.read_array::<2>().await?;
            u16::from_be_bytes(bytes) as usize
        } else {
            let bytes = self.read_array::<8>().await?;
            let len = u64::from_be_bytes(bytes);
            if len > MAX_MESSAGE_BYTES as u64 {
                return Err(WsError::new(format!(
                    "websocket frame exceeds {MAX_MESSAGE_BYTES} bytes"
                )));
            }
            len as usize
        };
        let is_control = matches!(opcode, OP_CLOSE | OP_PING | OP_PONG);
        if is_control && (!fin || len > 125) {
            return Err(WsError::new(
                "websocket protocol error: invalid control frame",
            ));
        }
        if len > MAX_MESSAGE_BYTES {
            return Err(WsError::new(format!(
                "websocket frame exceeds {MAX_MESSAGE_BYTES} bytes"
            )));
        }
        let mask = if masked {
            Some(self.read_array::<4>().await?)
        } else {
            None
        };
        let mut payload = vec![0u8; len];
        self.read_into(&mut payload).await?;
        if let Some(mask) = mask {
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= mask[i % 4];
            }
        }
        Ok((fin, opcode, payload))
    }

    /// Receive the next complete text message, answering pings and
    /// reassembling fragmented data frames along the way.
    pub(crate) async fn recv_text(&mut self) -> Result<String, WsError> {
        let mut fragments: Vec<u8> = Vec::new();
        let mut assembling = false;
        loop {
            let (fin, opcode, payload) = self.read_frame().await?;
            match opcode {
                OP_PING => {
                    self.write_frame(OP_PONG, &payload).await?;
                }
                OP_PONG => {}
                OP_CLOSE => {
                    self.closed = true;
                    let close_payload: &[u8] = if payload.len() >= 2 {
                        &payload[..2]
                    } else {
                        &[]
                    };
                    let _ = self.write_frame(OP_CLOSE, close_payload).await;
                    return Err(WsError::closed("websocket closed by peer"));
                }
                OP_TEXT | OP_BINARY => {
                    if assembling {
                        return Err(WsError::new(
                            "websocket protocol error: data frame during fragmented message",
                        ));
                    }
                    if fin {
                        if opcode == OP_TEXT {
                            return decode_text(payload);
                        }
                        return Err(WsError::new("websocket binary frames are not supported"));
                    }
                    fragments.extend_from_slice(&payload);
                    if fragments.len() > MAX_MESSAGE_BYTES {
                        return Err(WsError::new(format!(
                            "websocket message exceeds {MAX_MESSAGE_BYTES} bytes"
                        )));
                    }
                    assembling = true;
                }
                OP_CONT => {
                    if !assembling {
                        return Err(WsError::new(
                            "websocket protocol error: unexpected continuation frame",
                        ));
                    }
                    if fragments.len().saturating_add(payload.len()) > MAX_MESSAGE_BYTES {
                        return Err(WsError::new(format!(
                            "websocket message exceeds {MAX_MESSAGE_BYTES} bytes"
                        )));
                    }
                    fragments.extend_from_slice(&payload);
                    if fin {
                        return decode_text(std::mem::take(&mut fragments));
                    }
                }
                other => {
                    return Err(WsError::new(format!(
                        "websocket protocol error: unknown opcode {other}"
                    )));
                }
            }
        }
    }
}

impl Drop for WsConn {
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let mut mask = [0u8; 4];
        let _ = getrandom::fill(&mut mask);
        let frame = [0x88, 0x80, mask[0], mask[1], mask[2], mask[3]];
        match &mut self.stream {
            WsStream::Plain(sock) => {
                let _ = sock.try_write(&frame);
            }
            WsStream::Tls(tls) => {
                let (sock, conn) = tls.get_mut();
                {
                    use std::io::Write as _;
                    let mut writer = conn.writer();
                    if writer.write_all(&frame).is_err() {
                        return;
                    }
                }
                let mut encrypted = Vec::new();
                if conn.write_tls(&mut encrypted).is_ok() {
                    let _ = sock.try_write(&encrypted);
                }
            }
        }
    }
}

fn decode_text(payload: Vec<u8>) -> Result<String, WsError> {
    String::from_utf8(payload)
        .map_err(|e| WsError::new(format!("websocket text frame is not UTF-8: {e}")))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|window| window == b"\r\n\r\n")
}

fn is_managed_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "host"
            | "upgrade"
            | "connection"
            | "content-length"
            | "transfer-encoding"
            | "sec-websocket-key"
            | "sec-websocket-version"
            | "sec-websocket-accept"
            | "sec-websocket-protocol"
            | "sec-websocket-extensions"
    )
}

fn valid_header_name(name: &str) -> bool {
    !name.is_empty()
        && name.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        })
}

/// RFC 6455 `Sec-WebSocket-Accept` for a client key.
pub fn accept_key(key: &str) -> String {
    let mut input = Vec::with_capacity(key.len() + WS_GUID.len());
    input.extend_from_slice(key.as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    base64_encode(&sha1(&input))
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// RFC 3174 SHA-1 (only used to verify the WebSocket handshake accept).
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let at = i * 4;
            *word = u32::from_be_bytes([chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn sha1_matches_rfc_3174_vectors() {
        let abc = sha1(b"abc");
        let hex: String = abc.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "a9993e364706816aba3e25717850c26c9cd0d89d");
        let empty = sha1(b"");
        let hex: String = empty.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    }

    #[test]
    fn accept_key_matches_rfc_6455_example() {
        assert_eq!(
            accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn base64_pads_correctly() {
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }
}
