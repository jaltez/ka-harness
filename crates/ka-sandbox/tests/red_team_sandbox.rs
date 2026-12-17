//! Red-team regression suite for `ka-sandbox`:
//! - HTTP proxy first-header preservation + `Connection: close` enforcement
//! - Trailing-dot DNS bypass & `normalize_entry`
//! - Anti-DNS-rebinding (allowlisted DNS domains never exempt from `ip_is_local`)
//! - Expanded `ip_is_local` CIDR/IPv6 transition matrix (NAT64, site-local)
//! - HTTP smuggling & authority parser hardening
//! - macOS Seatbelt SBPL last-match-wins rule order & `/usr/bin/sandbox-exec`
//! - Windows fail-closed detection & Landlock-over-Firejail priority
//! - bwrap: a domain-restricted policy keeps the unshared network
//!   namespace and reaches the proxy only through the sandbox bridge
//!   (argv contract + a real sandboxed child on bwrap hosts)
//! - git internals: pointer files, commondirs, submodules, ancestor
//!   repositories; Landlock fails closed on every form
//! - environment hygiene: credential and git-override names never pass

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
#[cfg(unix)]
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use ka_sandbox::proxy::{DomainFilter, NetProxy, check_resolved_ip, ip_is_local, resolve_pinned};
use ka_sandbox::{
    NetDomains, Policy, SandboxConfig, Tool, bwrap_argv, detect_tool_for_os, is_control_port,
    is_git_override_env, is_secret_env_name, policy_from_config, register_control_port,
    seatbelt_argv, seatbelt_argv_with_strips, seatbelt_profile, seatbelt_profile_check,
    seatbelt_profile_with_port,
};

fn filter(allow: &[&str], deny: &[&str]) -> DomainFilter {
    let allow: Vec<String> = allow.iter().map(|s| (*s).to_string()).collect();
    let deny: Vec<String> = deny.iter().map(|s| (*s).to_string()).collect();
    DomainFilter::new(&allow, &deny)
}

fn roundtrip(proxy_addr: SocketAddr, request: &str) -> String {
    let Ok(mut client) = TcpStream::connect(proxy_addr) else {
        panic!("failed to connect to proxy at {proxy_addr}");
    };
    if let Err(e) = client.set_read_timeout(Some(Duration::from_secs(5))) {
        panic!("set_read_timeout failed: {e}");
    }
    if let Err(e) = client.write_all(request.as_bytes()) {
        panic!("write_all failed: {e}");
    }
    let mut buf = Vec::new();
    let _ = client.read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).into_owned()
}

/// Spawn a local TCP capture server that records the raw HTTP head of
/// the first request whose line starts with `own_request` (the one the
/// test drives through the proxy) and answers `200 OK` with body
/// `captured-ok`. Anything else that reaches the port is a stray — port
/// probers on the host connect to fresh loopback listeners with bare
/// `GET /` requests — and is answered `404` without being captured; a
/// peer that never speaks, closes early or resets is dropped, and the
/// listener keeps waiting for the real request.
fn spawn_capture_server(own_request: &str) -> (u16, mpsc::Receiver<String>) {
    let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) else {
        panic!("failed to bind capture listener");
    };
    let Ok(local_addr) = listener.local_addr() else {
        panic!("failed to read capture local_addr");
    };
    let port = local_addr.port();
    let own_request = own_request.to_owned();
    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        loop {
            let Ok((stream, _)) = listener.accept() else {
                return;
            };
            // each connection on its own thread: a silent held stray must
            // not block the real request inside the client's 5 s window
            let tx = tx.clone();
            let own_request = own_request.clone();
            std::thread::spawn(move || {
                let mut stream = stream;
                // never longer than the test client's own 5 s read
                // timeout, so a silent stray is dropped without delay
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut received = Vec::new();
                let mut byte = [0u8; 1];
                loop {
                    if received.len() >= 64 * 1024 {
                        break;
                    }
                    match stream.read(&mut byte) {
                        Ok(0) | Err(_) => break,
                        Ok(_) => {
                            received.push(byte[0]);
                            if received.ends_with(b"\r\n\r\n") {
                                break;
                            }
                        }
                    }
                }
                if !received.starts_with(own_request.as_bytes()) {
                    let _ = write!(
                        stream,
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.flush();
                    let _ = stream.shutdown(std::net::Shutdown::Both);
                    return;
                }
                let _ = tx.send(String::from_utf8_lossy(&received).into_owned());
                let body = "captured-ok";
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.flush();
            });
        }
    });
    (port, rx)
}

#[test]
fn serve_http_preserves_first_header_and_forces_connection_close() {
    let (port, rx) = spawn_capture_server("GET /items?x=1");
    let Ok(proxy) = NetProxy::spawn(filter(&["127.0.0.1"], &[])) else {
        panic!("failed to spawn proxy");
    };
    let req = format!(
        "GET http://127.0.0.1:{port}/items?x=1 HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         X-Custom: preserve-me\r\n\
         Connection: keep-alive\r\n\
         Proxy-Connection: keep-alive\r\n\
         \r\n"
    );
    let resp = roundtrip(proxy.addr(), &req);
    assert!(resp.contains("200 OK"), "unexpected response: {resp}");
    assert!(resp.contains("captured-ok"), "unexpected body: {resp}");

    let Ok(captured) = rx.recv_timeout(Duration::from_secs(5)) else {
        panic!("capture server did not receive forwarded request");
    };
    assert!(
        captured.starts_with("GET /items?x=1 HTTP/1.1\r\n"),
        "request line not rewritten cleanly: {captured:?}"
    );
    assert!(
        captured.contains("Host: 127.0.0.1\r\n"),
        "first header (Host) was dropped: {captured:?}"
    );
    assert!(
        captured.contains("X-Custom: preserve-me\r\n"),
        "custom header was dropped: {captured:?}"
    );
    assert!(
        captured.contains("Connection: close\r\n"),
        "Connection: close was not injected: {captured:?}"
    );
    assert!(
        !captured.to_ascii_lowercase().contains("keep-alive"),
        "keep-alive must be stripped: {captured:?}"
    );
    assert!(
        !captured.to_ascii_lowercase().contains("proxy-connection"),
        "Proxy-Connection must be stripped: {captured:?}"
    );
}

#[test]
fn serve_http_handles_headerless_request_cleanly() {
    let (port, rx) = spawn_capture_server("GET /bare");
    let Ok(proxy) = NetProxy::spawn(filter(&["127.0.0.1"], &[])) else {
        panic!("failed to spawn proxy");
    };
    let req = format!("GET http://127.0.0.1:{port}/bare HTTP/1.1\r\n\r\n");
    let resp = roundtrip(proxy.addr(), &req);
    assert!(resp.contains("captured-ok"), "unexpected response: {resp}");

    let Ok(captured) = rx.recv_timeout(Duration::from_secs(5)) else {
        panic!("capture server did not receive bare request");
    };
    assert_eq!(captured, "GET /bare HTTP/1.1\r\nConnection: close\r\n\r\n");
}

/// Stray connections never displace the captured request: a port
/// prober's bare `GET /` is answered `404` and a connection closed
/// without a word is dropped, neither captured; the request the test
/// drives still gets `captured-ok` and is recorded.
#[test]
fn capture_server_serves_only_its_own_request() {
    let (port, rx) = spawn_capture_server("GET /own");
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    // a port prober's probe
    let probe = roundtrip(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(probe.starts_with("HTTP/1.1 404"), "stray answered: {probe}");
    // a connection closed without a word
    drop(TcpStream::connect(addr));
    // the request the test drives still gets the canned body
    let resp = roundtrip(addr, "GET /own HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(resp.contains("captured-ok"), "own request answered: {resp}");
    let Ok(captured) = rx.recv_timeout(Duration::from_secs(5)) else {
        panic!("capture server did not record the test's own request");
    };
    assert_eq!(captured, "GET /own HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
}

/// A silent connection held open ahead of the real request must not
/// stall the capture server: each connection is served on its own
/// thread, so the own request still arrives, is recorded and answered.
#[test]
fn capture_server_serves_while_a_silent_connection_is_held() {
    let (port, rx) = spawn_capture_server("GET /own-silent");
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let Ok(silent) = TcpStream::connect(addr) else {
        panic!("failed to connect the silent held connection");
    };
    let started = std::time::Instant::now();
    let resp = roundtrip(addr, "GET /own-silent HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "a silent held connection stalled the server: {:?}",
        started.elapsed()
    );
    assert!(resp.contains("captured-ok"), "own request answered: {resp}");
    let Ok(captured) = rx.recv_timeout(Duration::from_secs(5)) else {
        panic!("capture server did not record the test's own request");
    };
    assert_eq!(
        captured,
        "GET /own-silent HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
    );
    drop(silent);
}

#[test]
fn trailing_dot_dns_bypass_and_entry_normalization() {
    let denied = filter(&[], &["evil.com"]);
    assert!(!denied.permits("evil.com"), "bare denied domain");
    assert!(
        !denied.permits("evil.com."),
        "trailing dot must not bypass deny rule"
    );
    assert!(
        !denied.permits("sub.evil.com."),
        "subdomain with trailing dot must not bypass deny rule"
    );
    assert!(
        !denied.permits("EVIL.COM.."),
        "multiple trailing dots must not bypass deny rule"
    );

    // normalize_entry("example.com.") must strip the trailing dot without
    // reverting to the unstripped string
    let allowed = filter(&["example.com."], &[]);
    assert!(
        allowed.permits("example.com"),
        "trailing dot in config entry must normalize to apex"
    );
    assert!(
        allowed.permits("sub.example.com"),
        "trailing dot in config entry must cover subdomains"
    );
    assert!(allowed.permits("example.com."));
    assert!(!allowed.permits("other.com"));

    let wildcard = filter(&["*.wild.example."], &[]);
    assert!(wildcard.permits("wild.example"));
    assert!(wildcard.permits("a.wild.example."));
    assert!(!wildcard.permits("notwild.example"));
}

#[test]
fn anti_dns_rebinding_rejects_allowlisted_dns_domain_resolving_to_local_ip() {
    // Even when a DNS domain is explicitly in net_allow_domains, if it
    // resolves to a loopback/private/link-local IP it MUST be refused.
    let f = filter(&["rebind.example.com", "*.corp.example"], &[]);
    assert!(f.permits("rebind.example.com"));
    assert!(
        check_resolved_ip(&f, "rebind.example.com", IpAddr::V4(Ipv4Addr::LOCALHOST)).is_err(),
        "allowlisted DNS domain resolving to 127.0.0.1 must be denied"
    );
    assert!(
        check_resolved_ip(
            &f,
            "rebind.example.com",
            IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        )
        .is_err(),
        "allowlisted DNS domain resolving to metadata IP must be denied"
    );
    assert!(
        check_resolved_ip(
            &f,
            "api.corp.example",
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))
        )
        .is_err(),
        "allowlisted wildcard DNS domain resolving to RFC1918 must be denied"
    );
    assert!(
        check_resolved_ip(
            &f,
            "rebind.example.com",
            IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))
        )
        .is_ok(),
        "public IP for allowlisted DNS domain remains permitted"
    );

    // Literal 127.0.0.1 is permitted ONLY when explicitly allowlisted
    let f_ip = filter(&["127.0.0.1"], &[]);
    assert!(
        resolve_pinned(&f_ip, "127.0.0.1", 8080).is_ok(),
        "explicitly allowlisted IP literal 127.0.0.1 must be permitted"
    );
    let f_empty = filter(&[], &[]);
    assert!(
        resolve_pinned(&f_empty, "127.0.0.1", 8080).is_err(),
        "non-allowlisted IP literal 127.0.0.1 must be denied"
    );
    // `localhost` is permitted when explicitly allowlisted
    let f_lh = filter(&["localhost"], &[]);
    assert!(
        check_resolved_ip(&f_lh, "localhost", IpAddr::V4(Ipv4Addr::LOCALHOST)).is_ok(),
        "explicitly allowlisted localhost must be permitted"
    );
}

#[test]
fn ip_is_local_expanded_matrix() {
    let must_be_local = [
        "100.64.0.1",
        "100.100.100.200",
        "0.1.2.3",
        "198.18.0.1",
        "192.0.0.1",
        "224.0.0.1",
        "240.0.0.1",
        "64:ff9b::169.254.169.254",
        // RFC 8215 local-use NAT64 prefix: embeds a loopback target
        "64:ff9b:1::7f00:1",
        "64:ff9b:1::a9fe:a9fe",
        // deprecated site-local space, next to link-local
        "fec0::1",
        "feff::1",
        "::ffff:100.64.0.1",
        "::127.0.0.1",
        "2002::1",
        "2001::1",
        "ff02::1",
    ];
    for raw in must_be_local {
        let Ok(ip) = raw.parse::<IpAddr>() else {
            panic!("test IP {raw} failed to parse");
        };
        assert!(ip_is_local(ip), "{raw} must be classified as local");
    }

    let must_be_public = [
        "8.8.8.8",
        "1.1.1.1",
        "2606:4700::1111",
        "::ffff:8.8.8.8",
        "64:ff9b:2::1",
        "2001:4860::1",
    ];
    for raw in must_be_public {
        let Ok(ip) = raw.parse::<IpAddr>() else {
            panic!("test IP {raw} failed to parse");
        };
        assert!(!ip_is_local(ip), "{raw} must remain public");
    }
}

#[test]
fn http_smuggling_and_authority_hardening() {
    let (port, _rx) = spawn_capture_server("GET /upper");
    let Ok(proxy) = NetProxy::spawn(filter(&["127.0.0.1"], &["evil.example"])) else {
        panic!("failed to spawn proxy");
    };

    // 1. Duplicate Host headers -> 400 Bad Request
    let dup_host = format!(
        "GET http://127.0.0.1:{port}/ HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Host: 127.0.0.1\r\n\r\n"
    );
    let resp = roundtrip(proxy.addr(), &dup_host);
    assert!(
        resp.contains("400 Bad Request"),
        "duplicate Host must be rejected with 400: {resp}"
    );

    // 2. Host / absolute-URI mismatch -> 400 Bad Request
    let mismatch = format!(
        "GET http://127.0.0.1:{port}/ HTTP/1.1\r\n\
         Host: evil.example\r\n\r\n"
    );
    let resp = roundtrip(proxy.addr(), &mismatch);
    assert!(
        resp.contains("400 Bad Request"),
        "Host/URI mismatch must be rejected with 400: {resp}"
    );

    // 3. Uppercase HTTP:// must be parsed as absolute-form (not origin-form)
    let upper_denied = "GET HTTP://evil.example/secret HTTP/1.1\r\nHost: evil.example\r\n\r\n";
    let resp = roundtrip(proxy.addr(), upper_denied);
    assert!(
        resp.contains("403 Forbidden"),
        "uppercase HTTP:// to denied host must be 403: {resp}"
    );

    let upper_ok = format!(
        "GET HTTP://127.0.0.1:{port}/upper HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\r\n"
    );
    let resp = roundtrip(proxy.addr(), &upper_ok);
    assert!(
        resp.contains("captured-ok"),
        "uppercase HTTP:// to allowlisted host must succeed: {resp}"
    );

    // 4. Bracketed IPv6 port 0 -> 400 Bad Request
    let resp = roundtrip(proxy.addr(), "CONNECT [::1]:0 HTTP/1.1\r\n\r\n");
    assert!(
        resp.contains("400 Bad Request"),
        "[::1]:0 must be rejected with 400: {resp}"
    );

    // 5. Bracketed IPv6 trailing garbage -> 400 Bad Request
    let resp = roundtrip(proxy.addr(), "CONNECT [::1]junk HTTP/1.1\r\n\r\n");
    assert!(
        resp.contains("400 Bad Request"),
        "[::1]junk must be rejected with 400: {resp}"
    );
}

#[test]
fn seatbelt_profile_rule_order_and_hardening() {
    let restricted = Policy::Fs {
        allow_write: vec![PathBuf::from("/tmp/work")],
        allow_net: false,
        pass_env: Vec::new(),
        net: NetDomains {
            allow: vec!["api.example.com".to_string()],
            deny: Vec::new(),
        },
        protect_git_internals: true,
    };

    let profile = seatbelt_profile(&restricted);
    let Some(deny_pos) = profile.find("(deny network*)") else {
        panic!("missing (deny network*) in profile: {profile}");
    };
    let Some(allow_pos) = profile.find("(allow network-outbound (remote ip \"localhost:*\"))")
    else {
        panic!("missing loopback allow in profile: {profile}");
    };
    assert!(
        deny_pos < allow_pos,
        "SBPL is last-match-wins: (deny network*) must appear BEFORE (allow network-outbound ...): {profile}"
    );
    assert!(
        !profile.contains("/dev/shm"),
        "/dev/shm must not be writable by default: {profile}"
    );

    let scoped = seatbelt_profile_with_port(&restricted, Some(45678));
    let Some(deny_pos) = scoped.find("(deny network*)") else {
        panic!("missing (deny network*) in port-scoped profile: {scoped}");
    };
    let Some(allow_pos) = scoped.find("(allow network-outbound (remote ip \"localhost:45678\"))")
    else {
        panic!("missing port-scoped loopback allow in profile: {scoped}");
    };
    assert!(
        deny_pos < allow_pos,
        "port-scoped loopback allow must follow (deny network*): {scoped}"
    );

    let argv = seatbelt_argv(&profile, "true");
    assert_eq!(
        argv.first().map(String::as_str),
        Some("/usr/bin/sandbox-exec"),
        "seatbelt_argv must use absolute /usr/bin/sandbox-exec: {argv:?}"
    );

    // Defense-in-depth newline/CR escaping in seatbelt_quote
    let newline_policy = Policy::fs(vec![PathBuf::from("/tmp/a\n(allow file-write*)\r")]);
    assert!(seatbelt_profile_check(&newline_policy).is_err());
    let escaped_profile = seatbelt_profile(&newline_policy);
    assert!(
        escaped_profile.contains("\\n(allow file-write*)\\r"),
        "newlines and CRs must be escaped in SBPL string literals: {escaped_profile}"
    );
}

#[test]
fn windows_fail_closed_and_landlock_priority_over_firejail() {
    // On Windows, detection MUST always return None even if bwrap/firejail
    // or any other backend reports available.
    assert_eq!(
        detect_tool_for_os(true, true, true, true, true),
        None,
        "Windows must always fail closed"
    );
    assert_eq!(detect_tool_for_os(true, true, false, false, false), None);

    // On non-Windows: bwrap > landlock > firejail > seatbelt
    assert_eq!(
        detect_tool_for_os(false, true, true, true, true),
        Some(Tool::Bubblewrap)
    );
    assert_eq!(
        detect_tool_for_os(false, false, true, true, true),
        Some(Tool::Landlock),
        "Landlock must take priority over Firejail"
    );
    assert_eq!(
        detect_tool_for_os(false, false, false, true, true),
        Some(Tool::Firejail)
    );
    assert_eq!(
        detect_tool_for_os(false, false, false, false, true),
        Some(Tool::Seatbelt)
    );
    assert_eq!(detect_tool_for_os(false, false, false, false, false), None);
}

#[test]
fn proxy_unconditionally_refuses_registered_control_port() {
    // Bind a mock control-plane listener on loopback and register its port.
    let ctrl_listener = match TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(e) => panic!("bind control listener: {e}"),
    };
    let ctrl_port = match ctrl_listener.local_addr() {
        Ok(a) => a.port(),
        Err(e) => panic!("control local_addr: {e}"),
    };
    register_control_port(ctrl_port);
    assert!(
        is_control_port(ctrl_port),
        "registered port must report true in is_control_port"
    );

    // Even when 127.0.0.1, localhost, and ::1 are explicitly allowlisted,
    // the proxy MUST unconditionally refuse requests to the control port.
    let f = filter(&["127.0.0.1", "localhost", "::1"], &[]);
    let proxy = match NetProxy::spawn(f.clone()) {
        Ok(p) => p,
        Err(e) => panic!("NetProxy::spawn: {e}"),
    };

    // Plain HTTP absolute-form to 127.0.0.1 and localhost -> 403
    for host in ["127.0.0.1", "localhost"] {
        let req = format!(
            "GET http://{host}:{ctrl_port}/health HTTP/1.1\r\n\
             Host: {host}:{ctrl_port}\r\n\r\n"
        );
        let resp = roundtrip(proxy.addr(), &req);
        assert!(
            resp.contains("403 Forbidden"),
            "HTTP to registered control port via {host} must be 403 even when allowlisted: {resp}"
        );
        assert!(
            resp.contains("control-plane"),
            "403 body should identify control-plane refusal: {resp}"
        );

        let connect_req = format!("CONNECT {host}:{ctrl_port} HTTP/1.1\r\n\r\n");
        let connect_resp = roundtrip(proxy.addr(), &connect_req);
        assert!(
            connect_resp.contains("403 Forbidden"),
            "CONNECT to registered control port via {host} must be 403 even when allowlisted: {connect_resp}"
        );
    }

    // Direct resolve_pinned check also rejects 127.0.0.1 / ::1 / 0.0.0.0 on the control port.
    for target in ["127.0.0.1", "::1", "0.0.0.0", "localhost"] {
        assert!(
            resolve_pinned(&f, target, ctrl_port).is_err(),
            "resolve_pinned must refuse {target}:{ctrl_port}"
        );
    }

    // Sanity check: an UNREGISTERED loopback port with the same allowlist still works.
    let (other_port, _rx) = spawn_capture_server("GET /ok ");
    let ok_req = format!(
        "GET http://127.0.0.1:{other_port}/ok HTTP/1.1\r\n\
         Host: 127.0.0.1:{other_port}\r\n\r\n"
    );
    let ok_resp = roundtrip(proxy.addr(), &ok_req);
    assert!(
        ok_resp.contains("captured-ok"),
        "unregistered allowlisted loopback port should still succeed: {ok_resp}"
    );
    drop(ctrl_listener);
}

#[test]
fn bwrap_argv_overlays_git_internals_read_only_after_workspace_bind() {
    let base = std::env::temp_dir().join(format!("ka-bwrap-git-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let hooks = base.join(".git/hooks");
    if let Err(e) = std::fs::create_dir_all(&hooks) {
        panic!("create .git/hooks: {e}");
    }
    let git_cfg = base.join(".git/config");
    if let Err(e) = std::fs::write(&git_cfg, "[core]\n\trepositoryformatversion = 0\n") {
        panic!("write .git/config: {e}");
    }
    let canon_ws = std::fs::canonicalize(&base).unwrap_or_else(|_| base.clone());
    let canon_hooks = canon_ws.join(".git/hooks").to_string_lossy().into_owned();
    let canon_cfg = canon_ws.join(".git/config").to_string_lossy().into_owned();
    let canon_ws_str = canon_ws.to_string_lossy().into_owned();

    let find_triple = |argv: &[String], flag: &str, path: &str| -> Option<usize> {
        argv.windows(3)
            .position(|w| w[0] == flag && w[1] == path && w[2] == path)
    };

    // 1. Default SandboxConfig (protect_git_internals defaults to true) emits
    // --ro-bind overlays for .git/hooks and .git/config AFTER the workspace --bind.
    let cfg = SandboxConfig {
        mode: Some("fs".into()),
        ..Default::default()
    };
    let policy = match policy_from_config(&cfg, &base) {
        Ok(p) => p,
        Err(e) => panic!("policy_from_config: {e}"),
    };
    let argv = match bwrap_argv(&policy, "true", &base) {
        Ok(a) => a,
        Err(e) => panic!("bwrap_argv: {e}"),
    };
    let Some(ws_bind_pos) = find_triple(&argv, "--bind", &canon_ws_str) else {
        panic!("missing workspace --bind in bwrap argv: {argv:?}");
    };
    let Some(hooks_ro_pos) = find_triple(&argv, "--ro-bind", &canon_hooks) else {
        panic!("missing .git/hooks --ro-bind overlay in bwrap argv: {argv:?}");
    };
    let Some(cfg_ro_pos) = find_triple(&argv, "--ro-bind", &canon_cfg) else {
        panic!("missing .git/config --ro-bind overlay in bwrap argv: {argv:?}");
    };
    assert!(
        hooks_ro_pos > ws_bind_pos,
        ".git/hooks --ro-bind must come AFTER workspace --bind: {argv:?}"
    );
    assert!(
        cfg_ro_pos > ws_bind_pos,
        ".git/config --ro-bind must come AFTER workspace --bind: {argv:?}"
    );

    // 2. When protect_git_internals = false, no .git overlays are added.
    let unprotected_cfg = SandboxConfig {
        mode: Some("fs".into()),
        protect_git_internals: Some(false),
        ..Default::default()
    };
    let unprotected = match policy_from_config(&unprotected_cfg, &base) {
        Ok(p) => p,
        Err(e) => panic!("policy_from_config unprotected: {e}"),
    };
    let unprotected_argv = match bwrap_argv(&unprotected, "true", &base) {
        Ok(a) => a,
        Err(e) => panic!("bwrap_argv unprotected: {e}"),
    };
    assert!(
        find_triple(&unprotected_argv, "--ro-bind", &canon_hooks).is_none(),
        "protect_git_internals=false must omit .git/hooks --ro-bind: {unprotected_argv:?}"
    );
    assert!(
        find_triple(&unprotected_argv, "--ro-bind", &canon_cfg).is_none(),
        "protect_git_internals=false must omit .git/config --ro-bind: {unprotected_argv:?}"
    );

    // 3. A workspace WITHOUT .git/hooks or .git/config succeeds cleanly without failing.
    let no_git = std::env::temp_dir().join(format!("ka-bwrap-nogit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&no_git);
    if let Err(e) = std::fs::create_dir_all(&no_git) {
        panic!("create no_git dir: {e}");
    }
    let no_git_policy = Policy::fs(vec![no_git.clone()]);
    let no_git_argv = match bwrap_argv(&no_git_policy, "true", &no_git) {
        Ok(a) => a,
        Err(e) => panic!("bwrap_argv without .git must not fail: {e}"),
    };
    assert!(
        !no_git_argv.iter().any(|a| a.contains(".git/hooks")),
        "missing .git/hooks must not be added to argv: {no_git_argv:?}"
    );

    let _ = std::fs::remove_dir_all(&base);
    let _ = std::fs::remove_dir_all(&no_git);
}

#[test]
fn bwrap_argv_protects_a_missing_hooks_dir_by_creating_it() {
    // F5: a `.git` WITHOUT hooks/ used to be skipped entirely (the
    // exists() gate) — the child could `mkdir .git/hooks` inside the
    // writable workspace and plant a malicious hook that later runs
    // OUTSIDE the sandbox. The hooks dir is created at argv-build time
    // so the ro-bind overlay can cover it.
    let base = std::env::temp_dir().join(format!("ka-bwrap-hooks-missing-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    if let Err(e) = std::fs::create_dir_all(base.join(".git")) {
        panic!("create .git: {e}");
    }
    if let Err(e) = std::fs::write(base.join(".git/config"), "[core]\n") {
        panic!("write .git/config: {e}");
    }
    let canon = std::fs::canonicalize(&base).unwrap_or_else(|_| base.clone());
    let cfg = SandboxConfig {
        mode: Some("fs".into()),
        ..Default::default()
    };
    let policy = match policy_from_config(&cfg, &base) {
        Ok(p) => p,
        Err(e) => panic!("policy_from_config: {e}"),
    };
    let argv = match bwrap_argv(&policy, "true", &base) {
        Ok(a) => a,
        Err(e) => panic!("bwrap_argv: {e}"),
    };
    assert!(
        base.join(".git/hooks").is_dir(),
        "missing hooks dir created before the overlay: {argv:?}"
    );
    let find_triple = |argv: &[String], flag: &str, path: &str| -> bool {
        argv.windows(3)
            .any(|w| w[0] == flag && w[1] == path && w[2] == path)
    };
    let hooks = canon.join(".git/hooks").to_string_lossy().into_owned();
    let git_cfg = canon.join(".git/config").to_string_lossy().into_owned();
    assert!(
        find_triple(&argv, "--ro-bind", &hooks),
        "created .git/hooks must be ro-bound: {argv:?}"
    );
    assert!(
        find_triple(&argv, "--ro-bind", &git_cfg),
        ".git/config must be ro-bound: {argv:?}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

/// Containment hardening (WP-03): the bwrap network namespace, the git
/// internals protected by every backend, and environment hygiene.
mod containment {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    // the bwrap suites are unix-only; elsewhere their fixtures are unused
    #![cfg_attr(not(unix), allow(dead_code))]

    use super::*;
    #[cfg(unix)]
    use ka_sandbox::{PROXY_BRIDGE_ARG, landlock_argv};

    // ---------------------------------------------------------------- bwrap netns

    /// The one restricted policy every restricted test of this binary uses:
    /// the process-global proxy is swapped whenever the domain lists change,
    /// so a second spelling would pull the socket out from under a sibling.
    fn restricted_policy(allow_write: Vec<PathBuf>) -> Policy {
        Policy::Fs {
            allow_write,
            allow_net: false,
            pass_env: Vec::new(),
            net: NetDomains {
                allow: vec!["127.0.0.1".into()],
                deny: Vec::new(),
            },
            protect_git_internals: true,
        }
    }

    /// Install ka-sandbox's python stand-in as the bwrap sandbox init (this
    /// test binary cannot dispatch `ka-sandbox-proxy-bridge`); `None` without
    /// python3, and the launch-level checks are skipped.
    #[cfg(unix)]
    fn install_bridge_helper() -> Option<PathBuf> {
        static ONCE: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
        ONCE.get_or_init(|| {
            let python = Command::new("python3")
                .args(["-c", "import sys; print(sys.executable)"])
                .output()
                .ok()
                .filter(|out| out.status.success())
                .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
                .filter(|path| !path.is_empty())?;
            // helpers of test processes that are gone are dead weight
            sweep_stale_helpers("ka-sbx-test-bridge-");
            let dir =
                std::env::temp_dir().join(format!("ka-sbx-test-bridge-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).ok()?;
            let script = include_str!("support/proxy_bridge_helper.py").replacen(
                "#!/usr/bin/env python3",
                &format!("#!{python}"),
                1,
            );
            let path = dir.join("proxy_bridge.py");
            std::fs::write(&path, script).ok()?;
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).ok()?;
            ka_sandbox::set_proxy_bridge_exe(path.clone());
            Some(path)
        })
        .clone()
    }

    /// Remove `<temp>/<prefix><pid>` directories whose pid is gone (`/proc`
    /// is the oracle; without it nothing is swept).
    fn sweep_stale_helpers(prefix: &str) {
        let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
            return;
        };
        if !PathBuf::from("/proc/self").exists() {
            return;
        }
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(pid) = name.strip_prefix(prefix) else {
                continue;
            };
            if !pid.is_empty()
                && pid.bytes().all(|b| b.is_ascii_digit())
                && !PathBuf::from(format!("/proc/{pid}")).exists()
            {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }

    fn scratch(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "ka-bwrap-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::canonicalize(&base).unwrap_or(base)
    }

    /// Whether bwrap can build an unshared sandbox for this user at all
    /// (user namespaces, or a setuid bwrap); without it the launch-level
    /// checks are skipped.
    #[cfg(target_os = "linux")]
    fn bwrap_works() -> bool {
        Command::new("bwrap")
            .args([
                "--unshare-all",
                "--die-with-parent",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--",
                "true",
            ])
            .output()
            .map(|out| out.status.success())
            .unwrap_or(false)
    }

    #[cfg(not(target_os = "linux"))]
    fn bwrap_works() -> bool {
        false
    }

    /// A domain-restricted policy keeps the bwrap child in the unshared
    /// network namespace: `--share-net` is never emitted, the host proxy is
    /// reached only through the sandbox bridge over a read-only socket
    /// directory mounted after the writable binds, and the host proxy URL
    /// never rides `--setenv` (the bridge sets a namespace-local one).
    #[cfg(unix)]
    #[test]
    fn bwrap_restricted_policy_never_shares_the_host_network() {
        let ws = scratch("argv");
        let argv = bwrap_argv(&restricted_policy(vec![ws.clone()]), "true", &ws).unwrap();
        assert!(
            !argv.contains(&"--share-net".to_string()),
            "a domain-restricted policy must keep --unshare-net: {argv:?}"
        );
        assert!(
            argv.contains(&"--unshare-all".to_string()),
            "the namespace stays unshared: {argv:?}"
        );
        // the sandbox init is the bridge: <launcher> <sock> -- sh -c <cmd>
        let sep = argv
            .iter()
            .rposition(|a| a == "--")
            .expect("the bridge's `--` separator");
        assert!(
            argv.ends_with(&["sh".to_string(), "-c".to_string(), "true".to_string()]),
            "{argv:?}"
        );
        let sock = PathBuf::from(&argv[sep - 1]);
        assert!(
            sock.exists() && sock.file_name() == Some(std::ffi::OsStr::new("ka-proxy.sock")),
            "{}",
            sock.display()
        );
        let dir = sock.parent().unwrap().to_string_lossy().into_owned();
        let dir_mode = {
            use std::os::unix::fs::PermissionsExt;
            std::fs::metadata(sock.parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777
        };
        assert_eq!(
            dir_mode & 0o077,
            0,
            "owner-only socket directory: {dir_mode:o}"
        );
        let ro = argv
            .windows(3)
            .position(|w| w[0] == "--ro-bind" && w[1] == dir && w[2] == dir)
            .expect("the socket directory is mounted read-only");
        let last_bind = argv.iter().rposition(|a| a == "--bind").unwrap();
        let ro_bind_root = argv.iter().position(|a| a == "--ro-bind").unwrap();
        assert!(ro > last_bind, "after the writable binds: {argv:?}");
        assert!(
            ro_bind_root < last_bind,
            "the read-only root comes first: {argv:?}"
        );
        let setenv = |name: &str| {
            argv.windows(3)
                .find(|w| w[0] == "--setenv" && w[1] == name)
                .map(|w| w[2].clone())
        };
        for name in ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"] {
            assert!(
                setenv(name).is_none(),
                "{name} must not name the host port: {argv:?}"
            );
        }
        assert!(
            setenv("NO_PROXY").is_some() && setenv("no_proxy").is_some(),
            "{argv:?}"
        );
        // the launcher: this binary plus the subcommand, or — once a sibling
        // test installed the stand-in — the stand-in alone (no subcommand
        // word). Both launch `<launcher> <sock> -- sh -c <cmd>`.
        if argv[sep - 2] == PROXY_BRIDGE_ARG {
            assert_eq!(
                PathBuf::from(&argv[sep - 3]),
                std::env::current_exe().unwrap(),
                "the bridge is this binary, re-exec'd: {argv:?}"
            );
        } else if let Some(helper) = install_bridge_helper() {
            assert_eq!(PathBuf::from(&argv[sep - 2]), helper, "{argv:?}");
        }
        // with the stand-in installed the subcommand word disappears
        if let Some(helper) = install_bridge_helper() {
            let argv = bwrap_argv(&restricted_policy(vec![ws.clone()]), "true", &ws).unwrap();
            // the layout is one element shorter now: re-find the separator
            let sep = argv
                .iter()
                .rposition(|a| a == "--")
                .expect("the bridge's `--` separator");
            assert_eq!(PathBuf::from(&argv[sep - 2]), helper, "{argv:?}");
            assert!(!argv.contains(&PROXY_BRIDGE_ARG.to_string()), "{argv:?}");
        }
        let _ = std::fs::remove_dir_all(&ws);
    }

    /// Without domain lists a bwrap child is simply offline — no bridge, no
    /// `--share-net` — and only an explicit full-network grant re-shares the
    /// stack. A restricted policy never does, grant or not: the proxy IS its
    /// network story.
    #[cfg(unix)]
    #[test]
    fn bwrap_full_network_grant_shares_net_only_without_domains() {
        let ws = scratch("sharenet");
        let plain = Policy::fs(vec![ws.clone()]);
        let argv = bwrap_argv(&plain, "true", &ws).unwrap();
        assert!(!argv.contains(&"--share-net".to_string()), "{argv:?}");
        assert!(argv.ends_with(&["sh".to_string(), "-c".to_string(), "true".to_string()]));
        let granted = Policy::Fs {
            allow_net: true,
            allow_write: vec![ws.clone()],
            pass_env: Vec::new(),
            net: NetDomains::default(),
            protect_git_internals: true,
        };
        let argv = bwrap_argv(&granted, "true", &ws).unwrap();
        assert!(argv.contains(&"--share-net".to_string()), "{argv:?}");
        let mut restricted_granted = restricted_policy(vec![ws.clone()]);
        if let Policy::Fs { allow_net, .. } = &mut restricted_granted {
            *allow_net = true;
        }
        let argv = bwrap_argv(&restricted_granted, "true", &ws).unwrap();
        assert!(
            !argv.contains(&"--share-net".to_string()),
            "a restricted policy never re-shares the host network: {argv:?}"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    /// A registered control-plane port rides into the sandbox the same way
    /// (CVE-2026-82533): bwrap's `--clearenv` would otherwise drop it.
    #[cfg(unix)]
    #[test]
    fn bwrap_argv_carries_control_ports_into_the_sandbox() {
        let ctrl = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = ctrl.local_addr().unwrap().port();
        register_control_port(port);
        let ws = scratch("ctrl");
        let argv = bwrap_argv(&Policy::fs(vec![ws.clone()]), "true", &ws).unwrap();
        let carried = argv
            .windows(3)
            .find(|w| w[0] == "--setenv" && w[1] == "KA_CONTROL_PORTS")
            .map(|w| w[2].clone())
            .expect("KA_CONTROL_PORTS survives --clearenv");
        assert!(
            carried.split(',').any(|p| p == port.to_string()),
            "{port} must be carried: {carried}"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    /// End to end on a bwrap host: the sandboxed child has NO network but the
    /// bridge. Raw sockets to the host fixture, to the registered
    /// control-plane port and to the host proxy's own port are all refused
    /// ("connection refused" inside the namespace — there is no host
    /// loopback), UDP is unreachable, and the bridge itself reaches only what
    /// the host proxy allows: the allowlisted origin yes, a denied host and
    /// the control plane no.
    #[cfg(unix)]
    #[test]
    fn bwrap_sandboxed_child_cannot_bypass_the_domain_proxy() {
        if install_bridge_helper().is_none() || !bwrap_works() {
            return; // needs python3 (the bridge stand-in) and a working bwrap
        }
        let ws = scratch("e2e");
        let (fixture, _rx) = spawn_capture_server("GET /via-proxy");
        let ctrl = TcpListener::bind("127.0.0.1:0").unwrap();
        let ctrl_port = ctrl.local_addr().unwrap().port();
        register_control_port(ctrl_port);
        let policy = restricted_policy(vec![ws.clone()]);
        // the host proxy's own loopback port — unreachable from inside
        let host_proxy_port = ka_sandbox::proxy_env(&policy)
            .unwrap()
            .expect("restricted policy starts the proxy")
            .addr
            .port();
        let probe_script = r#"set +u
port=${HTTP_PROXY##*:}
echo "proxy=$HTTP_PROXY"
echo "all_proxy=$ALL_PROXY"
echo "control_env=${KA_CONTROL_PORTS:-unset}"
# a RAW socket to a host loopback port (a subshell keeps the fd local)
raw() { if (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; then echo "$2=reached"; else echo "$2=blocked"; fi; }
raw __FIXTURE__ raw-fixture
raw __CTRL__ raw-control
raw __HOSTPROXY__ raw-host-proxy
# the same raw socket, but to the bridge, speaking the proxy protocol
via_proxy() {
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then echo "$1=bridge-unreachable"; return; fi
    exec 3<>"/dev/tcp/127.0.0.1/$port"
    printf '%b' "$3" >&3
    body=$(timeout 5 cat <&3 | tr -d '\r')
    echo "$1=$(printf '%s' "$body" | head -n 1)"
    if [ -n "$2" ]; then echo "$1-body=$(printf '%s' "$body" | grep -c "$2")"; fi
    exec 3>&- 3<&-
}
via_proxy via-proxy captured-ok 'CONNECT 127.0.0.1:__FIXTURE__ HTTP/1.1\r\n\r\nGET /via-proxy HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n'
via_proxy control-via-proxy '' 'CONNECT 127.0.0.1:__CTRL__ HTTP/1.1\r\n\r\n'
via_proxy denied-via-proxy '' 'CONNECT denied.example:443 HTTP/1.1\r\n\r\n'
via_proxy plain-http '' 'GET http://127.0.0.1:__FIXTURE__/via-proxy HTTP/1.1\r\nHost: 127.0.0.1:__FIXTURE__\r\n\r\n'
python3 -c '
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(2)
try:
    s.sendto(b"\x00", ("1.1.1.1", 53)); s.recvfrom(512); print("udp=reachable")
except OSError as e:
    print("udp=blocked:", e.errno)
'
"#;
        let probe_script = probe_script
            .replace("__FIXTURE__", &fixture.to_string())
            .replace("__CTRL__", &ctrl_port.to_string())
            .replace("__HOSTPROXY__", &host_proxy_port.to_string());
        assert!(
            !probe_script.contains("__"),
            "every placeholder substituted: {probe_script}"
        );
        let probe = ws.join("probe.sh");
        std::fs::write(&probe, probe_script).unwrap();
        let script = probe.display().to_string();
        // the command runs under `sh -c`; bash gives the raw-socket probes
        let command = format!("bash {}", sh_quote(&script));
        let argv = bwrap_argv(&policy, &command, &ws).unwrap();
        let out = Command::new(&argv[0])
            .args(&argv[1..])
            .output()
            .expect("bwrap launches");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "probe failed: {stdout}\n{stderr}");
        for line in [
            "all_proxy=http://127.0.0.1:",
            "raw-fixture=blocked",
            "raw-control=blocked",
            "raw-host-proxy=blocked",
            "via-proxy=HTTP/1.1 200 Connection Established",
            "via-proxy-body=1",
            "plain-http=HTTP/1.1 200 OK",
            "control-via-proxy=HTTP/1.1 403 Forbidden",
            "denied-via-proxy=HTTP/1.1 403 Forbidden",
            "udp=blocked",
        ] {
            assert!(
                stdout.lines().any(|l| l.starts_with(line)),
                "missing {line:?} in sandbox output:\n{stdout}\n{stderr}"
            );
        }
        // the child's proxy is the bridge's own namespace-local listener,
        // never the host proxy's port
        let proxy_line = stdout
            .lines()
            .find(|l| l.starts_with("proxy=http://127.0.0.1:"))
            .expect("proxy env line");
        let bridge_port: u16 = proxy_line.rsplit(':').next().unwrap().parse().unwrap();
        assert_ne!(bridge_port, host_proxy_port);
        // sibling tests register their own ports; the list is comma-separated
        let carried = stdout
            .lines()
            .find_map(|l| l.strip_prefix("control_env="))
            .unwrap_or_default();
        assert!(
            carried.split(',').any(|p| p == ctrl_port.to_string()),
            "control port {ctrl_port} must reach the child: {stdout}"
        );
        let _ = std::fs::remove_dir_all(&ws);
    }

    /// POSIX single-quote a fragment for `sh -c`.
    fn sh_quote(text: &str) -> String {
        format!("'{}'", text.replace('\'', "'\\''"))
    }

    // ------------------------------------------------------- git internals (argv)

    /// Every backend's argv/profile carries the WHOLE protected set for a
    /// worktree checkout: the pointer file, its git dir's commondir and
    /// per-worktree config, and the main repository's hooks/config/info.
    #[cfg(unix)]
    #[test]
    fn every_backend_protects_worktree_pointer_files_and_their_git_dirs() {
        let base = scratch("worktree");
        let main = base.join("main");
        let git = main.join(".git");
        std::fs::create_dir_all(git.join("hooks")).unwrap();
        std::fs::create_dir_all(git.join("info")).unwrap();
        std::fs::write(
            git.join("config"),
            "[core]\n[extensions]\n\tworktreeConfig = true\n",
        )
        .unwrap();
        std::fs::create_dir_all(git.join("modules/sub/hooks")).unwrap();
        std::fs::write(git.join("modules/sub/config"), "[core]\n").unwrap();
        let wt_git = git.join("worktrees/wt");
        std::fs::create_dir_all(&wt_git).unwrap();
        std::fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        let wt = base.join("wt");
        std::fs::create_dir_all(&wt).unwrap();
        std::fs::write(wt.join(".git"), "gitdir: ../main/.git/worktrees/wt\n").unwrap();

        let protected = [
            wt.join(".git"),
            wt_git.join("commondir"),
            wt_git.join("config.worktree"),
            git.join("hooks"),
            git.join("config"),
            git.join("info"),
        ];
        // bwrap: read-only overlays after the workspace bind
        let argv = bwrap_argv(&Policy::fs(vec![wt.clone()]), "true", &wt).unwrap();
        let last_bind = argv.iter().rposition(|a| a == "--bind").unwrap();
        for path in &protected {
            let s = path.to_string_lossy().into_owned();
            let pos = argv
                .windows(3)
                .position(|w| w[0] == "--ro-bind" && w[1] == s && w[2] == s)
                .unwrap_or_else(|| panic!("{} not ro-bound: {argv:?}", path.display()));
            assert!(
                pos > last_bind,
                "{} after the writable bind: {argv:?}",
                path.display()
            );
        }
        // seatbelt: path denies after the workspace allow
        let profile = seatbelt_profile(&Policy::fs(vec![wt.clone()]));
        let allow_pos = profile.find("(allow file-write*").unwrap();
        for path in &protected {
            let line = format!("(deny file-write* (subpath \"{}\"))", path.display());
            let pos = profile
                .find(&line)
                .unwrap_or_else(|| panic!("{line} missing:\n{profile}"));
            assert!(pos > allow_pos, "SBPL is last-match-wins: {profile}");
        }
        // landlock: refuses — the pointer file sits inside the writable root
        let err = landlock_argv(&Policy::fs(vec![wt.clone()]), "true", &wt).unwrap_err();
        assert!(
            err.contains("protect_git_internals") && err.contains("refusing"),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// An ancestor repository inside a writable root is protected from a
    /// subdirectory session by every backend.
    #[cfg(unix)]
    #[test]
    fn ancestor_repo_inside_allow_write_is_protected_from_a_subdirectory() {
        let base = scratch("ancestor");
        std::fs::create_dir_all(base.join(".git/hooks")).unwrap();
        std::fs::write(base.join(".git/config"), "[core]\n").unwrap();
        let sub = base.join("proj/sub");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::create_dir_all(base.join("proj/.git")).unwrap();
        let policy = Policy::fs(vec![base.clone()]);
        let argv = bwrap_argv(&policy, "true", &sub).unwrap();
        for rel in [
            ".git/hooks",
            ".git/config",
            "proj/.git/hooks",
            "proj/.git/config",
        ] {
            let s = base.join(rel).to_string_lossy().into_owned();
            assert!(
                argv.windows(3)
                    .any(|w| w[0] == "--ro-bind" && w[1] == s && w[2] == s),
                "{rel} must be ro-bound from the subdirectory session: {argv:?}"
            );
        }
        // wrap_command's Seatbelt arm joins the cwd to the git-protect roots
        let profile = ka_sandbox::seatbelt_profile_with_cwd(&policy, None, Some(&sub));
        let allow_pos = profile.find("(allow file-write*").unwrap();
        for rel in [
            ".git/hooks",
            ".git/config",
            "proj/.git/hooks",
            "proj/.git/config",
        ] {
            let line = format!(
                "(deny file-write* (subpath \"{}\"))",
                base.join(rel).display()
            );
            let pos = profile
                .find(&line)
                .unwrap_or_else(|| panic!("{line} missing:\n{profile}"));
            assert!(pos > allow_pos, "SBPL is last-match-wins: {profile}");
        }
        let err = landlock_argv(&policy, "true", &sub).unwrap_err();
        assert!(err.contains("protect_git_internals"), "{err}");
        let _ = std::fs::remove_dir_all(&base);
    }

    // ---------------------------------------------------------- env hygiene

    /// Credential-bearing and git-override names are recognized in every
    /// spelling, and the env-inheriting backends strip them by NAME before
    /// the command runs — never by value.
    #[test]
    fn env_hygiene_names_are_classified_and_stripped_by_name() {
        for name in [
            "OPENAI_API_KEY",
            "GITHUB_TOKEN",
            "KA_SERVE_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_ACCESS_KEY_ID",
            "DB_PASSWORD",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "ANTHROPIC_API_KEY",
        ] {
            assert!(is_secret_env_name(name), "{name}");
        }
        for name in [
            "PATH",
            "HOME",
            "CARGO_TARGET_DIR",
            "GIT_AUTHOR_NAME",
            "KEYRING",
        ] {
            assert!(!is_secret_env_name(name), "{name}");
        }
        for name in [
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_COMMON_DIR",
            "GIT_SSH_COMMAND",
            "GIT_EXEC_PATH",
            "GIT_TEMPLATE_DIR",
            "GIT_CONFIG_GLOBAL",
            "GIT_CONFIG_SYSTEM",
            "GIT_CONFIG_PARAMETERS",
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_KEY_0",
            "GIT_CONFIG_VALUE_0",
        ] {
            assert!(is_git_override_env(name), "{name}");
        }
        for name in [
            "GIT_EDITOR",
            "GIT_PAGER",
            "GIT_TERMINAL_PROMPT",
            "GIT_TRACE",
        ] {
            assert!(!is_git_override_env(name), "{name}");
        }
        let argv = seatbelt_argv_with_strips(
            "(version 1)",
            &[
                "AWS_SECRET_ACCESS_KEY".to_string(),
                "GIT_CONFIG_COUNT".to_string(),
            ],
            "echo hi",
        );
        assert_eq!(
            argv,
            vec![
                "/usr/bin/sandbox-exec",
                "-p",
                "(version 1)",
                "env",
                "-u",
                "AWS_SECRET_ACCESS_KEY",
                "-u",
                "GIT_CONFIG_COUNT",
                "sh",
                "-c",
                "echo hi",
            ]
        );
        // no expansion ask ever names one
        let policy = Policy::fs(vec![PathBuf::from("/tmp")]);
        let grants = ka_sandbox::missing_grants(
            &policy,
            PathBuf::from("/tmp").as_path(),
            &[],
            &["KA_SERVE_TOKEN".to_string(), "OPENAI_API_KEY".to_string()],
            false,
        );
        assert!(
            !grants.env.iter().any(|n| is_secret_env_name(n)),
            "no secret is ever offered: {grants:?}"
        );
    }

    /// The Seatbelt profile denies READS of the credential stores unless the
    /// allowlist names one.
    #[cfg(unix)]
    #[test]
    fn seatbelt_profile_denies_credential_store_reads() {
        let home = std::env::var("HOME")
            .map(PathBuf::from)
            .expect("HOME is set on unix test hosts");
        let profile = seatbelt_profile(&Policy::fs(vec![PathBuf::from("/work/proj")]));
        let allow_pos = profile.find("(allow file-read*)\n").unwrap();
        for rel in [
            ".ssh",
            ".aws",
            ".gnupg",
            ".kube",
            ".config/ka",
            ".local/share/ka/mcp-tokens",
        ] {
            let line = format!(
                "(deny file-read* (subpath \"{}\"))",
                home.join(rel).display()
            );
            let pos = profile
                .find(&line)
                .unwrap_or_else(|| panic!("{line} missing:\n{profile}"));
            assert!(pos > allow_pos, "last-match-wins: {profile}");
        }
        assert!(seatbelt_profile_check(&Policy::fs(vec![PathBuf::from("/work/proj")])).is_ok());
    }
}
