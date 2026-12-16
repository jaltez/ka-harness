//! The landlock self-exec trampoline, usable by any embedder binary:
//! `<exe> ka-sandbox-exec <policy-json> -- <argv…>` applies the
//! landlock ruleset to itself, then execs the real argv (restrictions
//! survive execve). Fails closed: any landlock error refuses to run.
//!
//! The bwrap proxy bridge is the second hidden mode: under a
//! domain-restricted policy bwrap keeps the sandbox in an
//! `--unshare-net` namespace (no route out, no host loopback), so the
//! child cannot reach the host proxy over TCP. `<exe>
//! ka-sandbox-proxy-bridge <unix-sock> -- <argv…>` runs as the sandbox
//! init instead: it binds a namespace-local `127.0.0.1:<port>`, points
//! the proxy variables there, spawns the real argv, and relays every
//! connection byte-for-byte to the host proxy over the unix socket.
//! Nothing in the namespace can reach any network but the bridge — and
//! the bridge is the host proxy's own filter.

/// The hidden subcommand name [`wrap_command`] re-execs this binary
/// with when landlock is the enforcement backend.
pub const TRAMPOLINE_ARG: &str = "ka-sandbox-exec";

/// The hidden subcommand name bwrap runs as the sandbox init under a
/// domain-restricted policy (see the module doc).
pub const PROXY_BRIDGE_ARG: &str = "ka-sandbox-proxy-bridge";

/// Concurrent connections one bridge relays; past it a new connection
/// is closed at once, so a connection flood inside the sandbox never
/// becomes a thread flood on the host.
#[cfg(unix)]
const MAX_BRIDGE_CONNS: usize = 128;

/// Proxy URL variables the bridge points at its own namespace-local
/// listener (both letter cases, plus `ALL_PROXY` for clients that only
/// read it — inside the namespace there is nothing to reach directly).
#[cfg(unix)]
const BRIDGE_URL_VARS: [&str; 6] = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
];

/// Run the sandbox-internal proxy bridge and never return: relay until
/// the child exits, then exit with its code (bwrap propagates it). The
/// bridge is PID 1 of the sandbox's PID namespace — its exit tears the
/// namespace down, exactly like the `sh` it replaces. Returns only when
/// the bridge cannot start (fail closed: nothing runs).
#[cfg(unix)]
pub fn exec_proxy_bridge(sock: &str, argv: &[String]) -> Result<std::convert::Infallible, String> {
    std::process::exit(run_proxy_bridge(sock, argv)?);
}

/// [`exec_proxy_bridge`] without the final `exit`, for embedders and
/// tests: returns the child's exit code.
#[cfg(unix)]
pub fn run_proxy_bridge(sock: &str, argv: &[String]) -> Result<i32, String> {
    let bridge = BridgeListener::bind(sock)?;
    let (program, args) = argv
        .split_first()
        .ok_or_else(|| "sandbox-proxy-bridge: no command after --".to_string())?;
    let mut cmd = std::process::Command::new(program);
    cmd.args(args);
    for name in BRIDGE_URL_VARS {
        cmd.env(name, bridge.url());
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("sandbox-proxy-bridge: {program}: {e}"))?;
    // std's wait is not EINTR-proof on every platform: retry rather than
    // report a child that is still running as failed
    let status = loop {
        match child.wait() {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            result => break result,
        }
    }
    .map_err(|e| format!("sandbox-proxy-bridge: wait {program}: {e}"))?;
    Ok(if let Some(code) = status.code() {
        code
    } else {
        // killed by a signal: the shell's 128+signal spelling
        use std::os::unix::process::ExitStatusExt;
        128 + status.signal().unwrap_or(0)
    })
}

/// The namespace-local half of the bridge: a `127.0.0.1:0` listener in
/// the sandbox's network namespace whose accept loop relays every
/// connection to the host proxy's unix socket.
#[cfg(unix)]
#[derive(Debug)]
pub(crate) struct BridgeListener {
    addr: std::net::SocketAddr,
    /// Relays until the process exits; never joined.
    _thread: std::thread::JoinHandle<()>,
}

#[cfg(unix)]
impl BridgeListener {
    /// Bind the listener and start relaying to `sock`.
    pub(crate) fn bind(sock: &str) -> Result<Self, String> {
        use std::net::TcpListener;
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .map_err(|e| format!("sandbox-proxy-bridge: bind 127.0.0.1: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("sandbox-proxy-bridge: local_addr: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("sandbox-proxy-bridge: nonblocking: {e}"))?;
        let sock = sock.to_string();
        let thread = std::thread::Builder::new()
            .name("ka-sbx-bridge".into())
            .spawn(move || {
                let active = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                loop {
                    match listener.accept() {
                        Ok((client, _)) => {
                            let _ = client.set_nonblocking(false);
                            if active.fetch_add(1, std::sync::atomic::Ordering::AcqRel)
                                >= MAX_BRIDGE_CONNS
                            {
                                active.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                                drop(client);
                                continue;
                            }
                            let spawned = std::thread::Builder::new()
                                .name("ka-sbx-bridge-conn".into())
                                .spawn({
                                    let sock = sock.clone();
                                    let active = active.clone();
                                    move || {
                                        let _release = BridgeConn(active);
                                        // the host proxy is gone (or refuses):
                                        // closing the client leg is the
                                        // fail-closed answer — the child has
                                        // no other route
                                        if let Ok(host) =
                                            std::os::unix::net::UnixStream::connect(&sock)
                                        {
                                            pump(client, host);
                                        }
                                    }
                                });
                            if spawned.is_err() {
                                active.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                            }
                        }
                        // nonblocking accept: a short poll keeps a fresh
                        // connection's latency low without a busy loop
                        Err(_) => std::thread::sleep(std::time::Duration::from_millis(10)),
                    }
                }
            })
            .map_err(|e| format!("sandbox-proxy-bridge: spawn relay thread: {e}"))?;
        Ok(BridgeListener {
            addr,
            _thread: thread,
        })
    }

    /// The proxy URL the child's proxy variables point at.
    pub(crate) fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

/// Decrements the bridge's live-connection count when a relay ends
/// (including on panic or thread-spawn failure).
#[cfg(unix)]
struct BridgeConn(std::sync::Arc<std::sync::atomic::AtomicUsize>);

#[cfg(unix)]
impl Drop for BridgeConn {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Relay one connection byte-for-byte in both directions. Half-closes
/// propagate: EOF on a leg shuts down the write side of the other, so
/// a client that finishes its request still reads the whole response.
#[cfg(unix)]
fn pump(client: std::net::TcpStream, host: std::os::unix::net::UnixStream) {
    fn half<R: std::io::Read, W>(mut from: R, mut to: W, shut: impl FnOnce(&W))
    where
        W: std::io::Write,
    {
        let mut buf = [0u8; 16 * 1024];
        loop {
            match from.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if to.write_all(&buf[..n]).is_err() {
                        break;
                    }
                }
            }
        }
        shut(&to);
    }
    let (Ok(client_back), Ok(host_back)) = (client.try_clone(), host.try_clone()) else {
        return;
    };
    let up = std::thread::Builder::new()
        .name("ka-sbx-bridge-up".into())
        .spawn(move || {
            half(client, host, |host: &std::os::unix::net::UnixStream| {
                let _ = host.shutdown(std::net::Shutdown::Write);
            })
        });
    // without the client→host leg there is nothing to relay: both legs
    // drop with the failed spawn, closing the connection
    let Ok(up) = up else { return };
    half(host_back, client_back, |client: &std::net::TcpStream| {
        let _ = client.shutdown(std::net::Shutdown::Write);
    });
    let _ = up.join();
}

/// Apply the landlock policy named by `policy_json`, then exec `argv`.
/// Returns only on failure (exec never returns on success). The policy
/// JSON is `{"writable":[…], "net":bool, "env":[…]}` — the net/env
/// fields carry sandbox-expansion grants.
#[cfg(target_os = "linux")]
pub fn exec_trampoline(
    policy_json: &str,
    argv: &[String],
) -> Result<std::convert::Infallible, String> {
    use std::os::unix::process::CommandExt;

    let parsed: serde_json::Value =
        serde_json::from_str(policy_json).map_err(|e| format!("sandbox policy: {e}"))?;
    let writable: Vec<std::path::PathBuf> = parsed
        .get("writable")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(std::path::PathBuf::from))
                .collect()
        })
        .unwrap_or_default();
    let allow_net = parsed.get("net").and_then(|v| v.as_bool()).unwrap_or(false);
    let env_names: Vec<String> = parsed
        .get("env")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    // PERM-03: TCP ports the child may still CONNECT to (the loopback
    // proxy's port under a domain-scoped policy) even though network is
    // otherwise denied. Landlock's network rules are port-granular —
    // any address on such a port is reachable; the proxy's own domain
    // filter is what scopes the destination.
    let net_ports: Vec<u16> = parsed
        .get("net_ports")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().map(|p| p as u16))
                .collect()
        })
        .unwrap_or_default();
    // PERM-03: explicit proxy env pairs — the dynamic loopback proxy URL
    // is not in the parent environment, so it rides the policy itself
    let env_pairs: Vec<(String, String)> = parsed
        .get("env_pairs")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| {
                    let pair = x.as_array()?;
                    Some((
                        pair.first()?.as_str()?.to_string(),
                        pair.get(1)?.as_str()?.to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default();
    let (program, args) = argv
        .split_first()
        .ok_or_else(|| "sandbox-exec: no command after --".to_string())?;
    // defense in depth: even though wrap_command resolves entries, any
    // embedder can hand us a policy — re-resolve and refuse (fail
    // closed) anything that lands on or above a broad root via symlink
    let writable: Vec<std::path::PathBuf> = writable
        .iter()
        .map(|w| crate::resolve_writable(w.as_path()))
        .collect::<Result<_, _>>()?;
    apply_landlock(&writable, allow_net, &net_ports)?;
    // parity with bwrap --clearenv: the sandboxed command must not see
    // the parent's environment (provider API keys live there). PATH is
    // re-set to the bare minimum so plain commands still resolve; env
    // grants re-set their variables from this process's environment
    // (the trampoline still sees the parent's values).
    let passed: Vec<(String, String)> = env_names
        .iter()
        .filter_map(|name| std::env::var(name).ok().map(|value| (name.clone(), value)))
        .collect();
    let mut cmd = std::process::Command::new(program);
    cmd.args(args);
    cmd.env_clear();
    cmd.env("PATH", "/usr/local/bin:/usr/bin:/bin");
    for (name, value) in passed {
        cmd.env(name, value);
    }
    // PERM-03: the domain-scoped policy's proxy env rides the policy
    // (the URL is dynamic — it is not in the parent environment)
    for (name, value) in env_pairs {
        cmd.env(name, value);
    }
    let err = cmd.exec();
    // exec() only returns on failure
    Err(format!("sandbox-exec: {program}: {err}"))
}

/// Landlock ABI that can deny TCP bind/connect (Linux 6.7).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const LANDLOCK_NET_ABI: u32 = 4;

/// What `restrict_self()` left of a requested network denial.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
enum NetworkOutcome {
    /// The kernel enforces the denial.
    Enforced,
    /// The kernel predates network restrictions (ABI < 4): the child
    /// keeps network access. Logged, never pretended away.
    Downgraded,
    /// Nothing was enforced at all, or a domain-scoped policy cannot be
    /// honored: the command refuses to run.
    Refused(&'static str),
}

/// Decide from the enforcement status what a requested network denial is
/// worth. Pure: the table is the contract for every kernel ABI.
/// `port_scoped` marks a domain-restricted policy, whose proxy is only
/// a filter while raw TCP is confined to the proxy port.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn network_outcome(
    deny_net: bool,
    port_scoped: bool,
    effective_abi: u32,
    ruleset_enforced: bool,
) -> NetworkOutcome {
    if !ruleset_enforced {
        return NetworkOutcome::Refused(
            "sandbox: landlock enforced nothing on this host (ruleset not applied) — \
             refusing to run unsandboxed",
        );
    }
    if !deny_net || effective_abi >= LANDLOCK_NET_ABI {
        return NetworkOutcome::Enforced;
    }
    if port_scoped {
        NetworkOutcome::Refused(
            "sandbox: this kernel's landlock (ABI < 4) cannot restrict network, so raw \
             sockets would bypass the [sandbox] domain proxy and reach host loopback — \
             refusing (fail closed); install bubblewrap, or drop the domain lists",
        )
    } else {
        NetworkOutcome::Downgraded
    }
}

/// Landlock policy: read everything beneath `/`; write only beneath the
/// allowlist; network (bind/connect) denied when the kernel ABI ≥ 4 and
/// the policy does not grant it. `net_ports` are CONNECT exceptions for
/// a domain-scoped policy (PERM-03): landlock rules are port-granular,
/// so the loopback proxy's port stays reachable — the proxy itself does
/// the per-domain filtering. On ABI ≥ 6 (Linux 6.12) the sandbox also
/// cannot signal processes outside it nor connect to abstract unix
/// sockets opened outside it. Mirrors what bwrap's `--unshare-all`
/// gives the fs tier.
///
/// The status `restrict_self()` reports is the authority, not the
/// request: a ruleset that enforced nothing refuses to run, and a
/// network denial the kernel cannot deliver (ABI < 4) is either logged
/// as a downgrade (plain fs policy) or refused (domain-scoped policy —
/// see [`network_outcome`]). Never silently pretended.
#[cfg(target_os = "linux")]
fn apply_landlock(
    writable: &[std::path::PathBuf],
    allow_net: bool,
    net_ports: &[u16],
) -> Result<(), String> {
    use landlock::{
        ABI, Access, AccessFs, AccessNet, Compatible, LandlockStatus, NetPort, Ruleset,
        RulesetAttr, RulesetCreatedAttr, RulesetStatus, Scope, path_beneath_rules,
    };

    // newest ABI the crate knows: IoctlDev (V5) and later rights get
    // denied by default too; BestEffort at restrict_self degrades
    // gracefully on older kernels (they simply don't have the rights)
    let abi = ABI::V9;
    let ruleset = Ruleset::default()
        .handle_access(AccessFs::from_all(abi))
        .map_err(|e| format!("sandbox: ruleset: {e}"))?
        // scopes: no signaling outside the sandbox, no abstract unix
        // sockets opened outside it (ABI ≥ 6; BestEffort drops both on
        // older kernels). Deliberately requested before the compat level
        // is pinned so unsupported scopes are dropped, not fatal.
        .scope(Scope::from_all(abi))
        .map_err(|e| format!("sandbox: ruleset (scopes): {e}"))?;
    // handled-but-ungranted network access = denied on ABI ≥ 4;
    // BestEffort makes these no-ops where the kernel lacks it. An
    // expansion grant skips the handling entirely: unhandled = allowed.
    let ruleset = if allow_net {
        ruleset
    } else {
        ruleset
            .handle_access(AccessNet::BindTcp)
            .map_err(|e| format!("sandbox: ruleset (net bind): {e}"))?
            .handle_access(AccessNet::ConnectTcp)
            .map_err(|e| format!("sandbox: ruleset (net connect): {e}"))?
    };
    let created = ruleset
        .create()
        .map_err(|e| format!("sandbox: ruleset create: {e}"))?
        .add_rules(path_beneath_rules(["/"], AccessFs::from_read(abi)))
        .map_err(|e| format!("sandbox: read rules: {e}"))?
        .add_rules(path_beneath_rules(writable.iter(), AccessFs::from_all(abi)))
        .map_err(|e| format!("sandbox: write rules: {e}"))?;
    // the proxy-port exceptions ride the created ruleset: ConnectTcp on
    // exactly those ports, everything else handled-and-ungranted stays
    // denied (refused below on kernels without net support)
    let mut created = created;
    for port in net_ports {
        created = created
            .add_rule(NetPort::new(*port, AccessNet::ConnectTcp))
            .map_err(|e| format!("sandbox: net port {port}: {e}"))?;
    }
    let status = created
        .set_compatibility(landlock::CompatLevel::BestEffort)
        .restrict_self()
        .map_err(|e| format!("sandbox: landlock enforce: {e}"))?;
    let effective_abi = match status.landlock {
        LandlockStatus::Available { effective_abi, .. } => effective_abi as u32,
        LandlockStatus::NotEnabled | LandlockStatus::NotImplemented => {
            return Err(
                "sandbox: kernel landlock not enabled on this host — refusing to run unsandboxed"
                    .to_string(),
            );
        }
    };
    match network_outcome(
        !allow_net,
        !net_ports.is_empty(),
        effective_abi,
        status.ruleset != RulesetStatus::NotEnforced,
    ) {
        NetworkOutcome::Enforced => Ok(()),
        NetworkOutcome::Downgraded => {
            // the honest log line: the model and the user see it in the
            // tool output instead of a silently false "no network"
            eprintln!(
                "ka sandbox: warning: this kernel's landlock (ABI {effective_abi}) cannot \
                 restrict network — the sandboxed command keeps network access; install \
                 bubblewrap for a network-denying backend"
            );
            Ok(())
        }
        NetworkOutcome::Refused(reason) => Err(reason.to_string()),
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn trampoline_arg_matches_wrap_command() {
        // wrap_command's argv[1] and the subcommand name must stay in
        // lockstep — a drift breaks every landlock host silently. Only
        // checkable where landlock is the enforcement backend.
        if crate::detect_tool() != Some(crate::Tool::Landlock) {
            return;
        }
        let p = crate::Policy::fs(vec!["/tmp".into()]);
        let argv = crate::wrap_command(&p, "true", std::path::Path::new("/tmp")).expect("wrap ok");
        assert_eq!(argv[1], TRAMPOLINE_ARG, "{argv:?}");
    }

    #[test]
    fn exec_trampoline_refuses_bad_policy_and_empty_argv() {
        let err = exec_trampoline("not json", &["true".to_string()]).unwrap_err();
        assert!(err.contains("sandbox policy"), "{err}");
        let policy = serde_json::json!({"writable": [], "net": false, "env": []}).to_string();
        let err = exec_trampoline(&policy, &[]).unwrap_err();
        assert!(err.contains("no command"), "{err}");
    }

    #[test]
    fn trampoline_refuses_writable_broad_root() {
        // a writable entry that IS a broad root must fail closed before
        // any ruleset is built — this errors before landlock is touched
        let policy = serde_json::json!({"writable": ["/"], "net": false, "env": []}).to_string();
        let err = exec_trampoline(&policy, &["true".to_string()]).unwrap_err();
        assert!(err.contains("refusing"), "{err}");
    }

    /// The status table is the contract for every kernel: nothing
    /// enforced is always a refusal, a network denial the kernel cannot
    /// deliver is logged (plain policy) or refused (domain-scoped), and
    /// a kernel with network support enforces what was asked.
    #[test]
    fn network_outcome_table() {
        use NetworkOutcome::{Downgraded, Enforced, Refused};
        // a ruleset that enforced nothing refuses, whatever else is true
        for (deny, scoped, abi) in [(true, false, 4), (false, false, 9), (true, true, 9)] {
            assert!(
                matches!(network_outcome(deny, scoped, abi, false), Refused(_)),
                "nothing enforced must refuse: deny={deny} scoped={scoped} abi={abi}"
            );
        }
        // network granted: nothing to downgrade
        assert_eq!(network_outcome(false, false, 1, true), Enforced);
        assert_eq!(network_outcome(false, true, 9, true), Enforced);
        // denial requested on a capable kernel (ABI ≥ 4)
        assert_eq!(network_outcome(true, false, 4, true), Enforced);
        assert_eq!(network_outcome(true, true, 6, true), Enforced);
        // ABI < 4: a plain fs policy is downgraded with a log line, a
        // domain-scoped policy (raw TCP must stay on the proxy port)
        // refuses — the proxy alone is not a filter against raw sockets
        assert_eq!(network_outcome(true, false, 1, true), Downgraded);
        assert_eq!(network_outcome(true, false, 3, true), Downgraded);
        for abi in 0..4 {
            let Refused(reason) = network_outcome(true, true, abi, true) else {
                panic!("domain-scoped policy on ABI {abi} must refuse");
            };
            assert!(
                reason.contains("domain proxy") && reason.contains("fail closed"),
                "{reason}"
            );
        }
    }
}

/// The sandbox-internal proxy bridge against a real host proxy.
#[cfg(all(test, unix))]
mod bridge_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::proxy::{DomainFilter, NetProxy};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    fn filter(allow: &[&str], deny: &[&str]) -> DomainFilter {
        let allow: Vec<String> = allow.iter().map(|s| (*s).to_string()).collect();
        let deny: Vec<String> = deny.iter().map(|s| (*s).to_string()).collect();
        DomainFilter::new(&allow, &deny)
    }

    /// A loopback origin answering every `GET` with `200` + `bridge-ok`.
    fn fixture() -> u16 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            while let Ok((mut stream, _)) = listener.accept() {
                std::thread::spawn(move || {
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut byte) {
                            Ok(0) | Err(_) => return,
                            Ok(_) => head.push(byte[0]),
                        }
                    }
                    if !head.starts_with(b"GET ") {
                        let _ = stream
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                        return;
                    }
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\nbridge-ok",
                    );
                });
            }
        });
        port
    }

    /// One request through a bridge listener; the full response text.
    fn roundtrip(addr: std::net::SocketAddr, request: &str) -> String {
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(request.as_bytes()).unwrap();
        let mut buf = Vec::new();
        let _ = client.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[test]
    fn bridge_relays_namespace_connections_to_the_host_proxy() {
        let port = fixture();
        let mut proxy = NetProxy::spawn(filter(&["127.0.0.1"], &["denied.example"])).unwrap();
        let sock = proxy.bridge_socket().unwrap();
        let bridge = BridgeListener::bind(sock.to_str().unwrap()).unwrap();
        assert!(
            bridge.url().starts_with("http://127.0.0.1:"),
            "{}",
            bridge.url()
        );
        // the namespace-local port is not the host proxy's
        assert_ne!(bridge.addr.port(), proxy.addr().port());
        // an allowlisted origin is reachable through bridge + host proxy
        let resp = roundtrip(
            bridge.addr,
            &format!("CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\nHost: f\r\n\r\n"),
        );
        assert!(
            resp.contains("200 Connection Established") && resp.contains("bridge-ok"),
            "{resp}"
        );
        // the host filter answers through the bridge: denied host
        let resp = roundtrip(bridge.addr, "CONNECT denied.example:443 HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403") && !resp.contains("200"), "{resp}");
        // …and the anti-rebinding guard
        let resp = roundtrip(bridge.addr, "CONNECT localhost:80 HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403"), "{resp}");
        // half-close: a client that finishes writing still reads the reply
        let mut client = TcpStream::connect(bridge.addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client
            .write_all(
                format!(
                    "CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\nHost: f\r\n\r\n"
                )
                .as_bytes(),
            )
            .unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        let mut resp = Vec::new();
        let _ = client.read_to_end(&mut resp);
        let resp = String::from_utf8_lossy(&resp).into_owned();
        assert!(resp.contains("bridge-ok"), "half-close relayed: {resp}");
    }

    #[test]
    fn run_proxy_bridge_points_children_at_the_namespace_listener() {
        let mut proxy = NetProxy::spawn(filter(&["127.0.0.1"], &[])).unwrap();
        let sock = proxy.bridge_socket().unwrap();
        let dir = std::env::temp_dir().join(format!("ka-sbx-bridge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("env");
        let script = format!(
            "printf '%s\\n' \"$HTTP_PROXY\" \"$https_proxy\" \"$ALL_PROXY\" \"$NO_PROXY\" > {}",
            out.display()
        );
        let argv = ["sh".to_string(), "-c".to_string(), script];
        assert_eq!(run_proxy_bridge(sock.to_str().unwrap(), &argv).unwrap(), 0);
        let lines: Vec<String> = std::fs::read_to_string(&out)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(lines.len(), 4, "{lines:?}");
        for url in &lines[..3] {
            assert!(
                url.starts_with("http://127.0.0.1:"),
                "proxy variables point at the bridge: {lines:?}"
            );
        }
        assert_eq!(lines[0], lines[2], "every case and ALL_PROXY agree");
        // the child's proxy port is the bridge's own, never the host's
        let port: u16 = lines[0].rsplit(':').next().unwrap().parse().unwrap();
        assert_ne!(port, proxy.addr().port());
        // NO_PROXY is the host's decision and rides through untouched
        assert_eq!(lines[3], std::env::var("NO_PROXY").unwrap_or_default());
        // the child's exit code is the bridge's
        let argv = ["sh".to_string(), "-c".to_string(), "exit 7".into()];
        assert_eq!(run_proxy_bridge(sock.to_str().unwrap(), &argv).unwrap(), 7);
        // a signal death reports the shell's 128+signal
        let argv = [
            "sh".to_string(),
            "-c".to_string(),
            "kill -TERM $$".to_string(),
        ];
        assert_eq!(
            run_proxy_bridge(sock.to_str().unwrap(), &argv).unwrap(),
            128 + 15
        );
        // no command is a refusal, not a relaying no-op
        assert!(run_proxy_bridge(sock.to_str().unwrap(), &[]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
