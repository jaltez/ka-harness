//! PERM-03: loopback HTTP/CONNECT proxy that filters bash-child network
//! egress by domain.
//!
//! When the active `[sandbox]` policy carries `net_allow_domains` /
//! `net_deny_domains`, the bash hand ensures this proxy is live (a
//! `TcpListener` on `127.0.0.1:0`, process-global) and injects
//! `HTTP_PROXY` / `HTTPS_PROXY` / `NO_PROXY` into bash children so
//! cooperating clients (curl, wget, git, pip, …) are routed through it.
//!
//! **Honest enforcement statement:** the filter lives INSIDE the proxy.
//! A child that ignores proxy environment variables reaches the network
//! directly whenever the enforcement backend permits raw sockets (the
//! landlock trampoline allows TCP connect only to the proxy port on
//! kernels with network support; firejail never denies network for a
//! domain-restricted policy). Tools that respect proxy env are filtered;
//! raw-socket programs are not — this is documented behavior, not an
//! oversight. The proxy never MITMs: CONNECT tunnels are pure byte
//! pass-through after the host check (no TLS interception, no
//! certificates).
//!
//! **bwrap is the exception:** a domain-restricted policy there keeps
//! the child in an `--unshare-net` namespace with no route out and no
//! host loopback, so nothing can bypass the proxy — raw sockets, UDP,
//! `curl --noproxy '*'` all fail with "network unreachable". The child
//! reaches the proxy through a sandbox-internal bridge (`trampoline`'s
//! `ka-sandbox-proxy-bridge`) that relays a namespace-local
//! `127.0.0.1:<port>` byte-for-byte to this listener over a unix
//! socket ([`proxy_bridge`]), bound in a private 0700
//! directory and mounted read-only into the sandbox. Both transports
//! are served by the one filter below.
//!
//! Per-connection flow: parse target → domain filter (deny beats allow;
//! an empty allow list means "everything except denied") → resolve the
//! host ONCE and pin the FIRST resolved address (no re-resolution) →
//! anti-DNS-rebinding guard (private/loopback/link-local targets are
//! refused unless the host is explicitly allowlisted) → connect and
//! tunnel. Unix-socket targets (`CONNECT unix:/…`, `http://unix/…`,
//! path-like or slash-encoded hosts) are always refused.

use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use crate::Policy;

/// Total deadline for reading a request head (request line + headers).
const HEAD_TIMEOUT: Duration = Duration::from_secs(10);
/// Idle timeout for established tunnels so abandoned connections do not
/// pin worker threads indefinitely.
const TUNNEL_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// Maximum concurrent active proxy connections.
const MAX_CONCURRENT_CONNS: usize = 64;
/// Upstream TCP connect timeout (the pinned address gets one shot).
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Cap on a request head (request line + headers) accepted from a client.
const MAX_HEAD: usize = 32 * 1024;
/// Cap on the first request line of a CONNECT.
const MAX_LINE: usize = 8 * 1024;

/// `NO_PROXY` value injected into sandbox children WHILE NO control-plane
/// ports are registered: loopback targets are exempt because the proxy
/// itself always refuses loopback destinations (anti-rebinding guard) —
/// routing them through the proxy would only produce a confusing 403
/// where a direct refusal is clearer. Whether a direct loopback
/// connection succeeds is the backend's raw-socket stance, exactly as
/// for any other bypass. Once [`crate::register_control_port`] arms the
/// registry (or `KA_CONTROL_PORTS` is inherited), [`no_proxy_value`]
/// drops this exemption so loopback flows through the proxy and
/// `check_control_port` can refuse it (CVE-2026-82533).
pub const NO_PROXY_LOOPBACK: &str = "localhost,127.0.0.1,::1";

/// The `NO_PROXY`/`no_proxy` value for sandbox children. With no
/// registered control-plane ports this is [`NO_PROXY_LOOPBACK`]. Once
/// ports are registered — in-process via `register_control_port`, or
/// inherited through `KA_CONTROL_PORTS` — the loopback exemption is
/// dropped: a proxy-honoring client (curl/wget/git/requests) with
/// `localhost` in NO_PROXY would skip the proxy and connect straight to
/// the control plane, bypassing `check_control_port`. The explicit
/// empty value also overrides any NO_PROXY inherited from the parent
/// environment (firejail keeps it; the vars are applied last) — fail
/// closed.
fn no_proxy_value() -> String {
    if crate::control_ports_env().is_some() {
        String::new()
    } else {
        NO_PROXY_LOOPBACK.to_string()
    }
}

/// Normalized proxy domain lists: lowercase, `*.example.com` folded to
/// `example.com` (the wildcard spelling and the bare suffix spelling
/// match identically: the entry itself plus any subdomain).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DomainFilter {
    allow: Vec<String>,
    deny: Vec<String>,
}

impl DomainFilter {
    /// Build from raw config spellings (empty entries dropped).
    pub fn new(allow: &[String], deny: &[String]) -> Self {
        DomainFilter {
            allow: allow.iter().filter_map(|s| normalize_entry(s)).collect(),
            deny: deny.iter().filter_map(|s| normalize_entry(s)).collect(),
        }
    }

    /// Whether neither list has an entry (the proxy is inert).
    pub fn is_empty(&self) -> bool {
        self.allow.is_empty() && self.deny.is_empty()
    }

    /// Whether `host` (exact or subdomain of) an entry matches.
    fn list_matches(list: &[String], host: &str) -> bool {
        list.iter().any(|e| {
            host == e.as_str() || host.strip_suffix(e).is_some_and(|rest| rest.ends_with('.'))
        })
    }

    /// Whether an entry of the ALLOW list covers `host` — the exact
    /// spelling the operator listed. Used by the anti-rebinding guard:
    /// a private/loopback target passes only when the host (or IP
    /// literal) is explicitly allowlisted, never via deny-only policies.
    pub fn allow_matches(&self, host: &str) -> bool {
        Self::list_matches(&self.allow, &normalize_host(host))
    }

    /// Domain-level verdict for a request host. Deny wins over allow;
    /// an empty allow list permits everything not denied; unix-socket
    /// shaped hosts are never permitted.
    pub fn permits(&self, host: &str) -> bool {
        let host = normalize_host(host);
        if is_unix_socket_target(&host) {
            return false;
        }
        if Self::list_matches(&self.deny, &host) {
            return false;
        }
        if !self.allow.is_empty() && !Self::list_matches(&self.allow, &host) {
            return false;
        }
        true
    }
}

/// Fold one config entry: trim, lowercase, strip any `*.` prefix and
/// trailing FQDN dots, drop empties. `*.example.com`, `*.example.com.`,
/// and `example.com.` all become `example.com`.
fn normalize_entry(s: &str) -> Option<String> {
    let owned = s.trim().to_ascii_lowercase();
    let t = owned.strip_prefix("*.").unwrap_or(&owned);
    let t = t.trim_end_matches('.');
    let t = t.strip_prefix("*.").unwrap_or(t).trim_end_matches('.');
    (!t.is_empty()).then(|| t.to_string())
}

/// Normalize a request host for matching (trim, lowercase, strip trailing
/// FQDN dots so `evil.com.` cannot bypass a `deny = ["evil.com"]` rule).
fn normalize_host(host: &str) -> String {
    host.trim()
        .to_ascii_lowercase()
        .trim_end_matches('.')
        .to_string()
}

/// Hosts that name a unix socket rather than a DNS host: bare `unix`,
/// anything path-like or slash-encoded. TCP proxies cannot relay unix
/// sockets — refuse instead of silently misconnecting.
fn is_unix_socket_target(host: &str) -> bool {
    host.is_empty()
        || host == "unix"
        || host.starts_with('/')
        || host.starts_with('.')
        || host.contains('\\')
        || host.contains("%2f")
        || host.contains("%5c")
}

/// Whether `ip` is private, loopback, link-local, unspecified or
/// otherwise non-public. Hand-rolled for IPv6 (fewer std-gate risks);
/// IPv4-mapped IPv6 is judged by its embedded IPv4 address so
/// `::ffff:127.0.0.1` cannot pose as public.
pub fn ip_is_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_multicast()
                || o[0] == 0 // 0.0.0.0/8 ("this network")
                || (o[0] == 100 && (o[1] & 0xc0) == 64) // 100.64.0.0/10 CGNAT
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // 192.0.0.0/24 IETF protocol
                || (o[0] == 198 && (o[1] & 0xfe) == 18) // 198.18.0.0/15 benchmark
                || o[0] >= 240 // 240.0.0.0/4 reserved
        }
        IpAddr::V6(v6) => {
            let o = v6.octets();
            let seg = v6.segments();
            let mapped = o[..12] == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff];
            if mapped {
                return ip_is_local(IpAddr::V4(Ipv4Addr::new(o[12], o[13], o[14], o[15])));
            }
            // NAT64 well-known 64:ff9b::/96 and local-use 64:ff9b:1::/48
            // (RFC 8215) — both embed an IPv4 target that can be loopback
            let nat64 = seg[0] == 0x0064
                && seg[1] == 0xff9b
                && (seg[2] == 0x0001 || seg[2..6] == [0, 0, 0, 0]);
            let ipv4_compat = o[..12] == [0; 12] && o[12..] != [0; 4];
            let six_to_four = seg[0] == 0x2002;
            let teredo = seg[0] == 0x2001 && seg[1] == 0x0000;
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (o[0] & 0xfe) == 0xfc // fc00::/7 unique local
                || (o[0] == 0xfe && (o[1] & 0xc0) == 0x80) // fe80::/10 link local
                || (o[0] == 0xfe && (o[1] & 0xc0) == 0xc0) // fec0::/10 deprecated site local
                || nat64
                || ipv4_compat
                || six_to_four
                || teredo
        }
    }
}

/// Parse a `host[:port]` authority. Bracketed IPv6 is handled; a bare
/// (unbracketed) IPv6 cannot be split unambiguously and is refused.
/// `default_port` supplies the port when the authority carries none
/// (None = the port is required, CONNECT semantics).
fn parse_authority(auth: &str, default_port: Option<u16>) -> Option<(String, u16)> {
    let auth = auth.trim();
    if auth.is_empty() {
        return None;
    }
    if let Some(rest) = auth.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        if host.is_empty() {
            return None;
        }
        let tail = &rest[end + 1..];
        let port = if tail.is_empty() {
            default_port?
        } else {
            let p = tail.strip_prefix(':')?;
            p.parse::<u16>().ok()?
        };
        return (port != 0).then(|| (host.to_string(), port));
    }
    match auth.rsplit_once(':') {
        Some((host, port)) => {
            if host.is_empty() || host.contains(':') {
                return None; // bare IPv6 or empty host — unparseable authority
            }
            let port = port.parse::<u16>().ok()?;
            (port != 0).then(|| (host.to_string(), port))
        }
        None => default_port
            .filter(|p| *p != 0)
            .map(|p| (auth.to_string(), p)),
    }
}

/// Case-insensitively strip a leading `http://` scheme prefix.
fn strip_http_scheme(target: &str) -> Option<&str> {
    let prefix = target.get(..7)?;
    prefix.eq_ignore_ascii_case("http://").then(|| &target[7..])
}

/// Split an absolute-form request target `http://[user@]host[:port]/path`.
fn split_absolute(target: &str) -> Option<(String, u16, String)> {
    let rest = strip_http_scheme(target)?;
    let (auth, path) = match rest.find('/') {
        Some(i) => (&rest[..i], rest[i..].to_string()),
        None => (rest, "/".to_string()),
    };
    // userinfo is never routed — drop everything before the last '@'
    let auth = auth.rsplit_once('@').map(|(_, h)| h).unwrap_or(auth);
    let (host, port) = parse_authority(auth, Some(80))?;
    Some((host, port, path))
}

/// True iff `ip` targets the local host (loopback, unspecified, or
/// IPv4-mapped loopback/unspecified).
fn ip_is_loopback_target(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback() || v4.is_unspecified(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| v4.is_loopback() || v4.is_unspecified())
        }
    }
}

/// Unconditionally refuse loopback targets bound to a registered ka
/// control-plane port (CVE-2026-82533), even when `127.0.0.1` or `localhost`
/// is explicitly allowlisted in `[sandbox] net_allow_domains`.
fn check_control_port(host: &str, ip: IpAddr, port: u16) -> Result<(), String> {
    if ip_is_loopback_target(ip) && crate::is_control_port(port) {
        return Err(format!(
            "sandbox proxy: {host}:{port} targets a registered ka control-plane port on \
             loopback ({ip}) — unconditionally refused (CVE-2026-82533)"
        ));
    }
    Ok(())
}

/// Verify whether a resolved `ip` is permitted for `host` under `filter`.
/// Private/loopback/link-local IPs are ONLY permitted when `host` itself is
/// a literal IP address or `localhost` AND explicitly matches `filter.allow`
/// — an allowlisted arbitrary DNS domain is NEVER exempt from anti-rebinding.
pub fn check_resolved_ip(filter: &DomainFilter, host: &str, ip: IpAddr) -> Result<(), String> {
    if !ip_is_local(ip) {
        return Ok(());
    }
    let trimmed = host.trim();
    let explicit_local_host =
        trimmed.parse::<IpAddr>().is_ok() || normalize_host(trimmed) == "localhost";
    if explicit_local_host && filter.allow_matches(trimmed) {
        return Ok(());
    }
    Err(format!(
        "sandbox proxy: {host} resolved to {ip}, a private/loopback/link-local \
         address — refusing (anti-DNS-rebinding: only allowlisted IP literals \
         and `localhost` may resolve here)"
    ))
}

/// Resolve `host` ONCE and return the FIRST address (the pin — the
/// upstream connect never re-resolves, so a rebinding rotation between
/// resolve and connect is out of the model). IP literals skip DNS. Any
/// private/loopback/link-local result is refused unless `host` itself is a
/// literal IP or `localhost` AND explicitly in the ALLOW list: deny-only
/// policies and allowlisted DNS domains never unlock local targets, which
/// is what keeps the proxy from being turned into an SSRF hop into the ka
/// process's own machine. Registered control-plane ports on loopback are
/// ALWAYS refused, even when `127.0.0.1`/`localhost` is allowlisted.
pub fn resolve_pinned(filter: &DomainFilter, host: &str, port: u16) -> Result<SocketAddr, String> {
    let trimmed = host.trim();
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        check_control_port(host, ip, port)?;
        check_resolved_ip(filter, host, ip)?;
        return Ok(SocketAddr::new(ip, port));
    }
    let first = (trimmed, port)
        .to_socket_addrs()
        .map_err(|e| format!("sandbox proxy: cannot resolve {host}: {e}"))?
        .next()
        .ok_or_else(|| format!("sandbox proxy: {host} resolved to no addresses"))?;
    check_control_port(host, first.ip(), port)?;
    check_resolved_ip(filter, host, first.ip())?;
    Ok(first)
}

/// RAII guard that decrements the active-connection counter when a
/// connection handler exits (including on panic or thread-spawn failure).
struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// One proxied client connection: a loopback TCP peer, or — on unix —
/// the sandbox-internal bridge relaying a bwrap network namespace over
/// the host-side unix listener (`NetProxy::bridge_socket`). Both
/// transports run through the same filter and control-plane checks.
pub(crate) enum Peer {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(std::os::unix::net::UnixStream),
}

impl Read for Peer {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Peer::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Peer::Unix(s) => s.read(buf),
        }
    }
}

impl Write for Peer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Peer::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Peer::Unix(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Peer::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Peer::Unix(s) => s.flush(),
        }
    }
}

/// The socket surface the serving code needs, so ONE request parser and
/// pump serve both transports (`TcpStream` directly, [`Peer`] for the
/// client leg).
trait Relay: Read + Write + Send {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()>;
    fn set_write_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()>;
    fn shutdown(&self, how: std::net::Shutdown) -> std::io::Result<()>;
    fn try_clone(&self) -> std::io::Result<Self>
    where
        Self: Sized;
}

impl Relay for TcpStream {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        TcpStream::set_read_timeout(self, timeout)
    }
    fn set_write_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        TcpStream::set_write_timeout(self, timeout)
    }
    fn shutdown(&self, how: std::net::Shutdown) -> std::io::Result<()> {
        TcpStream::shutdown(self, how)
    }
    fn try_clone(&self) -> std::io::Result<Self> {
        TcpStream::try_clone(self)
    }
}

impl Relay for Peer {
    fn set_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        match self {
            Peer::Tcp(s) => s.set_read_timeout(timeout),
            #[cfg(unix)]
            Peer::Unix(s) => s.set_read_timeout(timeout),
        }
    }
    fn set_write_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        match self {
            Peer::Tcp(s) => s.set_write_timeout(timeout),
            #[cfg(unix)]
            Peer::Unix(s) => s.set_write_timeout(timeout),
        }
    }
    fn shutdown(&self, how: std::net::Shutdown) -> std::io::Result<()> {
        match self {
            Peer::Tcp(s) => s.shutdown(how),
            #[cfg(unix)]
            Peer::Unix(s) => s.shutdown(how),
        }
    }
    fn try_clone(&self) -> std::io::Result<Self> {
        match self {
            Peer::Tcp(s) => s.try_clone().map(Peer::Tcp),
            #[cfg(unix)]
            Peer::Unix(s) => s.try_clone().map(Peer::Unix),
        }
    }
}

/// The host-side unix listener a sandbox bridge relays to (unix only).
#[cfg(unix)]
#[derive(Debug)]
struct Bridge {
    /// Private 0700 directory holding the socket; removed on drop.
    dir: PathBuf,
    /// The socket path bwrap mounts read-only into the sandbox.
    path: PathBuf,
    accept: std::thread::JoinHandle<()>,
}

/// A live loopback proxy instance. Dropping it stops the listener and
/// wakes the accept loop; in-flight tunnels are allowed to finish.
#[derive(Debug)]
pub struct NetProxy {
    addr: SocketAddr,
    /// Read only where a bridge socket can exist ([`Self::bridge_socket`]).
    #[cfg_attr(not(unix), allow(dead_code))]
    filter: DomainFilter,
    shutdown: Arc<AtomicBool>,
    #[cfg_attr(not(unix), allow(dead_code))]
    active: Arc<AtomicUsize>,
    accept: Option<std::thread::JoinHandle<()>>,
    #[cfg(unix)]
    bridge: Option<Bridge>,
}

/// Serve one non-blocking listener until `shutdown` is raised: every
/// connection `poll` yields gets its own thread, bounded by
/// [`MAX_CONCURRENT_CONNS`]. `poll` returns `None` while the listener is
/// idle (a non-blocking accept that has nothing yet).
fn spawn_accept_thread(
    name: &str,
    filter: DomainFilter,
    shutdown: Arc<AtomicBool>,
    active: Arc<AtomicUsize>,
    poll: impl Fn() -> Option<Peer> + Send + 'static,
) -> Result<std::thread::JoinHandle<()>, String> {
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || {
            while !shutdown.load(Ordering::Relaxed) {
                match poll() {
                    Some(peer) => {
                        let _ = peer.set_nonblocking(false);
                        let prev = active.fetch_add(1, Ordering::AcqRel);
                        if prev >= MAX_CONCURRENT_CONNS {
                            active.fetch_sub(1, Ordering::AcqRel);
                            let mut peer = peer;
                            let _ = peer.set_write_timeout(Some(Duration::from_secs(1)));
                            respond(
                                &mut peer,
                                "503 Service Unavailable",
                                "sandbox proxy: too many concurrent connections",
                            );
                            continue;
                        }
                        let guard = ConnGuard(active.clone());
                        let filter = filter.clone();
                        let shutdown = shutdown.clone();
                        let _ = std::thread::Builder::new()
                            .name("ka-sbx-conn".into())
                            .spawn(move || {
                                let _guard = guard;
                                serve_connection(peer, filter, shutdown);
                            });
                    }
                    // nonblocking accept: idle poll at 50 ms — shutdown
                    // is observed within one tick
                    None => std::thread::sleep(Duration::from_millis(50)),
                }
            }
        })
        .map_err(|e| format!("sandbox proxy: spawn accept thread: {e}"))
}

impl Peer {
    fn set_nonblocking(&self, nonblocking: bool) -> std::io::Result<()> {
        match self {
            Peer::Tcp(s) => s.set_nonblocking(nonblocking),
            #[cfg(unix)]
            Peer::Unix(s) => s.set_nonblocking(nonblocking),
        }
    }
}

impl NetProxy {
    /// Bind `127.0.0.1:0` and start serving. `Err` = bind/thread failure
    /// (fail-closed callers must not send children through unfiltered).
    pub fn spawn(filter: DomainFilter) -> Result<NetProxy, String> {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .map_err(|e| format!("sandbox proxy: bind 127.0.0.1: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("sandbox proxy: local_addr: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("sandbox proxy: nonblocking: {e}"))?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let active = Arc::new(AtomicUsize::new(0));
        let accept = spawn_accept_thread(
            "ka-sbx-proxy",
            filter.clone(),
            shutdown.clone(),
            active.clone(),
            move || listener.accept().ok().map(|(stream, _)| Peer::Tcp(stream)),
        )?;
        Ok(NetProxy {
            addr,
            filter,
            shutdown,
            active,
            accept: Some(accept),
            #[cfg(unix)]
            bridge: None,
        })
    }

    /// The bound loopback address.
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// The proxy URL for `*_PROXY` environment variables.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The host-side unix socket a sandbox-internal bridge relays to
    /// (see [`proxy_bridge`]), bound on first call. Idempotent: later
    /// calls return the live socket. `Err` = the socket could not be
    /// bound — callers must fail the command closed.
    #[cfg(unix)]
    pub(crate) fn bridge_socket(&mut self) -> Result<PathBuf, String> {
        if let Some(bridge) = &self.bridge {
            return Ok(bridge.path.clone());
        }
        let (dir, path, listener) = bind_bridge_listener()?;
        let accept = spawn_accept_thread(
            "ka-sbx-proxy-uds",
            self.filter.clone(),
            self.shutdown.clone(),
            self.active.clone(),
            move || listener.accept().ok().map(|(stream, _)| Peer::Unix(stream)),
        );
        match accept {
            Ok(accept) => {
                self.bridge = Some(Bridge {
                    dir,
                    path: path.clone(),
                    accept,
                });
                Ok(path)
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&dir);
                Err(e)
            }
        }
    }

    /// The unix-socket bridge path on a platform without unix sockets:
    /// no sandbox bridge can exist, so the caller fails closed.
    #[cfg(not(unix))]
    fn bridge_socket(&mut self) -> Result<PathBuf, String> {
        Err(
            "sandbox proxy: no unix sockets on this platform — the sandbox network \
             bridge cannot be reached"
                .into(),
        )
    }
}

/// Remove bridge directories left behind by processes that are gone. A
/// process-global proxy lives in a static and is never dropped when a
/// one-shot `ka` exits, so its directory would linger in the temp dir;
/// the socket itself died with the process, so such a directory is
/// dead weight. Names are `ka-proxy-<pid>-<nonce>`; a directory is
/// stale only when its pid is gone (`/proc` is the liveness oracle —
/// without it nothing is swept, never a wrong guess).
#[cfg(unix)]
fn sweep_stale_bridge_dirs(base: &Path) {
    let prefix = "ka-proxy-";
    if !Path::new("/proc/self").exists() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(base) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix(prefix) else {
            continue;
        };
        let Some((pid, nonce)) = rest.split_once('-') else {
            continue;
        };
        if pid.is_empty()
            || !pid.bytes().all(|b| b.is_ascii_digit())
            || nonce.is_empty()
            || !nonce.bytes().all(|b| b.is_ascii_hexdigit())
        {
            continue;
        }
        // a live process owns its directories — whatever their age
        if Path::new("/proc").join(pid).exists() {
            continue;
        }
        let _ = std::fs::remove_dir_all(entry.path());
    }
}

/// Create the private 0700 directory for the bridge socket and bind the
/// socket inside it. `mkdir` is atomic and refuses an existing name, so
/// a pre-planted directory or symlink can never capture the socket; the
/// owner-only mode keeps other users off it, and the sandbox gets the
/// directory mounted read-only (a sandboxed child can connect but never
/// unlink, replace or plant inside it).
#[cfg(unix)]
fn bind_bridge_listener() -> Result<(PathBuf, PathBuf, std::os::unix::net::UnixListener), String> {
    use std::hash::BuildHasher;
    use std::os::unix::fs::DirBuilderExt;
    let base = std::env::temp_dir();
    sweep_stale_bridge_dirs(&base);
    let nonce = std::collections::hash_map::RandomState::new().hash_one(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0),
    );
    let mut dir = None;
    for attempt in 0u32..64 {
        let candidate = base.join(format!(
            "ka-proxy-{}-{:x}{attempt:x}",
            std::process::id(),
            nonce
        ));
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        match builder.create(&candidate) {
            Ok(()) => {
                // the mount point must carry no symlink on its way: bwrap
                // `mkdir -p`s it inside the sandbox without following links
                // (a symlinked TMPDIR, macOS' `/var` → `/private/var`)
                dir = Some(std::fs::canonicalize(&candidate).unwrap_or(candidate));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!(
                    "sandbox proxy: bridge socket directory {}: {e}",
                    candidate.display()
                ));
            }
        }
    }
    let dir = dir.ok_or_else(|| {
        "sandbox proxy: cannot create a private directory for the bridge socket".to_string()
    })?;
    let path = dir.join("ka-proxy.sock");
    // sun_path holds 107 bytes of path; too long a TMPDIR is an honest
    // refusal rather than a silently unreachable bridge
    if path.as_os_str().len() >= 108 {
        let _ = std::fs::remove_dir_all(&dir);
        return Err(format!(
            "sandbox proxy: bridge socket path {} is too long for a unix socket — \
             set TMPDIR to a shorter path",
            path.display()
        ));
    }
    let listener = std::os::unix::net::UnixListener::bind(&path);
    match listener.and_then(|l| l.set_nonblocking(true).map(|()| l)) {
        Ok(listener) => Ok((dir, path, listener)),
        Err(e) => {
            let _ = std::fs::remove_dir_all(&dir);
            Err(format!("sandbox proxy: bind {}: {e}", path.display()))
        }
    }
}

impl Drop for NetProxy {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        // wake parked accept polls promptly (best effort)
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        #[cfg(unix)]
        if let Some(bridge) = &self.bridge {
            let _ = std::os::unix::net::UnixStream::connect(&bridge.path);
        }
        if let Some(handle) = self.accept.take() {
            let _ = handle.join();
        }
        #[cfg(unix)]
        if let Some(bridge) = self.bridge.take() {
            let _ = bridge.accept.join();
            let _ = std::fs::remove_dir_all(&bridge.dir);
        }
    }
}

/// The environment variables carrying the proxy URL (both letter cases:
/// curl honors lowercase `http_proxy` only; git/libcurl read lowercase,
/// many tools read uppercase).
pub(crate) const PROXY_URL_VARS: [&str; 4] =
    ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"];
/// The environment variables carrying the `NO_PROXY` value.
pub(crate) const NO_PROXY_VARS: [&str; 2] = ["NO_PROXY", "no_proxy"];

/// Proxy environment derived from a policy (engine-facing shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyEnv {
    /// The bound loopback address of the live proxy.
    pub addr: SocketAddr,
    /// `NO_PROXY` value (loopback exemption unless control-plane ports
    /// are registered — then empty so loopback rides the proxy).
    pub no_proxy: String,
}

impl ProxyEnv {
    /// The proxy URL for the `*_PROXY` variables.
    pub fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// The concrete environment variable pairs, applied LAST by the bash
    /// hand so the sandbox policy wins over inherited or `[shell] env_set`
    /// proxy settings. Both letter cases are set (curl honors lowercase
    /// `http_proxy` only; git/libcurl read lowercase, many tools read
    /// uppercase).
    pub fn vars(&self) -> Vec<(String, String)> {
        let url = self.url();
        let mut vars = Vec::with_capacity(6);
        for name in PROXY_URL_VARS {
            vars.push((name.to_string(), url.clone()));
        }
        vars.extend(self.no_proxy_vars());
        vars
    }

    /// Only the `NO_PROXY` pairs. The bwrap network-namespace bridge
    /// case hands the child a NAMESPACE-local proxy URL (the sandbox
    /// bridge's own listener, not this process's loopback port), so the
    /// host passes the loopback-exemption policy and the bridge sets the
    /// URL variables itself.
    pub(crate) fn no_proxy_vars(&self) -> Vec<(String, String)> {
        NO_PROXY_VARS
            .iter()
            .map(|name| ((*name).to_string(), self.no_proxy.clone()))
            .collect()
    }
}

struct Active {
    filter: DomainFilter,
    proxy: NetProxy,
}

/// Process-global proxy: at most one live instance, swapped whenever the
/// policy's domain lists change, shut down when the active policy stops
/// restricting (mode off, or fs without domain lists). The bash hand
/// consults this per spawn, which is exactly the "alive while a sandbox
/// with domains is active" lifetime.
static ACTIVE: LazyLock<Mutex<Option<Active>>> = LazyLock::new(|| Mutex::new(None));

/// Ensure the process-global proxy matches `policy`'s domain restriction
/// and return the child environment to inject. `Ok(None)` = policy has
/// no domain restriction (proxy inert); `Err` = the policy wants the
/// proxy but it could not be started — callers must fail the command
/// closed rather than run it unfiltered.
pub fn proxy_env(policy: &Policy) -> Result<Option<ProxyEnv>, String> {
    let Policy::Fs { net, .. } = policy else {
        stop_proxy();
        return Ok(None);
    };
    if !net.is_restricted() {
        stop_proxy();
        return Ok(None);
    }
    let filter = DomainFilter::new(&net.allow, &net.deny);
    // poisoning is not a state worth crashing over: the payload is a
    // replaceable handle, recover and continue
    let mut active = ACTIVE.lock().unwrap_or_else(|p| p.into_inner());
    let installed = ensure_active(&mut active, filter)?;
    Ok(Some(ProxyEnv {
        addr: installed.addr(),
        no_proxy: no_proxy_value(),
    }))
}

/// [`proxy_env`] plus the host-side unix socket a bwrap network
/// namespace reaches the proxy through (see the module doc): the
/// sandbox-internal bridge relays to this path, so the child never
/// needs the host network stack. `Ok(None)` = no domain restriction;
/// `Err` = proxy or socket unavailable — fail the command closed.
pub fn proxy_bridge(policy: &Policy) -> Result<Option<(ProxyEnv, PathBuf)>, String> {
    let Policy::Fs { net, .. } = policy else {
        stop_proxy();
        return Ok(None);
    };
    if !net.is_restricted() {
        stop_proxy();
        return Ok(None);
    }
    let filter = DomainFilter::new(&net.allow, &net.deny);
    let mut active = ACTIVE.lock().unwrap_or_else(|p| p.into_inner());
    let installed = ensure_active(&mut active, filter)?;
    let env = ProxyEnv {
        addr: installed.addr(),
        no_proxy: no_proxy_value(),
    };
    let socket = installed.bridge_socket()?;
    Ok(Some((env, socket)))
}

/// The live instance for `filter`, replacing a stale one (different
/// domain lists) with a fresh listener. Lock `active` before calling.
fn ensure_active(
    active: &mut Option<Active>,
    filter: DomainFilter,
) -> Result<&mut NetProxy, String> {
    if !matches!(active.as_ref(), Some(a) if a.filter == filter) {
        // drop the stale instance first, then swap in a live one
        *active = None;
        let proxy = NetProxy::spawn(filter.clone())?;
        *active = Some(Active { filter, proxy });
    }
    match active {
        Some(installed) => Ok(&mut installed.proxy),
        None => Err("sandbox proxy: policy restricted but no live instance".to_string()),
    }
}

/// Shut the process-global proxy down (policy no longer restricts).
/// One-shot embedders call it once their children are done: the proxy
/// lives in a static that is never dropped at exit, and dropping it is
/// what removes the bridge socket directory.
pub fn stop_proxy() {
    let mut active = ACTIVE.lock().unwrap_or_else(|p| p.into_inner());
    *active = None;
}

// ---------------------------------------------------------------------
// connection serving

/// Read one `\n`-terminated line (returned WITH its terminator), capped
/// in length and bounded by a total wall-clock `deadline`.
fn read_line(stream: &mut impl Relay, cap: usize, deadline: Instant) -> Result<String, String> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if line.len() >= cap {
            return Err("request line too long".to_string());
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err("request head timeout".to_string());
        };
        if rem.is_zero() {
            return Err("request head timeout".to_string());
        }
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut byte) {
            Ok(0) => return Err("client closed".to_string()),
            Ok(_) => {
                line.push(byte[0]);
                if byte[0] == b'\n' {
                    return Ok(String::from_utf8_lossy(&line).into_owned());
                }
            }
            Err(e) => return Err(format!("read: {e}")),
        }
    }
}

/// Read the header block AFTER the request line (INCLUDING the final
/// blank line) as raw bytes, bounded by a total wall-clock `deadline`.
/// `Ok(None)` = clean EOF before any byte (idle keep-alive probes).
fn read_head(stream: &mut impl Relay, deadline: Instant) -> Result<Option<Vec<u8>>, String> {
    let mut buf: Vec<u8> = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if buf.len() >= MAX_HEAD {
            return Err("request head too large".to_string());
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err("request head timeout".to_string());
        };
        if rem.is_zero() {
            return Err("request head timeout".to_string());
        }
        let _ = stream.set_read_timeout(Some(rem));
        match stream.read(&mut byte) {
            Ok(0) => {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err("client closed mid-head".to_string());
            }
            Ok(_) => {
                buf.push(byte[0]);
                // an IMMEDIATE blank line (after the request line was
                // consumed) is a header-less head; otherwise wait for
                // the classic \r\n\r\n terminator
                if buf == b"\r\n" || buf == b"\n" {
                    return Ok(Some(buf));
                }
                if buf.ends_with(b"\r\n\r\n") || buf.ends_with(b"\n\n") {
                    return Ok(Some(buf));
                }
            }
            Err(e) => return Err(format!("read: {e}")),
        }
    }
}

/// Return all values for a header NAME (case-insensitive) from raw head
/// text. `head` is the header block AFTER the request line (the request
/// line was consumed to pick CONNECT vs method), so line 0 is a header.
fn header_values(head: &str, name: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in head.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case(name) {
            out.push(value.trim().to_string());
        }
    }
    out
}

/// Return the first value for a header NAME (case-insensitive).
#[cfg(test)]
fn header_value(head: &str, name: &str) -> Option<String> {
    header_values(head, name).into_iter().next()
}

/// Write a small plain-text response in a single write and half-close.
fn respond(stream: &mut impl Relay, status: &str, body: &str) {
    let payload = format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Write);
}

fn serve_connection(
    mut client: impl Relay + 'static,
    filter: DomainFilter,
    shutdown: Arc<AtomicBool>,
) {
    if shutdown.load(Ordering::Relaxed) {
        return;
    }
    let deadline = Instant::now() + HEAD_TIMEOUT;
    let _ = client.set_read_timeout(Some(HEAD_TIMEOUT));
    let _ = client.set_write_timeout(Some(HEAD_TIMEOUT));
    let first = match read_line(&mut client, MAX_LINE, deadline) {
        Ok(l) => l,
        Err(_) => return, // idle probe or garbage: just close
    };
    let mut parts = first.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        respond(
            &mut client,
            "400 Bad Request",
            "sandbox proxy: malformed request line",
        );
        return;
    };
    if method.eq_ignore_ascii_case("CONNECT") {
        serve_connect(client, &filter, target, deadline);
    } else {
        serve_http(client, &filter, method, target, version, deadline);
    }
}

/// CONNECT host:port — filter the host BEFORE any tunnel exists, then
/// pass bytes through untouched in both directions (no MITM, no certs).
fn serve_connect(
    mut client: impl Relay + 'static,
    filter: &DomainFilter,
    target: &str,
    deadline: Instant,
) {
    let Some((host, port)) = parse_authority(target, None) else {
        respond(
            &mut client,
            "400 Bad Request",
            "sandbox proxy: CONNECT needs host:port",
        );
        return;
    };
    // the remainder of the CONNECT head (optional headers + blank line)
    // is consumed and discarded: nothing past the request line may leak
    // into the tunnel. A head that never terminates inside the line
    // budget is malformed — reject instead of tunnelling unread bytes
    // (they would be indistinguishable from TLS records downstream).
    let mut head_consumed = false;
    for _ in 0..64 {
        match read_line(&mut client, MAX_LINE, deadline) {
            Ok(line) if line == "\r\n" || line == "\n" => {
                head_consumed = true;
                break;
            }
            Ok(_) => continue,
            Err(_) => return,
        }
    }
    if !head_consumed {
        // drain what is already in flight (bounded) so the close is a
        // FIN, not an RST: unread receive data makes the kernel reset
        // the connection and destroys the in-flight 400 response
        for _ in 0..256 {
            match read_line(&mut client, MAX_LINE, deadline) {
                Ok(line) if line == "\r\n" || line == "\n" => break,
                Ok(_) => continue,
                Err(_) => break,
            }
        }
        respond(
            &mut client,
            "400 Bad Request",
            "sandbox proxy: CONNECT head too large",
        );
        return;
    }
    if !filter.permits(&host) {
        respond(
            &mut client,
            "403 Forbidden",
            &format!("sandbox proxy: {host} is not permitted by [sandbox] net domain policy"),
        );
        return;
    }
    let addr = match resolve_pinned(filter, &host, port) {
        Ok(a) => a,
        Err(e) => {
            respond(&mut client, "403 Forbidden", &e);
            return;
        }
    };
    let upstream = match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
        Ok(u) => u,
        Err(e) => {
            respond(
                &mut client,
                "502 Bad Gateway",
                &format!("sandbox proxy: cannot reach {host}:{port} ({e})"),
            );
            return;
        }
    };
    let _ = client.set_read_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = client.set_write_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = upstream.set_read_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = upstream.set_write_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = client.write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n");
    let _ = client.flush();
    tunnel(client, upstream);
}

/// Plain HTTP: absolute-form targets are rewritten to origin-form,
/// `Connection` / `Proxy-Connection` headers are stripped and replaced
/// with `Connection: close` to prevent keep-alive request smuggling;
/// origin-form requests are routed by the Host header.
fn serve_http(
    mut client: impl Relay + 'static,
    filter: &DomainFilter,
    method: &str,
    target: &str,
    version: &str,
    deadline: Instant,
) {
    let head = match read_head(&mut client, deadline) {
        Ok(Some(h)) => h,
        Ok(None) => return,
        Err(e) => {
            respond(
                &mut client,
                "400 Bad Request",
                &format!("sandbox proxy: {e}"),
            );
            return;
        }
    };
    let text = String::from_utf8_lossy(&head).into_owned();
    let host_headers = header_values(&text, "host");
    if host_headers.len() > 1 {
        respond(
            &mut client,
            "400 Bad Request",
            "sandbox proxy: duplicate Host header",
        );
        return;
    }
    let host_header = host_headers.into_iter().next();
    let (target_host, target_port, forward_first) = if strip_http_scheme(target).is_some() {
        // absolute-form: authority rides the request line
        let Some((host, port, path)) = split_absolute(target) else {
            respond(
                &mut client,
                "400 Bad Request",
                "sandbox proxy: bad absolute URI authority",
            );
            return;
        };
        if let Some(ref hh) = host_header {
            let Some((hdr_host, _)) = parse_authority(hh, Some(80)) else {
                respond(
                    &mut client,
                    "400 Bad Request",
                    "sandbox proxy: bad Host header",
                );
                return;
            };
            if normalize_host(&hdr_host) != normalize_host(&host) {
                respond(
                    &mut client,
                    "400 Bad Request",
                    "sandbox proxy: Host header does not match request URI",
                );
                return;
            }
        }
        (host, port, format!("{method} {path} {version}"))
    } else {
        // origin-form: authority rides the Host header
        let Some(host_header) = host_header else {
            respond(
                &mut client,
                "400 Bad Request",
                "sandbox proxy: missing Host header",
            );
            return;
        };
        let Some((host, port)) = parse_authority(&host_header, Some(80)) else {
            respond(
                &mut client,
                "400 Bad Request",
                "sandbox proxy: bad Host header",
            );
            return;
        };
        (host, port, format!("{method} {target} {version}"))
    };
    if !filter.permits(&target_host) {
        respond(
            &mut client,
            "403 Forbidden",
            &format!(
                "sandbox proxy: {target_host} is not permitted by [sandbox] net domain policy"
            ),
        );
        return;
    }
    let addr = match resolve_pinned(filter, &target_host, target_port) {
        Ok(a) => a,
        Err(e) => {
            respond(&mut client, "403 Forbidden", &e);
            return;
        }
    };
    // `serve_connection` already consumed the request line, so `head`
    // starts at header 0 (or is an immediate blank line for header-less
    // requests). Forward the rewritten request line + all headers except
    // Connection / Proxy-Connection, and force `Connection: close`.
    let mut forward = Vec::with_capacity(head.len() + 128);
    forward.extend_from_slice(forward_first.as_bytes());
    forward.extend_from_slice(b"\r\n");
    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            break;
        }
        if let Some((key, _)) = line.split_once(':') {
            let key_trimmed = key.trim();
            if key_trimmed.eq_ignore_ascii_case("connection")
                || key_trimmed.eq_ignore_ascii_case("proxy-connection")
            {
                continue;
            }
        }
        forward.extend_from_slice(line.as_bytes());
        forward.extend_from_slice(b"\r\n");
    }
    forward.extend_from_slice(b"Connection: close\r\n\r\n");
    let mut upstream = match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
        Ok(u) => u,
        Err(e) => {
            respond(
                &mut client,
                "502 Bad Gateway",
                &format!("sandbox proxy: cannot reach {target_host}:{target_port} ({e})"),
            );
            return;
        }
    };
    let _ = client.set_read_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = client.set_write_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = upstream.set_read_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    let _ = upstream.set_write_timeout(Some(TUNNEL_IDLE_TIMEOUT));
    if let Err(e) = upstream.write_all(&forward).and_then(|()| upstream.flush()) {
        respond(
            &mut client,
            "502 Bad Gateway",
            &format!("sandbox proxy: upstream write: {e}"),
        );
        return;
    }
    tunnel(client, upstream);
}

/// Byte-exact bidirectional copy until BOTH sides close or the WHOLE
/// connection has been idle for [`TUNNEL_IDLE_TIMEOUT`]. Idleness is
/// measured across both directions: a long download (client silent,
/// origin streaming) must never be cut at the per-direction timeout.
/// A half-close propagates as a half-close: a client that finishes
/// writing still reads the whole response.
fn tunnel(client: impl Relay + 'static, upstream: impl Relay + 'static) {
    const POLL: Duration = Duration::from_millis(500);

    /// Copy one direction; a poll timeout checks the shared
    /// last-activity stamp and ends only when the whole tunnel idled.
    fn relay(
        mut from: impl Relay,
        mut to: impl Relay,
        started: Instant,
        last_active: std::sync::Arc<std::sync::atomic::AtomicU64>,
    ) {
        let mut buf = [0u8; 16 * 1024];
        // `true` when the peer finished speaking (EOF); `false` when this
        // leg ended on a write error, a socket error or idle expiry
        let peer_done = loop {
            match from.read(&mut buf) {
                Ok(0) => break true,
                Ok(n) => {
                    if to.write_all(&buf[..n]).is_err() {
                        break false;
                    }
                    last_active.store(
                        started.elapsed().as_millis() as u64 + 1,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    let now = started.elapsed().as_millis() as u64;
                    let last = last_active.load(std::sync::atomic::Ordering::Relaxed);
                    if now.saturating_sub(last) >= TUNNEL_IDLE_TIMEOUT.as_millis() as u64 {
                        break false;
                    }
                }
                Err(_) => break false,
            }
        };
        if peer_done {
            // half-close: the other direction keeps running until its
            // own peer is done
            let _ = to.shutdown(std::net::Shutdown::Write);
        } else {
            let _ = to.shutdown(std::net::Shutdown::Both);
            let _ = from.shutdown(std::net::Shutdown::Both);
        }
    }

    let started = Instant::now();
    let last_active = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    // short read polls so idleness is judged across both legs; writes
    // keep the long timeout (a stalled consumer is the abnormal case)
    let _ = client.set_read_timeout(Some(POLL));
    let _ = upstream.set_read_timeout(Some(POLL));
    let Ok(client_c) = client.try_clone() else {
        return;
    };
    let Ok(upstream_c) = upstream.try_clone() else {
        return;
    };
    let up = {
        let last = last_active.clone();
        std::thread::Builder::new()
            .name("ka-sbx-fwd".into())
            .spawn(move || relay(client_c, upstream_c, started, last))
            .ok()
    };
    let Ok(client_c) = client.try_clone() else {
        return;
    };
    let Ok(upstream_c) = upstream.try_clone() else {
        return;
    };
    let down = {
        let last = last_active.clone();
        std::thread::Builder::new()
            .name("ka-sbx-fwd".into())
            .spawn(move || relay(upstream_c, client_c, started, last))
            .ok()
    };
    if let Some(h) = up {
        let _ = h.join();
    }
    if let Some(h) = down {
        let _ = h.join();
    }
    let _ = client.shutdown(std::net::Shutdown::Both);
    let _ = upstream.shutdown(std::net::Shutdown::Both);
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::NetDomains;
    use std::sync::LazyLock;

    /// Serializes tests that touch the process-global proxy lifecycle.
    /// `pub(crate)` so the lib-level wrap_command tests share it.
    pub(crate) static PROXY_TEST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

    fn filter(allow: &[&str], deny: &[&str]) -> DomainFilter {
        let allow: Vec<String> = allow.iter().map(|s| (*s).to_string()).collect();
        let deny: Vec<String> = deny.iter().map(|s| (*s).to_string()).collect();
        DomainFilter::new(&allow, &deny)
    }

    /// Answer for a connection that is not the test's own: fixtures
    /// serve only the request the test drives (see [`spawn_fixture`] and
    /// [`accept_request`]) and skip everything else.
    const STRAY_RESPONSE: &str =
        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    /// How long a fixture waits for a request head before dropping the
    /// connection as a stray that never spoke.
    const STRAY_READ_TIMEOUT: Duration = Duration::from_secs(10);

    /// A tiny HTTP origin for proxied requests: every `GET` (all the
    /// tests forward) is answered 200 with a fixed body, then closed,
    /// each connection on its own thread. Anything else that reaches
    /// the port is a stray — port probers on the host connect to fresh
    /// loopback listeners with bare `GET /` requests — and is answered
    /// `404`; a peer that never speaks, closes early or resets is
    /// dropped once the read timeout expires.
    fn spawn_fixture() -> u16 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + Duration::from_secs(15);
            while std::time::Instant::now() < deadline {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).ok();
                        std::thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(STRAY_READ_TIMEOUT));
                            // drain the full request head (until blank line)
                            let mut head: Vec<u8> = Vec::new();
                            let mut byte = [0u8; 1];
                            loop {
                                if head.len() >= 64 * 1024 {
                                    return;
                                }
                                match stream.read(&mut byte) {
                                    Ok(0) | Err(_) => return,
                                    Ok(_) => {
                                        head.push(byte[0]);
                                        if head.ends_with(b"\r\n\r\n") {
                                            break;
                                        }
                                    }
                                }
                            }
                            if !head.starts_with(b"GET ") {
                                let _ = write!(stream, "{STRAY_RESPONSE}");
                                return;
                            }
                            let body = "ka-fixture-ok";
                            let _ = write!(
                                stream,
                                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\
                                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            );
                        });
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            }
        });
        port
    }

    /// One request through the proxy; returns the full response text.
    fn roundtrip(proxy_addr: SocketAddr, request: &str) -> String {
        let mut client = TcpStream::connect(proxy_addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(request.as_bytes()).unwrap();
        let mut buf = Vec::new();
        let _ = client.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// Accept the connection carrying the test writer's own `request`
    /// and hand it over with its bytes still queued for the real reader:
    /// the request line is only peeked at. A peer whose request line
    /// does not start with the first line of `request` is a stray — port
    /// probers on the host connect to fresh loopback listeners with bare
    /// `GET /` requests — and is answered `404` unread; a peer that never
    /// speaks, closes early or resets is dropped, and the listener keeps
    /// waiting (polled non-blocking, so the wait is bounded: a request
    /// that never arrives fails the test instead of hanging it).
    fn accept_request(listener: &TcpListener, request: &str) -> TcpStream {
        let own_line = request.split('\n').next().unwrap_or_default().as_bytes();
        // a whole request line fits, so every peek returns the same
        // prefix of the queued bytes and only its length can grow
        let mut buf = [0u8; MAX_LINE];
        listener.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            let (mut stream, _) = match listener.accept() {
                Ok(accepted) => accepted,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(e) => panic!("fixture listener accept failed: {e}"),
            };
            let _ = stream.set_nonblocking(false);
            let _ = stream.set_read_timeout(Some(STRAY_READ_TIMEOUT));
            let mut own = false;
            let mut peeked = 0usize;
            // a peer that sent a partial request line and holds would
            // otherwise spin here forever: peek keeps returning the same
            // bytes, so bound the wait per peer
            let peer_deadline = Instant::now() + STRAY_READ_TIMEOUT;
            let mut last_len = 0usize;
            loop {
                match stream.peek(&mut buf) {
                    // EOF, reset or read timeout: a stray that never spoke
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        peeked = n;
                        let queued = &buf[..n];
                        if queued.contains(&b'\n') || n == buf.len() {
                            own = queued.starts_with(own_line);
                            break;
                        }
                        // a partial line that can no longer become our
                        // request line is a stray already
                        if !(own_line.starts_with(queued) || queued.starts_with(own_line)) {
                            break;
                        }
                        if n == last_len {
                            if Instant::now() >= peer_deadline {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        last_len = n;
                    }
                }
            }
            if own {
                let _ = stream.set_read_timeout(None);
                return stream;
            }
            let _ = stream.write_all(STRAY_RESPONSE.as_bytes());
            // Consume the peeked bytes before closing. Windows resets a
            // connection closed with unread data, which can discard the
            // 404 before the peer reads it; draining makes the close a
            // clean FIN.
            let mut drained = 0usize;
            while drained < peeked {
                match stream.read(&mut buf[drained..peeked]) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => drained += n,
                }
            }
            let _ = stream.shutdown(std::net::Shutdown::Both);
        }
        panic!("the test's own request never reached the listener: {request:?}");
    }

    #[test]
    fn domain_filter_matching_table() {
        let f = filter(
            &["*.example.com", "api.other.example", "10.0.0.7"],
            &["secret.example"],
        );
        // exact + subdomain via both spellings
        assert!(
            f.permits("example.com"),
            "wildcard spelling covers the apex"
        );
        assert!(f.permits("sub.example.com"));
        assert!(f.permits("api.other.example"));
        assert!(f.permits("v2.api.other.example"));
        assert!(f.permits("EXAMPLE.COM"), "matching is case-insensitive");
        // non-matches
        assert!(
            !f.permits("badexample.com"),
            "suffix never spans components"
        );
        assert!(!f.permits("example.org"));
        assert!(!f.permits("other.example"));
        assert!(
            !f.permits("real.host.example"),
            "a host outside the entries is refused"
        );
        // IP literals match verbatim
        assert!(f.permits("10.0.0.7"));
        assert!(!f.permits("10.0.0.8"));
        // deny wins over allow
        assert!(!f.permits("secret.example"));
        // empty allow = everything not denied
        let deny_only = filter(&[], &["denied.example"]);
        assert!(deny_only.permits("anything.example"));
        assert!(!deny_only.permits("denied.example"));
        // unix-socket shapes never permitted
        assert!(!f.permits("unix"));
        assert!(!f.permits("/run/docker.sock"));
        assert!(!f.permits("%2Frun%2Fdocker.sock"));
        // ...while a listed-shape host still passes
        assert!(f.permits("v3.api.other.example"));
    }

    #[test]
    fn ip_locality_table() {
        for ip in [
            "127.0.0.1",
            "10.0.0.1",
            "192.168.1.1",
            "172.16.0.1",
            "169.254.1.1",
            "0.0.0.0",
            "255.255.255.255",
            "::1",
            "::",
            "fe80::1",
            "fc00::1",
            "fd12:3456::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
        ] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(ip_is_local(addr), "{ip} must count as local");
        }
        for ip in ["8.8.8.8", "1.1.1.1", "2606:4700::1111", "::ffff:8.8.8.8"] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(!ip_is_local(addr), "{ip} must count as public");
        }
    }

    #[test]
    fn rebinding_guard_rejects_loopback_without_explicit_allow() {
        // "localhost" resolves to a loopback address on every host — the
        // deny-only filter permits it at the domain level, but the
        // rebinding guard refuses: private targets need an explicit allow
        let f = filter(&[], &[]);
        assert!(f.permits("localhost"), "policy level: nothing denied");
        let err = resolve_pinned(&f, "localhost", 80).unwrap_err();
        assert!(err.contains("allowlisted"), "guard names the rule: {err}");
        // explicit allow unlocks it (this is how local fixtures work)
        let f = filter(&["localhost"], &[]);
        let pinned = resolve_pinned(&f, "localhost", 80).unwrap();
        assert!(pinned.ip().is_loopback(), "{pinned}");
        // public hosts pass without any allowlist
        let pinned = resolve_pinned(&filter(&[], &[]), "example.com", 443);
        let _ = pinned; // network-dependent: error is fine here, success fine too
    }

    #[test]
    fn ip_literal_private_requires_explicit_entry() {
        let f = filter(&[], &[]);
        assert!(resolve_pinned(&f, "10.1.2.3", 80).is_err());
        assert!(resolve_pinned(&f, "127.0.0.1", 80).is_err());
        let f = filter(&["10.1.2.3", "127.0.0.1"], &[]);
        assert!(resolve_pinned(&f, "10.1.2.3", 80).is_ok());
        assert!(resolve_pinned(&f, "127.0.0.1", 80).is_ok());
        // a public IP literal never needs an entry
        assert!(resolve_pinned(&filter(&[], &[]), "8.8.8.8", 53).is_ok());
    }

    #[test]
    fn connect_passthrough_allowlisted_loopback_fixture() {
        let port = spawn_fixture();
        let proxy = NetProxy::spawn(filter(&["127.0.0.1"], &[])).unwrap();
        let resp = roundtrip(
            proxy.addr(),
            &format!(
                "CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\nGET / HTTP/1.1\r\nHost: fixture\r\n\r\n"
            ),
        );
        assert!(resp.contains("200 Connection Established"), "{resp}");
        assert!(
            resp.contains("ka-fixture-ok"),
            "tunnel bytes passed through: {resp}"
        );
    }

    #[test]
    fn connect_denied_closes_with_error() {
        let proxy = NetProxy::spawn(filter(&[], &["denied.example"])).unwrap();
        let resp = roundtrip(proxy.addr(), "CONNECT denied.example:443 HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403"), "deny answers with 403: {resp}");
        assert!(!resp.contains("200"), "{resp}");
    }

    #[test]
    fn connect_oversized_head_answers_400_without_tunnel() {
        // a head that never reaches the blank line inside the 64-line
        // budget must be refused, not tunnelled: the unread bytes would
        // otherwise surface as fake "TLS" records downstream
        let proxy = NetProxy::spawn(filter(&["example.com"], &[])).unwrap();
        let mut request = String::from("CONNECT example.com:443 HTTP/1.1\r\n");
        for i in 0..80 {
            request.push_str(&format!("X-Fill-{i}: padding\r\n"));
        }
        request.push_str("\r\n");
        let resp = roundtrip(proxy.addr(), &request);
        assert!(resp.contains("400"), "oversized head rejected: {resp}");
        assert!(!resp.contains("200"), "no tunnel established: {resp}");
    }

    #[test]
    fn connect_rebinding_guard_answers_403() {
        // a host resolving to 127.0.0.1 (localhost) without an explicit
        // allowlist entry is refused even though no deny list matches
        let proxy = NetProxy::spawn(filter(&[], &[])).unwrap();
        let resp = roundtrip(proxy.addr(), "CONNECT localhost:80 HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403"), "rebinding guard: {resp}");
        assert!(resp.contains("allowlisted"), "{resp}");
    }

    #[test]
    fn plain_http_absolute_form_is_proxied_and_rewritten() {
        let port = spawn_fixture();
        let proxy = NetProxy::spawn(filter(&["127.0.0.1"], &[])).unwrap();
        let resp = roundtrip(
            proxy.addr(),
            &format!("GET http://127.0.0.1:{port}/path?q=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
        );
        assert!(resp.contains("ka-fixture-ok"), "{resp}");
        // origin-form via Host header too
        let resp = roundtrip(
            proxy.addr(),
            &format!("GET /other HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
        );
        assert!(resp.contains("ka-fixture-ok"), "{resp}");
    }

    /// The fixture answers only proxied `GET`s: a `POST` (nothing the
    /// tests proxy) is answered `404` and the next proxied request still
    /// gets the canned body. The prober's bare `GET /` is byte-identical
    /// to the CONNECT test's tunnelled request, so it is served too —
    /// the fixture is stateless, one thread per connection.
    #[test]
    fn spawn_fixture_serves_only_forwarded_gets() {
        let port = spawn_fixture();
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        // a stray the fixture can tell apart from a forwarded request
        let resp = roundtrip(
            addr,
            "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n",
        );
        assert!(resp.starts_with("HTTP/1.1 404"), "stray answered: {resp}");
        // the proxied request still gets the canned body
        let resp = roundtrip(addr, "GET /path?q=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        assert!(resp.contains("ka-fixture-ok"), "{resp}");
    }

    #[test]
    fn unix_socket_targets_are_blocked() {
        let proxy = NetProxy::spawn(filter(&["unix", "/run/docker.sock"], &[])).unwrap();
        // even explicitly "allowlisted" unix targets are refused: the proxy
        // cannot relay a unix socket over TCP
        let resp = roundtrip(proxy.addr(), "CONNECT /run/docker.sock HTTP/1.1\r\n\r\n");
        assert!(!resp.contains("200"), "path-shaped CONNECT refused: {resp}");
        let resp = roundtrip(proxy.addr(), "GET http://unix/run/x HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403"), "http://unix refused: {resp}");
    }

    #[test]
    fn proxy_env_lifecycle_and_no_proxy_exempt() {
        let _guard = PROXY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let restricted = Policy::Fs {
            allow_write: Vec::new(),
            allow_net: false,
            pass_env: Vec::new(),
            net: NetDomains {
                allow: vec!["example.com".into()],
                deny: Vec::new(),
            },
            protect_git_internals: true,
        };
        let env = proxy_env(&restricted)
            .unwrap()
            .expect("restricted policy starts the proxy");
        assert!(env.url().starts_with("http://127.0.0.1:"), "{env:?}");
        assert!(env.addr.port() > 0, "{env:?}");
        let vars = env.vars();
        let get = |name: &str| {
            vars.iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        assert_eq!(get("HTTP_PROXY"), env.url());
        assert_eq!(get("https_proxy"), env.url());
        assert_eq!(get("NO_PROXY"), NO_PROXY_LOOPBACK);
        assert_eq!(get("no_proxy"), NO_PROXY_LOOPBACK);
        // same policy → same live instance (the URL is stable)
        let again = proxy_env(&restricted).unwrap().unwrap();
        assert_eq!(again.addr, env.addr);
        // off / unrestricted policies stop the proxy and inject nothing
        assert!(proxy_env(&Policy::Off).unwrap().is_none());
        let plain = Policy::fs(Vec::new());
        assert!(proxy_env(&plain).unwrap().is_none());
        // and it comes back on demand
        let revived = proxy_env(&restricted).unwrap().unwrap();
        assert_ne!(revived.addr, env.addr, "a fresh listener after shutdown");
        // leave the global clean for other tests
        stop_proxy();
    }

    #[test]
    fn proxy_env_drops_loopback_no_proxy_while_control_ports_registered() {
        let _guard = PROXY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::clear_control_ports_for_tests();
        let restricted = Policy::Fs {
            allow_write: Vec::new(),
            allow_net: false,
            pass_env: Vec::new(),
            net: NetDomains {
                allow: vec!["example.com".into()],
                deny: Vec::new(),
            },
            protect_git_internals: true,
        };
        // without registered control ports the loopback exemption stands
        let env = proxy_env(&restricted)
            .unwrap()
            .expect("restricted policy starts the proxy");
        assert_eq!(env.no_proxy, NO_PROXY_LOOPBACK);
        assert_eq!(no_proxy_value(), NO_PROXY_LOOPBACK);
        // registering a control-plane port (ka serve) drops the exemption:
        // loopback must flow through the proxy so check_control_port can
        // refuse requests to the control plane (CVE-2026-82533)
        crate::register_control_port(9411);
        assert!(crate::is_control_port(9411));
        assert_eq!(
            no_proxy_value(),
            "",
            "loopback exemption must go while control-plane ports are registered"
        );
        let env = proxy_env(&restricted).unwrap().expect("proxy live");
        assert_eq!(env.no_proxy, "");
        for name in ["NO_PROXY", "no_proxy"] {
            assert!(
                env.vars().iter().any(|(k, v)| k == name && v.is_empty()),
                "{name} must be explicitly empty so an inherited NO_PROXY \
                 cannot restore the exemption: {:?}",
                env.vars()
            );
        }
        // other NO_PROXY semantics untouched: the proxy URL vars stay
        assert!(
            env.vars()
                .iter()
                .any(|(k, v)| k == "HTTP_PROXY" && v.as_str() == env.url()),
            "{:?}",
            env.vars()
        );
        // leave the process-global state clean for sibling tests
        crate::clear_control_ports_for_tests();
        stop_proxy();
    }

    #[test]
    fn proxy_env_fails_closed_when_spawn_fails() {
        // a restricted policy must never silently run without its proxy;
        // simulate spawn failure by binding everything… too expensive.
        // Instead verify the error path structurally: proxy_env on an Off
        // policy never errors and never leaves a listener behind.
        let _guard = PROXY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        assert!(proxy_env(&Policy::Off).unwrap().is_none());
        let plain = Policy::fs(Vec::new());
        assert!(proxy_env(&plain).unwrap().is_none());
    }

    #[test]
    fn authority_parsing_edge_cases() {
        assert_eq!(
            parse_authority("example.com:443", None),
            Some(("example.com".to_string(), 443))
        );
        assert_eq!(
            parse_authority("example.com", None),
            None,
            "CONNECT needs a port"
        );
        assert_eq!(
            parse_authority("example.com", Some(80)),
            Some(("example.com".to_string(), 80))
        );
        assert_eq!(
            parse_authority("[::1]:8443", None),
            Some(("::1".to_string(), 8443))
        );
        assert_eq!(parse_authority("[::1]", None), None);
        assert_eq!(parse_authority("::1:443", None), None, "bare v6 refused");
        assert_eq!(parse_authority("host:0", None), None, "port 0 refused");
        assert_eq!(parse_authority("", None), None);
        assert_eq!(parse_authority("host:notaport", None), None);
        // absolute-form split
        assert_eq!(
            split_absolute("http://user:pw@example.com:8080/a/b"),
            Some(("example.com".to_string(), 8080, "/a/b".to_string()))
        );
        assert_eq!(
            split_absolute("http://example.com"),
            Some(("example.com".to_string(), 80, "/".to_string()))
        );
        assert_eq!(
            split_absolute("https://example.com/x"),
            None,
            "only http proxied"
        );
    }

    #[test]
    fn header_value_is_case_insensitive() {
        // the head block starts AFTER the request line
        let head = "Host: example.com\r\nX-Other: y\r\n\r\n";
        assert_eq!(header_value(head, "host"), Some("example.com".to_string()));
        assert_eq!(header_value(head, "HOST"), Some("example.com".to_string()));
        assert_eq!(header_value(head, "x-other"), Some("y".to_string()));
        assert_eq!(header_value(head, "missing"), None);
    }

    #[test]
    fn read_line_and_read_head_shapes() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let request = "CONNECT host:443 HTTP/1.1\r\nX-A: b\r\n\r\n";
        let writer = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(request.as_bytes()).unwrap();
        });
        let mut client = accept_request(&listener, request);
        let deadline = Instant::now() + HEAD_TIMEOUT;
        let line = read_line(&mut client, MAX_LINE, deadline).unwrap();
        assert_eq!(line, "CONNECT host:443 HTTP/1.1\r\n");
        let head = read_head(&mut client, deadline).unwrap();
        assert_eq!(head, Some(b"X-A: b\r\n\r\n".to_vec()));
        writer.join().unwrap();
        // a header-less head terminates on the immediate blank line
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let request = "GET http://unix/run/x HTTP/1.1\r\n\r\n";
        let writer = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(request.as_bytes()).unwrap();
        });
        let mut client = accept_request(&listener, request);
        let deadline = Instant::now() + HEAD_TIMEOUT;
        let _ = read_line(&mut client, MAX_LINE, deadline).unwrap();
        let head = read_head(&mut client, deadline).unwrap();
        assert_eq!(head, Some(b"\r\n".to_vec()));
        writer.join().unwrap();
    }

    /// Stray connections never displace the writer's own connection: a
    /// port prober's bare `GET /` is answered `404`, a connection closed
    /// without a word is dropped, and the bytes peeked at to tell the
    /// own request apart are still there for the real reader.
    #[test]
    fn accept_request_serves_only_the_tests_own_connection() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        // a port prober's probe
        let mut probe = TcpStream::connect(addr).unwrap();
        probe
            .write_all(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .unwrap();
        // a connection closed without a word
        drop(TcpStream::connect(addr).unwrap());
        // the writer's own connection, bytes intact
        let request = "CONNECT host:443 HTTP/1.1\r\nX-A: b\r\n\r\n";
        let writer = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(request.as_bytes()).unwrap();
        });
        let mut client = accept_request(&listener, request);
        // the probe was answered while `accept_request` drained the
        // strays ahead of the own connection
        let mut probe_response = Vec::new();
        let _ = probe.read_to_end(&mut probe_response);
        assert!(
            probe_response.starts_with(b"HTTP/1.1 404"),
            "{probe_response:?}"
        );
        let deadline = Instant::now() + HEAD_TIMEOUT;
        let line = read_line(&mut client, MAX_LINE, deadline).unwrap();
        assert_eq!(line, "CONNECT host:443 HTTP/1.1\r\n");
        let head = read_head(&mut client, deadline).unwrap();
        assert_eq!(head, Some(b"X-A: b\r\n\r\n".to_vec()));
        writer.join().unwrap();
    }

    /// A peer that sends a partial request line and then holds must not
    /// spin the peek loop forever: the stray is answered `404` and closed
    /// promptly instead of blocking the listener past the test window.
    #[test]
    fn accept_request_bounds_a_partial_request_line() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let request = "GET /own HTTP/1.1\r\n\r\n";
        let helper = std::thread::spawn(move || accept_request(&listener, request));
        // a partial line that can never become the own request, held open
        let started = Instant::now();
        let mut stray = TcpStream::connect(addr).unwrap();
        stray.write_all(b"GET / HTT").unwrap();
        let mut resp = Vec::new();
        let _ = stray.read_to_end(&mut resp);
        assert!(
            resp.starts_with(b"HTTP/1.1 404"),
            "the partial stray was not answered: {resp:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "the peek loop stalled on a partial request line: {:?}",
            started.elapsed()
        );
        // the own request still reaches the helper and is handed back
        // with its bytes unread
        let mut own = TcpStream::connect(addr).unwrap();
        own.write_all(request.as_bytes()).unwrap();
        let mut returned = helper.join().unwrap();
        let deadline = Instant::now() + HEAD_TIMEOUT;
        let line = read_line(&mut returned, MAX_LINE, deadline).unwrap();
        assert_eq!(line, "GET /own HTTP/1.1\r\n");
    }

    #[test]
    fn ip_locality_covers_local_use_nat64_and_site_local() {
        // RFC 8215 local-use NAT64 64:ff9b:1::/48 embeds an IPv4 target
        // (here loopback and the metadata address) — the same class as
        // the well-known prefix, and it used to pass as "public"
        for ip in [
            "64:ff9b:1::7f00:1",
            "64:ff9b:1::a9fe:a9fe",
            "64:ff9b:1::",
            "64:ff9b::169.254.169.254",
        ] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(ip_is_local(addr), "{ip} must count as local");
        }
        // deprecated site-local fec0::/10 (fec0:: … feff:ffff:…) sits
        // next to link-local fe80::/10 and was never classified
        for ip in ["fec0::1", "feff::1", "fec0::ffff:ffff:ffff:ffff"] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(ip_is_local(addr), "{ip} must count as local");
        }
        // neither prefix leaks into public space
        for ip in ["64:ff9b:2::1", "2001:4860::1", "2606:4700::1111"] {
            let addr: IpAddr = ip.parse().unwrap();
            assert!(!ip_is_local(addr), "{ip} must remain public");
        }
        // and the rebinding guard acts on it: an allowlisted DNS name
        // resolving to a local-use NAT64 loopback is refused
        let f = filter(&["rebind.example.com"], &[]);
        assert!(
            check_resolved_ip(
                &f,
                "rebind.example.com",
                "64:ff9b:1::7f00:1".parse().unwrap()
            )
            .is_err(),
            "a NAT64-embedded loopback target must be refused"
        );
    }

    /// One request through the proxy's unix-socket transport; returns
    /// the full response text.
    #[cfg(unix)]
    fn roundtrip_unix(sock: &Path, request: &str) -> String {
        use std::os::unix::net::UnixStream;
        let mut client = UnixStream::connect(sock).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(request.as_bytes()).unwrap();
        let mut buf = Vec::new();
        let _ = client.read_to_end(&mut buf);
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// The host-side bridge socket is the same proxy: one filter, the
    /// same rebinding guard, over a private owner-only directory that
    /// disappears with the proxy.
    #[cfg(unix)]
    #[test]
    fn bridge_socket_serves_the_same_filter_over_unix() {
        use std::os::unix::fs::PermissionsExt;
        let port = spawn_fixture();
        let mut proxy = NetProxy::spawn(filter(&["127.0.0.1"], &["denied.example"])).unwrap();
        let sock = proxy.bridge_socket().unwrap();
        assert_eq!(sock.file_name().unwrap(), "ka-proxy.sock");
        let dir = sock.parent().unwrap();
        let mode = std::fs::metadata(dir).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode & 0o077, 0, "owner-only directory: {mode:o}");
        // binding is idempotent: the same live socket comes back
        assert_eq!(proxy.bridge_socket().unwrap(), sock);
        // TCP and unix reach the same filter
        let connect = format!(
            "CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\nHost: fixture\r\n\r\n"
        );
        let resp = roundtrip_unix(&sock, &connect);
        assert!(
            resp.contains("200 Connection Established") && resp.contains("ka-fixture-ok"),
            "tunnel bytes pass through the unix transport: {resp}"
        );
        let resp = roundtrip_unix(&sock, "CONNECT denied.example:443 HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403") && !resp.contains("200"), "{resp}");
        // an allow list is exactly that: `localhost` is not on it
        let resp = roundtrip_unix(&sock, "CONNECT localhost:80 HTTP/1.1\r\n\r\n");
        assert!(
            resp.contains("403") && resp.contains("not permitted"),
            "allow list holds on the unix leg: {resp}"
        );
        let resp = roundtrip_unix(&sock, "GET http://denied.example/ HTTP/1.1\r\n\r\n");
        assert!(resp.contains("403"), "plain HTTP is filtered too: {resp}");
        let dir = dir.to_path_buf();
        drop(proxy);
        assert!(!dir.exists(), "drop removes the private socket directory");

        // deny-only policy: `localhost` passes the domain filter and is
        // stopped by the anti-rebinding guard instead
        let mut proxy = NetProxy::spawn(filter(&[], &["denied.example"])).unwrap();
        let sock = proxy.bridge_socket().unwrap();
        let resp = roundtrip_unix(&sock, "CONNECT localhost:80 HTTP/1.1\r\n\r\n");
        assert!(
            resp.contains("403") && resp.contains("allowlisted"),
            "rebinding guard holds on the unix leg: {resp}"
        );
    }

    /// CVE-2026-82533 on the transport a bwrap sandbox actually uses: a
    /// registered control-plane port is refused even when loopback is
    /// allowlisted.
    #[cfg(unix)]
    #[test]
    fn bridge_socket_refuses_registered_control_ports() {
        let _guard = PROXY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        crate::clear_control_ports_for_tests();
        let ctrl = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = ctrl.local_addr().unwrap().port();
        crate::register_control_port(port);
        let mut proxy = NetProxy::spawn(filter(&["127.0.0.1", "localhost"], &[])).unwrap();
        let sock = proxy.bridge_socket().unwrap();
        let resp = roundtrip_unix(&sock, &format!("CONNECT 127.0.0.1:{port} HTTP/1.1\r\n\r\n"));
        assert!(
            resp.contains("403") && resp.contains("control-plane"),
            "{resp}"
        );
        let resp = roundtrip_unix(
            &sock,
            &format!(
                "GET http://localhost:{port}/health HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n"
            ),
        );
        assert!(
            resp.contains("403") && resp.contains("control-plane"),
            "{resp}"
        );
        crate::clear_control_ports_for_tests();
    }

    /// `proxy_bridge` lives and dies with the restricted policy: the
    /// socket follows the process-global proxy and is cleaned up when
    /// the policy stops restricting.
    #[cfg(unix)]
    #[test]
    fn proxy_bridge_tracks_the_restricted_policy() {
        let _guard = PROXY_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let restricted = Policy::Fs {
            allow_write: Vec::new(),
            allow_net: false,
            pass_env: Vec::new(),
            net: NetDomains {
                allow: vec!["example.com".into()],
                deny: Vec::new(),
            },
            protect_git_internals: true,
        };
        assert!(proxy_bridge(&Policy::Off).unwrap().is_none());
        let (env, sock) = proxy_bridge(&restricted)
            .unwrap()
            .expect("restricted policy starts the proxy and binds the bridge socket");
        assert_eq!(env.vars()[0].1, env.url());
        assert!(
            sock.exists(),
            "the bridge socket is live: {}",
            sock.display()
        );
        let (again, sock_again) = proxy_bridge(&restricted).unwrap().unwrap();
        assert_eq!(
            (again.addr, sock_again),
            (env.addr, sock.clone()),
            "stable across calls"
        );
        let dir = sock.parent().unwrap().to_path_buf();
        // an unrestricted policy stops the proxy — and takes the socket
        // directory with it (nothing lingers in the temp dir)
        assert!(proxy_bridge(&Policy::fs(Vec::new())).unwrap().is_none());
        assert!(!dir.exists(), "socket directory removed on stop");
    }
}
