//! Token sources and the `.env` chain. Ladder: process env > `./.env`
//! (read only once the project is trusted — [`allow_project_dotenv`],
//! fail-closed) > `~/.config/ka/.env` > passport registry (vendors
//! served by a registered [`TokenSource`], behind the `passport` cargo
//! feature) > OS keyring (`service "ka"`, user = the env var name).
//! `!command` indirection keeps secrets out of files. A missing or
//! unusable keyring backend silently falls through.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::LazyLock;

/// OS keyring service name passport tiers store credentials under
/// (ratified 2026-09-29: same class as ka's own `service "ka"` keys).
pub const PASSPORT_KEYRING_SERVICE: &str = "ka-passport";

/// Anthropic beta header value that unlocks OAuth-bearer requests on the
/// Messages API. The `anthropic_messages` wire attaches it (plus
/// `Authorization: Bearer`, never `x-api-key`) when the dialect's
/// `auth = "passport"` row carries a token; ka-passport re-exports the
/// constant so the CLI surfaces stay in lockstep.
pub const ANTHROPIC_OAUTH_BETA: &str = "oauth-2025-04-20";

/// The one auth abstraction core ka-dialect accepts (design shape from
/// research/ka-harness/sdk.md §6, ratified 2026-09-29). A passport crate
/// implements this and hooks the auth ladder between the dotenv and
/// keyring tiers via [`register_token_source`].
pub trait TokenSource: Send + Sync {
    /// Bearer token for the vendor's API, refreshing when stale.
    fn token(&self, vendor: &str) -> Result<String, AuthError>;
    /// Which vendors this source can serve (e.g. `["claude-plan"]`).
    fn vendors(&self) -> &[String];
}

/// Passport token failures. Never carries secret material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// No stored credentials for the vendor (never logged in, or logged
    /// out).
    NotLoggedIn {
        /// Vendor prefix asked for.
        vendor: String,
    },
    /// A credential refresh call failed (expired refresh token,
    /// transport error, provider refusal).
    Refresh {
        /// Vendor prefix asked for.
        vendor: String,
        /// Human-readable failure detail (safe to surface).
        message: String,
    },
    /// The OAuth flow itself failed (state mismatch, malformed callback,
    /// endpoint refusal) — distinct from refresh so the CLI can tell
    /// "log in again" from "your session broke".
    Protocol {
        /// Human-readable failure detail (safe to surface).
        message: String,
    },
}

impl std::fmt::Display for AuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AuthError::NotLoggedIn { vendor } => {
                write!(f, "no passport credentials for vendor {vendor:?}")
            }
            AuthError::Refresh { vendor, message } => {
                write!(f, "passport refresh for {vendor:?} failed: {message}")
            }
            AuthError::Protocol { message } => write!(f, "passport protocol error: {message}"),
        }
    }
}
impl std::error::Error for AuthError {}

#[cfg(feature = "passport")]
static REGISTRY: LazyLock<std::sync::RwLock<Vec<std::sync::Arc<dyn TokenSource>>>> =
    LazyLock::new(|| std::sync::RwLock::new(Vec::new()));

/// Register a passport token source globally (ka-passport calls this
/// once at startup, behind the harness `passport` feature). Later
/// registrations for an already-served vendor shadow earlier ones —
/// the LAST registration for a vendor wins.
#[cfg(feature = "passport")]
pub fn register_token_source(source: std::sync::Arc<dyn TokenSource>) {
    if let Ok(mut registry) = REGISTRY.write() {
        registry.retain(|s| !s.vendors().iter().any(|v| source.vendors().contains(v)));
        registry.push(source);
    }
}

/// The registered source serving `vendor`, if any (passport tier only;
/// `None` builds without the feature — keys-only core).
#[cfg(feature = "passport")]
pub fn registered_source_for(vendor: &str) -> Option<std::sync::Arc<dyn TokenSource>> {
    REGISTRY
        .read()
        .ok()?
        .iter()
        .find(|s| s.vendors().iter().any(|v| v == vendor))
        .cloned()
}

/// Bearer token for a passport-served vendor via the registry. `None`
/// when the tier is off, no source serves the vendor, or the source
/// errors — callers fall through the rest of the ladder (which then
/// typically finds nothing, surfacing the instructive bootstrap error).
pub fn resolve_passport_token(vendor: &str) -> Option<String> {
    #[cfg(feature = "passport")]
    {
        registered_source_for(vendor)
            .and_then(|s| s.token(vendor).ok())
            .filter(|t| !t.is_empty())
    }
    #[cfg(not(feature = "passport"))]
    {
        let _ = vendor;
        None
    }
}

/// Whether a registered source serves `vendor` (passport tier; false
/// without the feature). The engine's bootstrap instructive error for
/// `auth = "passport"` rows keys off this.
pub fn passport_serves(vendor: &str) -> bool {
    #[cfg(feature = "passport")]
    {
        registered_source_for(vendor).is_some()
    }
    #[cfg(not(feature = "passport"))]
    {
        let _ = vendor;
        false
    }
}

/// Fail-closed switch for the project `./.env`: off until the CLI
/// approves the project, so a cloned repository cannot override API
/// keys by merely being the working directory. The user
/// `~/.config/ka/.env` is not the project's and loads regardless.
static PROJECT_DOTENV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Let the dotenv layer read the project `./.env`. The CLI flips this
/// right after the project passes its trust gate, before any token
/// resolves; one-way — nothing un-allows it in a process, and the layer
/// is scanned once.
pub fn allow_project_dotenv() {
    PROJECT_DOTENV.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the project `./.env` may be read (see [`allow_project_dotenv`]).
pub fn project_dotenv_allowed() -> bool {
    PROJECT_DOTENV.load(std::sync::atomic::Ordering::Relaxed)
}

static DOTENV: LazyLock<std::sync::RwLock<HashMap<String, String>>> =
    LazyLock::new(|| std::sync::RwLock::new(scan_dotenv()));

/// Insert or update a key in the in-process dotenv layer (used by the TUI
/// key prompt so a saved key works without a restart).
pub fn set_dotenv_key(key: &str, value: &str) {
    if let Ok(mut map) = DOTENV.write() {
        map.insert(key.to_string(), value.to_string());
    }
}

/// Whether a key variable is present anywhere ka would read it: the
/// process environment, the dotenv layer (the trusted project's
/// `./.env`, `~/.config/ka/.env`), or the OS keyring. Reading the map
/// forces the lazy scan if it has not run yet, so a key saved to the
/// dotenv before this process started counts as set — matching what
/// [`resolve_token`] would find.
pub fn key_is_set(env_var: &str) -> bool {
    let spec = env_var.trim();
    !spec.is_empty()
        && (std::env::var(spec).is_ok_and(|v| !v.is_empty())
            || DOTENV
                .read()
                .ok()
                .is_some_and(|map| map.get(spec).is_some_and(|v| !v.is_empty()))
            || keyring_is_set(spec))
}

/// Keyring service name ka stores credential entries under.
const KEYRING_SERVICE: &str = "ka";

/// Best-effort keyring lookup for an env-var-named entry. Any failure —
/// no backend, no entry, blank value — returns `None` so callers fall
/// through as if the layer did not exist.
fn keyring_lookup(env_var: &str) -> Option<String> {
    let entry = keyring::Entry::new(KEYRING_SERVICE, env_var).ok()?;
    match entry.get_password() {
        Ok(v) if !v.is_empty() => Some(v),
        _ => None,
    }
}

/// Whether a keyring entry exists for the variable (best effort; a dead
/// backend counts as absent).
fn keyring_is_set(env_var: &str) -> bool {
    keyring_lookup(env_var).is_some()
}

fn scan_dotenv() -> HashMap<String, String> {
    scan_dotenv_files(dotenv_candidates(
        project_dotenv_allowed(),
        std::env::var("HOME").ok().as_deref(),
    ))
}

/// The files of the dotenv layer, in precedence order: the project
/// `./.env` only once allowed, then the user `~/.config/ka/.env`.
fn dotenv_candidates(project_allowed: bool, home: Option<&str>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if project_allowed {
        candidates.push(PathBuf::from(".env"));
    }
    if let Some(home) = home {
        candidates.push(PathBuf::from(home).join(".config/ka/.env"));
    }
    candidates
}

/// The dotenv layer over explicit files: missing or unreadable files
/// are skipped, and the first definition of a key wins.
fn scan_dotenv_files(candidates: Vec<PathBuf>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for path in candidates {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for line in text.lines() {
            if let Some((k, v)) = parse_env_line(line) {
                map.entry(k).or_insert(v);
            }
        }
    }
    map
}

fn parse_env_line(line: &str) -> Option<(String, String)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    // shell-sourceable env files often carry `export KEY=...`
    let line = line.strip_prefix("export ").unwrap_or(line).trim_start();
    let (key, value) = line.split_once('=')?;
    let key = key.trim().to_string();
    if key.is_empty() {
        return None;
    }
    let value = value.trim();
    let unquoted = value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .or_else(|| value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
        .unwrap_or(value);
    Some((key, unquoted.to_string()))
}

/// Resolve a token spec: an environment variable name (checked against
/// the process env first, then the lazily-scanned `.env` map, then —
/// when a registered [`TokenSource`] serves the name as a vendor — the
/// passport registry, before the OS keyring tier), or `!command` to run
/// (trimmed stdout). The map never overrides real variables.
pub fn resolve_token(spec: &str) -> Option<String> {
    let spec = spec.trim();
    if let Some(cmd) = spec.strip_prefix('!') {
        return run_command(cmd);
    }
    if let Ok(v) = std::env::var(spec) {
        if !v.is_empty() {
            return Some(v);
        }
    }
    DOTENV
        .read()
        .ok()
        .and_then(|map| map.get(spec).cloned())
        .filter(|v| !v.is_empty())
        .or_else(|| resolve_passport_token(spec))
        .or_else(|| keyring_lookup(spec))
}

/// Testable core of [`resolve_token`] against an explicit fallback map
/// (standing in for the dotenv layer).
pub fn resolve_token_with(fallback: &HashMap<String, String>, spec: &str) -> Option<String> {
    let spec = spec.trim();
    if let Some(cmd) = spec.strip_prefix('!') {
        return run_command(cmd);
    }
    if let Ok(v) = std::env::var(spec) {
        if !v.is_empty() {
            return Some(v);
        }
    }
    fallback
        .get(spec)
        .cloned()
        .filter(|v| !v.is_empty())
        .or_else(|| keyring_lookup(spec))
}

/// The keys a comma-separated value names: trimmed, non-empty,
/// de-duplicated in order (`"k1, k2 ,k1"` → `["k1", "k2"]`). A single
/// key is the common case.
pub fn split_key_ring(raw: &str) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    for key in raw.split(',') {
        let key = key.trim();
        if !key.is_empty() && !keys.iter().any(|k| k == key) {
            keys.push(key.to_string());
        }
    }
    keys
}

/// Every key configured for `spec`, primary first: the comma-separated
/// entries of the variable itself (ladder: env > dotenv > passport >
/// keyring), then those of the plural fallback (`OPENAI_API_KEYS` for
/// `OPENAI_API_KEY`). Empty when nothing resolves.
pub fn resolve_token_keys(spec: &str) -> Vec<String> {
    key_ring_with(resolve_token, spec)
}

/// Testable core of [`resolve_token_keys`] against an explicit fallback
/// map (standing in for the dotenv layer).
pub fn resolve_token_keys_with(fallback: &HashMap<String, String>, spec: &str) -> Vec<String> {
    key_ring_with(|s| resolve_token_with(fallback, s), spec)
}

fn key_ring_with(resolve: impl Fn(&str) -> Option<String>, spec: &str) -> Vec<String> {
    let spec = spec.trim();
    let mut keys = split_key_ring(&resolve(spec).unwrap_or_default());
    // `X_API_KEY` falls back to the plural `X_API_KEYS` for extra keys
    if let Some(plural) = spec
        .strip_suffix("_KEY")
        .filter(|stem| !stem.is_empty())
        .map(|stem| format!("{stem}_KEYS"))
    {
        for key in split_key_ring(&resolve(&plural).unwrap_or_default()) {
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    keys
}

/// [`resolve_token_keys`] rotated to this request's start: successive
/// calls start on successive keys (round-robin per variable, across the
/// process). The wire sends the first and keeps the rest for failover on
/// 429/401 (`client.rs`).
pub fn resolve_token_ring(spec: &str) -> Vec<String> {
    rotate_ring(resolve_token_keys(spec), ring_cursor(spec))
}

/// `keys` rotated so index `cursor` (mod the ring length) comes first.
fn rotate_ring(mut keys: Vec<String>, cursor: usize) -> Vec<String> {
    if !keys.is_empty() {
        // split the borrows: the length is read before the rotation
        let len = keys.len();
        keys.rotate_left(cursor % len);
    }
    keys
}

static RING_CURSORS: LazyLock<std::sync::RwLock<HashMap<String, usize>>> =
    LazyLock::new(|| std::sync::RwLock::new(HashMap::new()));

fn ring_cursor(spec: &str) -> usize {
    if let Ok(mut cursors) = RING_CURSORS.write() {
        let cursor = cursors.entry(spec.to_string()).or_insert(0);
        let current = *cursor;
        *cursor = cursor.wrapping_add(1);
        return current;
    }
    0
}

fn run_command(cmd: &str) -> Option<String> {
    let mut parts = cmd.split_whitespace();
    let program = parts.next()?;
    let output = std::process::Command::new(program)
        .args(parts)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (!stdout.is_empty()).then_some(stdout)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    // ── MODEL-01 · passport registry (passport tier only) ───────────

    #[cfg(feature = "passport")]
    mod passport {
        use super::*;
        use std::sync::Arc;

        /// Serializes tests that touch the process-global registry
        /// (there is no unregister; one lock keeps orders deterministic).
        static REG_SER: LazyLock<parking_lot::Mutex<()>> =
            LazyLock::new(|| parking_lot::Mutex::new(()));

        struct FixedSource {
            vendors: Vec<String>,
            token: String,
            fail: bool,
        }

        impl FixedSource {
            fn serving(vendor: &str, token: &str) -> Self {
                Self {
                    vendors: vec![vendor.to_string()],
                    token: token.to_string(),
                    fail: false,
                }
            }
        }

        impl TokenSource for FixedSource {
            fn token(&self, _vendor: &str) -> Result<String, AuthError> {
                if self.fail {
                    Err(AuthError::Refresh {
                        vendor: _vendor.to_string(),
                        message: "refresh endpoint down".to_string(),
                    })
                } else {
                    Ok(self.token.clone())
                }
            }
            fn vendors(&self) -> &[String] {
                &self.vendors
            }
        }

        #[test]
        fn registry_consults_before_keyring_and_only_for_served_vendors() {
            let _guard = REG_SER.lock();
            let var = "claude-plan";
            // a keyring entry the registry must shadow for served vendors
            let keyring_seeded = match keyring::Entry::new("ka", var) {
                Ok(entry) => entry.set_password("from-keyring").is_ok(),
                Err(_) => false,
            };
            register_token_source(Arc::new(FixedSource::serving(var, "from-passport")));
            // served vendor: the registry answers before the keyring tier
            assert_eq!(
                resolve_token(var).as_deref(),
                Some("from-passport"),
                "registry sits before the keyring in the ladder"
            );
            assert!(passport_serves(var));
            assert!(resolve_passport_token(var).as_deref() == Some("from-passport"));
            // env still beats the registry (ladder order preserved)
            // — asserted indirectly: HOME resolves to env, not registry
            if std::env::var("HOME").is_ok() {
                assert_ne!(resolve_token("HOME").as_deref(), Some("from-passport"));
            }
            // an unserved vendor name never consults the registry
            assert!(!passport_serves("unserved-vendor-xyz"));
            assert_eq!(resolve_passport_token("unserved-vendor-xyz"), None);
            if keyring_seeded {
                // an unserved spec still reaches the keyring tier
                let key_var = "KA_TEST_REG_KEYRING_XYZ";
                if keyring::Entry::new("ka", key_var)
                    .ok()
                    .is_some_and(|e| e.set_password("from-keyring").is_ok())
                {
                    assert_eq!(resolve_token(key_var).as_deref(), Some("from-keyring"));
                    let _ = keyring::Entry::new("ka", key_var)
                        .unwrap()
                        .delete_credential();
                }
                let _ = keyring::Entry::new("ka", var).unwrap().delete_credential();
            }
        }

        #[test]
        fn failing_source_falls_through_to_lower_tiers() {
            let _guard = REG_SER.lock();
            let vendor = "failing-plan-vendor";
            register_token_source(Arc::new(FixedSource {
                vendors: vec![vendor.to_string()],
                token: String::new(),
                fail: true,
            }));
            // a failing source resolves to None (fall-through), not Err
            assert_eq!(resolve_passport_token(vendor), None);
            assert!(resolve_token(vendor).is_none());
        }

        #[test]
        fn later_registration_for_a_vendor_shadows_earlier() {
            let _guard = REG_SER.lock();
            let vendor = "shadowed-plan-vendor";
            register_token_source(Arc::new(FixedSource::serving(vendor, "first")));
            register_token_source(Arc::new(FixedSource::serving(vendor, "second")));
            assert_eq!(resolve_passport_token(vendor).as_deref(), Some("second"));
        }
    }

    #[test]
    fn passport_helpers_are_none_without_a_registry() {
        // holds under both feature sets: without the tier nothing serves;
        // with it, no source is registered for a unique vendor name
        assert!(!passport_serves("registry-absent-vendor-xyz"));
        assert_eq!(resolve_passport_token("registry-absent-vendor-xyz"), None);
    }

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn key_is_set_sees_env_and_rejects_blank() {
        // HOME is present in every test environment (see the note above);
        // a var set in the process counts as set
        if std::env::var("HOME").is_ok() {
            assert!(key_is_set("HOME"));
        }
        // a unique name absent from env and from the developer's dotenv
        assert!(!key_is_set("KA_TEST_KEY_ABSENT_XYZ_9183"));
        // blank specs are never set
        assert!(!key_is_set(""));
        assert!(!key_is_set("   "));
    }

    /// A fresh temp tree holding an env file at `rel`, removed by the caller.
    fn temp_env_file(tag: &str, rel: &str, body: &str) -> (PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!("ka-dotenv-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let path = base.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, body).unwrap();
        (base, path)
    }

    #[test]
    fn project_dotenv_loads_only_once_allowed_and_wins_over_user() {
        let (project, _) = temp_env_file(
            "project",
            ".env",
            "KA_TEST_DOTENV_SHARED_XYZ=from-project\nKA_TEST_DOTENV_PROJECT_XYZ=project-only\n",
        );
        let (user, user_env) = temp_env_file(
            "user",
            ".config/ka/.env",
            "KA_TEST_DOTENV_SHARED_XYZ=from-user\nKA_TEST_DOTENV_USER_XYZ=user-only\n",
        );
        let home = user.to_str();

        // the fail-closed default: the project file is not even a candidate
        let denied = scan_dotenv_files(dotenv_candidates(false, home));
        assert_eq!(dotenv_candidates(false, home), vec![user_env.clone()]);
        assert_eq!(
            denied.get("KA_TEST_DOTENV_SHARED_XYZ").map(String::as_str),
            Some("from-user"),
            "the user file answers on its own"
        );
        assert_eq!(denied.get("KA_TEST_DOTENV_PROJECT_XYZ"), None);
        assert_eq!(
            denied.get("KA_TEST_DOTENV_USER_XYZ").map(String::as_str),
            Some("user-only")
        );

        // allowed: the project file leads, so its definition of a shared
        // key wins and the user file tops up the rest
        let candidates = dotenv_candidates(true, home);
        assert_eq!(candidates.first(), Some(&PathBuf::from(".env")));
        assert_eq!(candidates.get(1), Some(&user_env));
        let allowed = scan_dotenv_files(vec![project.join(".env"), user_env]);
        assert_eq!(
            allowed.get("KA_TEST_DOTENV_SHARED_XYZ").map(String::as_str),
            Some("from-project")
        );
        assert_eq!(
            allowed
                .get("KA_TEST_DOTENV_PROJECT_XYZ")
                .map(String::as_str),
            Some("project-only")
        );
        assert_eq!(
            allowed.get("KA_TEST_DOTENV_USER_XYZ").map(String::as_str),
            Some("user-only")
        );
        let _ = std::fs::remove_dir_all(&project);
        let _ = std::fs::remove_dir_all(&user);
    }

    #[test]
    fn allow_project_dotenv_flips_the_switch() {
        allow_project_dotenv();
        assert!(project_dotenv_allowed());
    }

    #[test]
    fn key_rings_split_dedupe_and_fall_back_to_the_plural_variable() {
        assert_eq!(split_key_ring("k1"), vec!["k1".to_string()]);
        assert_eq!(
            split_key_ring(" k1, k2 ,,k1,k3 "),
            vec!["k1".to_string(), "k2".to_string(), "k3".to_string()]
        );
        assert!(split_key_ring("").is_empty());
        assert!(split_key_ring(" , ").is_empty());
        // a fallback map standing in for the dotenv layer: the plural
        // variable's keys join the primary's, after it, without repeats
        let fb = map(&[
            ("KA_TEST_RING_API_KEY", "a, b"),
            ("KA_TEST_RING_API_KEYS", "b, c"),
        ]);
        assert_eq!(
            resolve_token_keys_with(&fb, "KA_TEST_RING_API_KEY"),
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
        // primary unset: the plural variable alone supplies the ring
        let fb = map(&[
            ("KA_TEST_RING_API_KEY", ""),
            ("KA_TEST_RING_API_KEYS", "c, d"),
        ]);
        assert_eq!(
            resolve_token_keys_with(&fb, "KA_TEST_RING_API_KEY"),
            vec!["c".to_string(), "d".to_string()]
        );
        // nothing anywhere: no ring
        assert!(resolve_token_keys_with(&HashMap::new(), "KA_TEST_RING_NONE_XYZ").is_empty());
        // a spec that is not a `*_KEY` variable has no plural fallback
        let fb = map(&[("KA_TEST_RING_TOKEN", "a"), ("KA_TEST_RING_TOKENS", "z")]);
        assert_eq!(
            resolve_token_keys_with(&fb, "KA_TEST_RING_TOKEN"),
            vec!["a".to_string()]
        );
    }

    #[test]
    fn key_ring_rotates_round_robin() {
        // a unique spec keeps this test independent of the cursor state
        // other tests leave behind
        let spec = "KA_TEST_RING_ROTATE_XYZ_7731";
        let ring = || vec!["a".to_string(), "b".into(), "c".to_string()];
        let starts: Vec<String> = (0..4)
            .map(|_| rotate_ring(ring(), ring_cursor(spec)).remove(0))
            .collect();
        assert_eq!(starts, vec!["a", "b", "c", "a"]);
        // the cursor wraps instead of overflowing
        assert_eq!(
            rotate_ring(vec!["a".into(), "b".into()], usize::MAX),
            vec!["b".to_string(), "a".to_string()]
        );
        // one key (or none): nothing to rotate
        assert_eq!(
            rotate_ring(vec!["only".into()], 7),
            vec!["only".to_string()]
        );
        assert!(rotate_ring(Vec::new(), 3).is_empty());
    }
    #[test]
    fn dotenv_lines_parse() {
        assert_eq!(parse_env_line("A=1"), Some(("A".into(), "1".into())));
        assert_eq!(
            parse_env_line(" B = \"two\" "),
            Some(("B".into(), "two".into()))
        );
        assert_eq!(parse_env_line("# comment"), None);
        assert_eq!(parse_env_line("noequals"), None);
        assert_eq!(parse_env_line("=value"), None);
        assert_eq!(
            parse_env_line("export OPENAI_API_KEY=sk-x"),
            Some(("OPENAI_API_KEY".into(), "sk-x".into()))
        );
    }

    #[test]
    fn process_env_beats_fallback_map() {
        // HOME is present in every test environment; the fallback map must
        // lose to the real variable without us mutating the environment
        // (set_var is unsafe in edition 2024).
        let fb = map(&[("HOME", "from-file")]);
        let resolved = resolve_token_with(&fb, "HOME");
        let real = std::env::var("HOME").ok();
        if real.is_some() {
            assert_eq!(resolved, real);
        } else {
            assert_eq!(resolved.as_deref(), Some("from-file"));
        }
    }

    #[test]
    fn fallback_map_used_when_env_missing() {
        let fb = map(&[("KA_TEST_TOK_FILE_XYZ", "from-file")]);
        assert_eq!(
            resolve_token_with(&fb, "KA_TEST_TOK_FILE_XYZ").as_deref(),
            Some("from-file")
        );
    }

    #[test]
    fn missing_is_none() {
        assert!(resolve_token_with(&HashMap::new(), "KA_TEST_TOK_NONE_XYZ").is_none());
        assert!(resolve_token_with(&HashMap::new(), "").is_none());
    }

    #[test]
    fn command_spec_runs() {
        assert_eq!(
            resolve_token_with(&HashMap::new(), "!echo ka-test-token").unwrap(),
            "ka-test-token"
        );
    }

    /// Skip guard for machines without a working keyring backend.
    fn seed_keyring(var: &str, secret: &str) -> bool {
        let Ok(entry) = keyring::Entry::new("ka", var) else {
            return false;
        };
        entry.set_password(secret).is_ok()
    }

    #[test]
    fn keyring_entry_resolves_as_last_layer() {
        let var = "KA_TEST_KEYRING_XYZ_1";
        if !seed_keyring(var, "from-keyring") {
            eprintln!("no usable keyring backend; skipping");
            return;
        }
        // no env, empty map → the keyring answers
        assert_eq!(
            resolve_token_with(&HashMap::new(), var).as_deref(),
            Some("from-keyring")
        );
        assert!(key_is_set(var));
        let _ = keyring::Entry::new("ka", var).unwrap().delete_credential();
    }

    #[test]
    fn fallback_map_beats_keyring() {
        let var = "KA_TEST_KEYRING_XYZ_2";
        if !seed_keyring(var, "from-keyring") {
            eprintln!("no usable keyring backend; skipping");
            return;
        }
        let fb = map(&[(var, "from-map")]);
        assert_eq!(
            resolve_token_with(&fb, var).as_deref(),
            Some("from-map"),
            "dotenv layer must shadow the keyring"
        );
        let _ = keyring::Entry::new("ka", var).unwrap().delete_credential();
    }

    #[test]
    fn keyring_absence_is_transparent() {
        // a variable with no env, no map and no entry stays unset and
        // unresolved even though the keyring layer is consulted
        assert!(!key_is_set("KA_TEST_KEYRING_ABSENT_XYZ_3"));
        assert!(resolve_token_with(&HashMap::new(), "KA_TEST_KEYRING_ABSENT_XYZ_3").is_none());
    }

    #[test]
    fn command_spec_failure_is_none() {
        assert!(
            resolve_token_with(&HashMap::new(), "!definitely-not-a-real-command-xyz").is_none()
        );
    }
}
