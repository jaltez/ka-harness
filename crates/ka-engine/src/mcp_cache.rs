//! On-disk MCP tool-schema cache: the tool list a server advertised
//! last time, keyed by a SHA-256 of the server's config. On startup a
//! cache hit registers the hands immediately — a slow (or temporarily
//! dead) server never blocks the session start or shifts the tool
//! list between runs (provider prompt-cache stability) — while a
//! background handshake verifies the list and swaps it only on a real
//! change. Fail-closed frame: the cached list only advertises tools;
//! every call still goes through the live gate, and an unverifiable
//! entry is a cache miss, never a guess.
//!
//! The cache lives under the user's state dir only: with neither
//! `XDG_STATE_HOME` nor `HOME` set the disk cache is disabled — never a
//! world-shared temp file, where anyone could plant the tool list ka
//! registers at startup. Writes are atomic and `0600`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::mcp::{McpServerConfig, McpTool};

/// One cached server: the config digest it was listed under + the tools.
#[derive(serde::Serialize, serde::Deserialize)]
struct Entry {
    config_sha256: String,
    tools: Vec<McpTool>,
}

/// The whole cache file: server name → entry.
#[derive(serde::Serialize, serde::Deserialize, Default)]
struct Cache {
    servers: BTreeMap<String, Entry>,
}

/// Where the cache lives: `$XDG_STATE_HOME/ka/mcp-tools.json` (fallback
/// `~/.local/state/ka/…`), or `None` — disk cache disabled — when
/// neither is set. A test build has no cache unless
/// [`test_support::cache_guard`] redirects one.
fn cache_file() -> Option<PathBuf> {
    #[cfg(any(test, feature = "test-util"))]
    {
        test_support::current_file()
    }
    #[cfg(not(any(test, feature = "test-util")))]
    {
        state_base(std::env::var_os("XDG_STATE_HOME"), std::env::var_os("HOME"))
            .map(|base| base.join("ka").join("mcp-tools.json"))
    }
}

/// The state base: `$XDG_STATE_HOME`, else `$HOME/.local/state`, else
/// `None` — no temp-dir last resort.
#[cfg_attr(not(test), allow(dead_code))]
fn state_base(
    xdg_state: Option<std::ffi::OsString>,
    home: Option<std::ffi::OsString>,
) -> Option<PathBuf> {
    xdg_state
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            home.filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".local/state"))
        })
}

/// Stable SHA-256 of a server's launch config: any change to command,
/// args, env, url, or headers is a different server, and the cached
/// list must not be trusted across it. Cryptographic on purpose — the
/// old `DefaultHasher` is neither stable across Rust releases nor
/// collision-resistant, and a forged cache entry must not pass for a
/// hit. serde_json's map ordering is sorted, so the canonical string is
/// deterministic.
pub fn config_sha256(cfg: &McpServerConfig) -> String {
    let Ok(value) = serde_json::to_value(cfg) else {
        return String::new();
    };
    let Ok(canonical) = serde_json::to_string(&value) else {
        return String::new();
    };
    crate::mcp_pins::sha256_hex(canonical.as_bytes())
}

/// The cached tool list for `cfg`, when one exists under the exact
/// same config digest. Corrupt files and digest mismatches are misses.
pub fn load_tools(cfg: &McpServerConfig) -> Option<Vec<McpTool>> {
    let text = std::fs::read_to_string(cache_file()?).ok()?;
    let cache: Cache = serde_json::from_str(&text).ok()?;
    let entry = cache.servers.get(&cfg.name)?;
    (entry.config_sha256 == config_sha256(cfg) && !entry.tools.is_empty()).then(|| {
        let mut tools = entry.tools.clone();
        // Caches written before wire names were sanitized carry dotted
        // `server.tool` names; re-derive so they never reach the wire.
        for t in &mut tools {
            t.name = crate::mcp::wire_name(&cfg.name, &t.raw_name);
        }
        tools
    })
}

/// Remember `tools` under `cfg`'s digest — best-effort, read-modify-write
/// so sibling servers keep their entries. A failed write is a cache
/// miss next time, nothing more.
pub fn store_tools(cfg: &McpServerConfig, tools: &[McpTool]) {
    let Some(file) = cache_file() else {
        return;
    };
    let mut cache = std::fs::read_to_string(&file)
        .ok()
        .and_then(|t| serde_json::from_str::<Cache>(&t).ok())
        .unwrap_or_default();
    cache.servers.insert(
        cfg.name.clone(),
        Entry {
            config_sha256: config_sha256(cfg),
            tools: tools.to_vec(),
        },
    );
    if let Ok(text) = serde_json::to_string(&cache) {
        crate::trust::write_private(&file, text.as_bytes());
    }
}

/// Test-only redirection of the cache path (the trust-store idiom:
/// no env mutation, process-global, serialized).
#[cfg(any(test, feature = "test-util"))]
pub mod test_support {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::path::PathBuf;

    static CACHE_FILE: parking_lot::Mutex<Option<PathBuf>> = parking_lot::Mutex::new(None);

    static FILE_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

    pub fn current_file() -> Option<PathBuf> {
        CACHE_FILE.lock().clone()
    }

    /// Redirect the cache to a fresh temp file until the guard drops —
    /// usable across `.await` points; serialized process-globally.
    pub fn cache_guard() -> CacheGuard {
        let lock = FILE_LOCK.lock();
        let dir = std::env::temp_dir().join(format!(
            "ka-mcpcache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        *CACHE_FILE.lock() = Some(dir.join("mcp-tools.json"));
        CacheGuard {
            dir: Some(dir),
            _lock: Some(lock),
        }
    }

    /// Hold the cache lock with NO redirect: the disk cache is disabled
    /// for the guard's lifetime, whatever sibling tests redirect.
    pub fn no_cache() -> CacheGuard {
        let lock = FILE_LOCK.lock();
        *CACHE_FILE.lock() = None;
        CacheGuard {
            dir: None,
            _lock: Some(lock),
        }
    }

    pub struct CacheGuard {
        dir: Option<PathBuf>,
        _lock: Option<parking_lot::MutexGuard<'static, ()>>,
    }

    impl Drop for CacheGuard {
        fn drop(&mut self) {
            *CACHE_FILE.lock() = None;
            if let Some(dir) = self.dir.take() {
                let _ = std::fs::remove_dir_all(dir);
            }
            drop(self._lock.take());
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn cfg(name: &str, command: &str) -> McpServerConfig {
        McpServerConfig {
            name: name.into(),
            command: Some(command.into()),
            args: vec!["--stdio".into()],
            env: std::collections::HashMap::new(),
            url: None,
            headers: Vec::new(),
            enabled_tools: Vec::new(),
            disabled_tools: Vec::new(),
            approval: None,
            tool_timeout_secs: None,
            output_limit: None,
            oauth: None,
            oauth_client_id: None,
            oauth_scopes: Vec::new(),
            bearer_token_env: None,
            headers_helper: None,
            protocol_mode: None,
            pin_sha256: None,
        }
    }

    fn tool(name: &str) -> McpTool {
        McpTool {
            name: format!("demo__{name}"),
            raw_name: name.into(),
            description: "a tool".into(),
            schema: serde_json::json!({"type": "object"}),
            read_only_hint: false,
            annotations: serde_json::Value::Null,
        }
    }

    #[test]
    fn roundtrip_hits_and_config_changes_miss() {
        let _g = test_support::cache_guard();
        let c = cfg("demo", "server-bin");
        store_tools(&c, &[tool("fetch"), tool("probe")]);
        let back = load_tools(&c).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].name, "demo__fetch");
        // any config change is a miss: different args → different digest
        let mut changed = cfg("demo", "server-bin");
        changed.args.push("--verbose".into());
        assert!(load_tools(&changed).is_none());
        // a different server name is a miss
        assert!(load_tools(&cfg("other", "server-bin")).is_none());
    }

    #[test]
    fn legacy_dotted_names_are_rederived_on_load() {
        let _g = test_support::cache_guard();
        let c = cfg("demo", "server-bin");
        let mut legacy = tool("fetch");
        legacy.name = "demo.fetch".into(); // written before wire-name sanitization
        store_tools(&c, &[legacy]);
        let back = load_tools(&c).unwrap();
        assert_eq!(back[0].name, "demo__fetch");
        assert_eq!(back[0].raw_name, "fetch");
    }

    #[test]
    fn corrupt_file_is_a_miss_not_an_error() {
        let _g = test_support::cache_guard();
        std::fs::write(cache_file().unwrap(), "{not json").unwrap();
        assert!(load_tools(&cfg("demo", "server-bin")).is_none());
    }

    #[test]
    fn store_keeps_sibling_entries() {
        let _g = test_support::cache_guard();
        store_tools(&cfg("a", "bin-a"), &[tool("fa")]);
        store_tools(&cfg("b", "bin-b"), &[tool("fb")]);
        assert_eq!(load_tools(&cfg("a", "bin-a")).unwrap().len(), 1);
        assert_eq!(load_tools(&cfg("b", "bin-b")).unwrap().len(), 1);
    }

    /// WP-11: the config key is a real SHA-256 — stable across runs,
    /// 64 hex chars, and nothing like the process-random
    /// `DefaultHasher` output it replaces.
    #[test]
    fn config_key_is_sha256() {
        let digest = config_sha256(&cfg("demo", "server-bin"));
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
        // deterministic for the same config, distinct for another
        assert_eq!(digest, config_sha256(&cfg("demo", "server-bin")));
        assert_ne!(digest, config_sha256(&cfg("demo", "other-bin")));
        // a pre-pinning cache file (u64 `hash`) is a miss, not a hit
        let _g = test_support::cache_guard();
        std::fs::write(
            cache_file().unwrap(),
            r#"{"servers":{"demo":{"hash":1234,"tools":[]}}}"#,
        )
        .unwrap();
        assert!(load_tools(&cfg("demo", "server-bin")).is_none());
    }

    /// WP-11: no state dir, no disk cache — and never `/tmp`.
    #[test]
    fn without_a_state_dir_the_cache_is_disabled_not_world_shared() {
        assert_eq!(state_base(None, None), None);
        assert_eq!(
            state_base(None, Some("/home/u".into())),
            Some(PathBuf::from("/home/u/.local/state"))
        );
        assert_eq!(
            state_base(Some(String::new().into()), Some("/home/u".into())),
            Some(PathBuf::from("/home/u/.local/state")),
            "an empty XDG_STATE_HOME is unset"
        );
        assert_eq!(
            state_base(Some("/state".into()), None),
            Some(PathBuf::from("/state"))
        );
        let _lock = test_support::no_cache();
        let c = cfg("demo", "server-bin");
        store_tools(&c, &[tool("fetch")]);
        assert!(cache_file().is_none());
        assert!(load_tools(&c).is_none(), "nothing was written anywhere");
    }

    /// WP-11: the cache is written atomically as a `0600` file.
    #[cfg(unix)]
    #[test]
    fn cache_file_is_0600() {
        use std::os::unix::fs::PermissionsExt;
        let _g = test_support::cache_guard();
        store_tools(&cfg("demo", "server-bin"), &[tool("fetch")]);
        let file = cache_file().unwrap();
        assert_eq!(
            std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        // no temp file is left behind
        let leftovers: Vec<_> = std::fs::read_dir(file.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with('.'))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }
}
