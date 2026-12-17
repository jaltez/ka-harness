//! `ka anonymize <session> [-o <out>] [--map <map.json>]`: deterministic
//! shareable redaction of a strand JSONL file.
//!
//! Every string value is transformed in place (record structure, ids, token
//! counts, tool names and timing are preserved) so the output remains a
//! structurally valid strand that `ka audit` accepts. Redaction is
//! deterministic: the same input produces the same tokens in encounter
//! order. Secrets, workspace/home paths, emails, non-loopback IPs, private
//! git remotes/URLs and custom domains are replaced with stable tokens
//! (`[REDACTED_SECRET_N]`, `/workspace/repo-1`, `/home/user-N`,
//! `user-N@example.invalid`, `192.0.2.N`, etc.). Common public domains
//! (`docs.rs`, `crates.io`, `rust-lang.org`, `github.com/rust-lang/...`)
//! are preserved. `--map FILE` writes the reversible token → original map.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::ExitCode;
use std::sync::LazyLock;

use ka_strand::Record;
use regex::Regex;
use serde_json::{Value, json};

/// Options for `ka anonymize`.
#[derive(Debug, Clone, Default)]
pub struct AnonymizeOpts {
    /// Session id prefix, name, or strand file path.
    pub session: String,
    /// Write the anonymized JSONL here instead of stdout.
    pub out: Option<std::path::PathBuf>,
    /// Write the reversible token → original mapping JSON here.
    pub map: Option<std::path::PathBuf>,
}

/// Result of anonymizing one strand.
#[derive(Debug, Clone)]
pub struct Anonymized {
    /// Structurally valid anonymized JSONL text.
    pub jsonl: String,
    /// Reversible mapping JSON (`{"version":1,"tokens":{token:original}}`).
    pub map: Value,
    /// Number of records emitted.
    pub records: usize,
}

const CAT_SECRET: usize = 0;
const CAT_HOME: usize = 1;
const CAT_EMAIL: usize = 2;
const CAT_IPV4: usize = 3;
const CAT_IPV6: usize = 4;
const CAT_URL: usize = 5;
const CAT_REMOTE: usize = 6;
const CAT_DOMAIN: usize = 7;
const CAT_COUNT: usize = 8;

fn compile_regex(pattern: &str) -> Regex {
    match Regex::new(pattern) {
        Ok(re) => re,
        Err(_) => unreachable!("built-in anonymize regex is valid"),
    }
}

static PRIVATE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_regex(r"(?s)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----")
});
static SECRET_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    [
        r"\bsk-ant-[A-Za-z0-9_-]{12,}",
        r"\bsk-[A-Za-z0-9_-]{12,}",
        r"\bgithub_pat_[A-Za-z0-9_]{16,}",
        r"\bghp_[A-Za-z0-9]{16,}",
        r"\bAKIA[0-9A-Z]{16}\b",
        r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b",
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}",
    ]
    .into_iter()
    .map(compile_regex)
    .collect()
});
static URL_CREDS_RE: LazyLock<Regex> = LazyLock::new(|| compile_regex(r"://[^:@/\s]+:[^@/\s]+@"));
static HOME_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_regex(r#"/(?:home|Users)/[^/\s"'`<>:]+|/root\b"#));
static EMAIL_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_regex(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"));
static IPV4_RE: LazyLock<Regex> = LazyLock::new(|| compile_regex(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"));
static IPV6_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_regex(r"(?i)\b(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}\b"));
static GIT_REMOTE_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_regex(r#"\bgit@([A-Za-z0-9.\-]+):([^\s/]+)/([^\s'",;)\]}]+)"#));
static URL_RE: LazyLock<Regex> = LazyLock::new(|| compile_regex(r#"https?://[^\s"'`<>;,)\]}]+"#));
static BARE_GITHUB_RE: LazyLock<Regex> =
    LazyLock::new(|| compile_regex(r"\bgithub\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)"));
static DOMAIN_RE: LazyLock<Regex> = LazyLock::new(|| {
    compile_regex(
        r"(?i)\b(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai|co|internal|local|lan|corp|example|test|app|cloud)\b",
    )
});

fn secret_token_in(text: &str) -> Option<&str> {
    let start = text.find("[REDACTED_SECRET_")?;
    let rest = &text[start..];
    let end = rest.find(']')? + 1;
    Some(&rest[..end])
}

fn public_host(host: &str) -> bool {
    matches!(
        host.to_ascii_lowercase().as_str(),
        "docs.rs"
            | "crates.io"
            | "static.crates.io"
            | "rust-lang.org"
            | "www.rust-lang.org"
            | "doc.rust-lang.org"
            | "play.rust-lang.org"
            | "github.com"
    )
}

fn public_owner(owner: &str) -> bool {
    matches!(
        owner.to_ascii_lowercase().as_str(),
        "rust-lang" | "rust-lang-nursery"
    )
}

fn host_of_url(url: &str) -> (String, String) {
    let rest = match url.find("://") {
        Some(i) => &url[i + 3..],
        None => url,
    };
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    let host = if hostport.starts_with('[') {
        hostport
            .split(']')
            .next()
            .map(|s| format!("{s}]"))
            .unwrap_or_else(|| hostport.to_string())
    } else {
        hostport.split(':').next().unwrap_or(hostport).to_string()
    };
    (host, rest[end..].to_string())
}

fn is_ipv4_loopback(s: &str) -> bool {
    s.split('.').next() == Some("127")
}

fn valid_ipv4(s: &str) -> bool {
    let parts: Vec<&str> = s.split('.').collect();
    parts.len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.len() <= 3 && p.parse::<u16>().is_ok_and(|n| n <= 255))
}

fn looks_like_time(s: &str) -> bool {
    s.chars().all(|c| c.is_ascii_digit() || c == ':') && s.matches(':').count() == 2
}

/// Deterministic redactor with a reversible token table.
pub struct Anonymizer {
    workspace_root: Option<String>,
    counters: [usize; CAT_COUNT],
    seen: HashMap<(usize, String), String>,
    tokens: BTreeMap<String, String>,
}

impl Anonymizer {
    /// Build an anonymizer aware of the strand's workspace root.
    pub fn new(workspace_root: Option<&str>) -> Self {
        let root = workspace_root
            .map(|s| s.trim_end_matches(['/', '\\']))
            .filter(|s| !s.is_empty() && *s != "/")
            .map(str::to_string);
        Self {
            workspace_root: root,
            counters: [0; CAT_COUNT],
            seen: HashMap::new(),
            tokens: BTreeMap::new(),
        }
    }

    /// The reversible token → original mapping.
    pub fn mapping(&self) -> Value {
        json!({
            "version": 1,
            "tokens": &self.tokens,
        })
    }

    fn replace_regex<A, M>(
        &mut self,
        text: &str,
        re: &Regex,
        cat: usize,
        accept: A,
        make: M,
    ) -> String
    where
        A: Fn(&str) -> bool,
        M: Fn(&str, usize) -> String,
    {
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        let mut changed = false;
        for m in re.find_iter(text) {
            let orig = m.as_str();
            if !accept(orig) || self.tokens.contains_key(orig) {
                continue;
            }
            let key = (cat, orig.to_string());
            let token = if let Some(t) = self.seen.get(&key) {
                t.clone()
            } else {
                self.counters[cat] += 1;
                let n = self.counters[cat];
                let t = make(orig, n);
                self.seen.insert(key, t.clone());
                self.tokens.insert(t.clone(), orig.to_string());
                t
            };
            out.push_str(&text[last..m.start()]);
            out.push_str(&token);
            last = m.end();
            changed = true;
        }
        if !changed {
            return text.to_string();
        }
        out.push_str(&text[last..]);
        out
    }

    /// Anonymize one arbitrary string value.
    pub fn anonymize_text(&mut self, input: &str) -> String {
        let mut out = input.to_string();

        // 1. Secrets (private keys, provider keys, JWT, bearer, URL creds).
        out = self.replace_regex(
            &out,
            &PRIVATE_KEY_RE,
            CAT_SECRET,
            |_| true,
            |_, n| format!("[REDACTED_SECRET_{n}]"),
        );
        for re in SECRET_PATTERNS.iter() {
            out = self.replace_regex(
                &out,
                re,
                CAT_SECRET,
                |_| true,
                |_, n| format!("[REDACTED_SECRET_{n}]"),
            );
        }
        out = self.replace_regex(
            &out,
            &URL_CREDS_RE,
            CAT_SECRET,
            |_| true,
            |_, n| format!("://[REDACTED_SECRET_{n}]@"),
        );

        // 2. Workspace root first, then remaining home prefixes.
        if let Some(root) = self.workspace_root.clone() {
            if out.contains(&root) {
                let token = "/workspace/repo-1".to_string();
                self.tokens
                    .entry(token.clone())
                    .or_insert_with(|| root.clone());
                out = out.replace(&root, &token);
            }
        }
        out = self.replace_regex(
            &out,
            &HOME_RE,
            CAT_HOME,
            |orig| !orig.starts_with("/home/user-"),
            |_, n| format!("/home/user-{n}"),
        );

        // 3. Git remotes (preserve public rust-lang orgs). This must run
        // before the email pass so `git@github.com:owner/repo` is not
        // mistaken for an email address.
        out = self.replace_regex(
            &out,
            &GIT_REMOTE_RE,
            CAT_REMOTE,
            |orig| {
                let caps = GIT_REMOTE_RE.captures(orig);
                match caps {
                    Some(c) => {
                        let host = c.get(1).map(|m| m.as_str()).unwrap_or("");
                        let owner = c.get(2).map(|m| m.as_str()).unwrap_or("");
                        !(host.eq_ignore_ascii_case("github.com") && public_owner(owner))
                    }
                    None => false,
                }
            },
            |_, n| format!("git@git-host-{n}.invalid:org-{n}/repo-{n}.git"),
        );

        // 4. URLs (preserve common public domains; redact private hosts).
        out = self.replace_regex(
            &out,
            &URL_RE,
            CAT_URL,
            |orig| {
                let (host, rest) = host_of_url(orig);
                let lower = host.to_ascii_lowercase();
                if lower.ends_with(".invalid") || lower == "example.invalid" {
                    return false;
                }
                if lower == "github.com" {
                    let owner = rest.trim_start_matches('/').split('/').next().unwrap_or("");
                    return !public_owner(owner);
                }
                !public_host(&lower)
            },
            |orig, n| {
                let (host, rest) = host_of_url(orig);
                let secret = secret_token_in(orig);
                if host.eq_ignore_ascii_case("github.com") {
                    match secret {
                        Some(sec) => format!("https://{sec}@github.com/org-{n}/repo-{n}"),
                        None => format!("https://github.com/org-{n}/repo-{n}"),
                    }
                } else {
                    let _ = rest;
                    match secret {
                        Some(sec) => format!("https://{sec}@example.invalid/url-{n}"),
                        None => format!("https://example.invalid/url-{n}"),
                    }
                }
            },
        );

        // 5. Bare github.com/owner/repo paths (preserve rust-lang).
        out = self.replace_regex(
            &out,
            &BARE_GITHUB_RE,
            CAT_URL,
            |orig| match BARE_GITHUB_RE.captures(orig) {
                Some(c) => !public_owner(c.get(1).map(|m| m.as_str()).unwrap_or("")),
                None => false,
            },
            |_, n| format!("github.com/org-{n}/repo-{n}"),
        );

        // 6. Emails → user-N@example.invalid.
        out = self.replace_regex(
            &out,
            &EMAIL_RE,
            CAT_EMAIL,
            |orig| !orig.ends_with(".invalid"),
            |_, n| format!("user-{n}@example.invalid"),
        );

        // 7. Non-loopback IPs → TEST-NET / documentation prefixes.
        out = self.replace_regex(
            &out,
            &IPV4_RE,
            CAT_IPV4,
            |orig| valid_ipv4(orig) && !is_ipv4_loopback(orig) && !orig.starts_with("192.0.2."),
            |_, n| format!("192.0.2.{n}"),
        );
        out = self.replace_regex(
            &out,
            &IPV6_RE,
            CAT_IPV6,
            |orig| {
                let lower = orig.to_ascii_lowercase();
                lower != "::1" && !lower.starts_with("2001:db8:") && !looks_like_time(orig)
            },
            |_, n| format!("2001:db8::{n}"),
        );

        // 8. Bare custom domains (public doc/crate domains stay).
        out = self.replace_regex(
            &out,
            &DOMAIN_RE,
            CAT_DOMAIN,
            |orig| {
                let lower = orig.to_ascii_lowercase();
                !public_host(&lower) && !lower.ends_with(".invalid") && !lower.ends_with(".example")
            },
            |_, n| format!("domain-{n}.invalid"),
        );

        // Safety net: reuse the engine's one-way secret redactor for any
        // env-backed secret values not covered by the numbered patterns.
        ka_engine::hands::secrets::redact(&out)
    }

    fn anonymize_value(&mut self, value: &mut Value) {
        match value {
            Value::String(s) => *s = self.anonymize_text(s),
            Value::Array(items) => {
                for item in items {
                    self.anonymize_value(item);
                }
            }
            Value::Object(map) => {
                for (_, v) in map.iter_mut() {
                    self.anonymize_value(v);
                }
            }
            _ => {}
        }
    }

    /// Anonymize one parsed strand record, preserving its structure.
    pub fn anonymize_record(&mut self, record: &Record) -> Result<Record, String> {
        let mut value =
            serde_json::to_value(record).map_err(|e| format!("serialize record: {e}"))?;
        self.anonymize_value(&mut value);
        serde_json::from_value(value)
            .map_err(|e| format!("anonymized record did not stay structurally valid: {e}"))
    }
}

/// Anonymize the records read from `path`. The output is validated by
/// re-parsing every line into a [`Record`] so `ka audit` accepts it.
pub fn anonymize_file(path: &Path) -> Result<Anonymized, String> {
    if !path.exists() {
        return Err(format!("strand not found: {}", path.display()));
    }
    let records = ka_strand::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if records.is_empty() {
        return Err(format!(
            "{}: not a strand file (empty or missing)",
            path.display()
        ));
    }
    let workspace_root = match records.first() {
        Some(Record::Header { cwd, .. }) if !cwd.is_empty() => Some(cwd.as_str()),
        Some(Record::Header { .. }) => None,
        _ => {
            return Err(format!(
                "{}: not a strand file (missing header record)",
                path.display()
            ));
        }
    };
    let mut anonymizer = Anonymizer::new(workspace_root);
    let mut lines = Vec::with_capacity(records.len());
    for record in &records {
        let redacted = anonymizer.anonymize_record(record)?;
        // Validate the serialized line parses back as a Record.
        let line = serde_json::to_string(&redacted)
            .map_err(|e| format!("serialize anonymized record: {e}"))?;
        let parsed: Record = serde_json::from_str(&line)
            .map_err(|e| format!("anonymized line failed validation: {e}"))?;
        let _ = parsed;
        lines.push(line);
    }
    let mut jsonl = lines.join("\n");
    jsonl.push('\n');
    Ok(Anonymized {
        jsonl,
        map: anonymizer.mapping(),
        records: lines.len(),
    })
}

/// Write `bytes` to `path` owner-only: `0600` on unix (whether or not
/// the file already exists with wider permissions), default elsewhere.
fn write_owner_only(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // mode() only applies to a fresh file: an existing wider file
        // keeps its mode, so pin it explicitly
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

/// Execute `ka anonymize`.
pub fn run(opts: AnonymizeOpts) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let path = crate::resolve_session_path(&cwd, &opts.session, false)?;
    let result = anonymize_file(&path)?;
    let _ = result.records;
    if let Some(map_path) = &opts.map {
        let text =
            serde_json::to_string_pretty(&result.map).map_err(|e| format!("serialize map: {e}"))?;
        // the reversal map holds every redacted secret in clear text;
        // it is owner-only regardless of umask (the anonymized output
        // itself is redacted and stays at default permissions)
        write_owner_only(map_path, format!("{text}\n").as_bytes())
            .map_err(|e| format!("{}: {e}", map_path.display()))?;
    }
    match &opts.out {
        Some(out) => {
            std::fs::write(out, &result.jsonl).map_err(|e| format!("{}: {e}", out.display()))?;
            println!("wrote {}", out.display());
            if let Some(map_path) = &opts.map {
                println!("wrote {}", map_path.display());
            }
        }
        None => {
            print!("{}", result.jsonl);
            if let Some(map_path) = &opts.map {
                eprintln!("wrote {}", map_path.display());
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// The reversal map holds every redacted secret in clear text; it
    /// must be owner-only (0600) whether freshly created or pre-existing
    /// with wider permissions.
    #[cfg(unix)]
    #[test]
    fn map_write_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("ka-anon-map-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // a pre-existing world-readable file must end up owner-only too
        // (mode pinned explicitly: the test must not depend on umask)
        let path = dir.join("map.json");
        std::fs::write(&path, b"{}").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_owner_only(&path, b"{\"tokens\":{}}").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "pre-existing map file must be owner-only (0600)"
        );
        // and a fresh one is created owner-only whatever the umask
        let fresh = dir.join("fresh.json");
        write_owner_only(&fresh, b"{}").unwrap();
        let mode = std::fs::metadata(&fresh).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "fresh map file must be owner-only (0600)");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn anonymize_strings_is_deterministic_and_reversible() {
        let input = "root /home/alice/proj and /home/alice/.config, \
                     email alice@corp.example, ip 10.4.5.6 loop 127.0.0.1, \
                     key sk-supersecret-1234567890, \
                     remote git@github.com:acme/secret.git, \
                     url https://internal.acme-corp.example/dash, \
                     public https://github.com/rust-lang/rust and https://docs.rs/serde";
        let mut a = Anonymizer::new(Some("/home/alice/proj"));
        let first = a.anonymize_text(input);
        let mut b = Anonymizer::new(Some("/home/alice/proj"));
        let second = b.anonymize_text(input);
        assert_eq!(first, second, "deterministic output");
        assert_eq!(a.mapping(), b.mapping(), "deterministic mapping");

        assert!(first.contains("/workspace/repo-1"), "{first}");
        assert!(first.contains("/home/user-1/.config"), "{first}");
        assert!(!first.contains("alice@corp.example"), "{first}");
        assert!(first.contains("user-1@example.invalid"), "{first}");
        assert!(first.contains("192.0.2.1"), "{first}");
        assert!(first.contains("127.0.0.1"), "loopback kept: {first}");
        assert!(!first.contains("sk-supersecret"), "{first}");
        assert!(first.contains("[REDACTED_SECRET_"), "{first}");
        assert!(!first.contains("acme/secret"), "{first}");
        assert!(!first.contains("internal.acme-corp.example"), "{first}");
        assert!(
            first.contains("https://github.com/rust-lang/rust"),
            "{first}"
        );
        assert!(first.contains("https://docs.rs/serde"), "{first}");

        let mapping = a.mapping();
        let tokens = mapping["tokens"].as_object().unwrap();
        assert!(
            tokens
                .values()
                .any(|v| v.as_str() == Some("sk-supersecret-1234567890")),
            "secret original recoverable: {mapping}"
        );
    }

    #[test]
    fn ipv6_redaction_preserves_loopback() {
        let mut a = Anonymizer::new(None);
        let out = a.anonymize_text("v6 2001:4860:4860::8888 and ::1");
        assert!(out.contains("2001:db8::1"), "{out}");
        assert!(!out.contains("2001:4860"), "{out}");
        assert!(out.contains("::1"), "loopback kept: {out}");
    }
}
