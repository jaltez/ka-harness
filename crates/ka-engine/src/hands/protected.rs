//! Protected paths: file writes that always prompt, even in free mode
//! (the claude-code protected-paths idea). An injected prompt that
//! talks the model into editing `.git/hooks/pre-commit`,
//! `~/.bashrc`, or ka's own config must survive a human's eyes —
//! permission rules and modes do not lift this, only the ask's
//! "allow" does.
//!
//! Bash redirection gets the same treatment at the token level
//! ([`redirect_protected`]): `echo evil > ~/.bashrc` is a hardstop.

use std::path::{Component, Path, PathBuf};

/// Lexically normalize `..`/`.` without touching the filesystem (the
/// target may not exist yet; `canonicalize` would miss new files).
pub(crate) fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// One path component queued for resolution (owned: a symlink target is
/// spliced into the queue).
enum Part {
    Root,
    Prefix(std::ffi::OsString),
    Parent,
    Name(std::ffi::OsString),
}

/// Canonicalize `path` component by component: expand every symlink —
/// including a *dangling* one, whose target may not exist yet — and
/// apply `..` to the resolved prefix, never lexically across a link.
/// `realpath -m` semantics with a reader that cannot be fooled by a
/// link the write would follow (a link into `~/.ssh` or `.git/hooks`
/// must stay protected whether or not its target exists).
pub(crate) fn canonicalize_deepest(path: &Path) -> PathBuf {
    canonicalize_walk(path).0
}

/// Same component-by-component symlink resolution as [`canonicalize_deepest`],
/// additionally reporting whether any symlink dereference or the final path
/// traversed a sensitive `/proc` entry (e.g. `/proc/self/fd/3` before the fd
/// symlink dereferences to its underlying file).
fn canonicalize_walk(path: &Path) -> (PathBuf, bool) {
    /// Same ceiling as Linux's `ELOOP`; past it we stop following and
    /// keep the literal remainder (a cycle cannot be resolved).
    const MAX_SYMLINK_HOPS: u32 = 40;
    fn push(todo: &mut Vec<Part>, p: &Path) {
        for comp in p.components() {
            match comp {
                Component::RootDir => todo.push(Part::Root),
                Component::CurDir => {}
                Component::ParentDir => todo.push(Part::Parent),
                Component::Prefix(pr) => todo.push(Part::Prefix(pr.as_os_str().to_os_string())),
                Component::Normal(name) => todo.push(Part::Name(name.to_os_string())),
            }
        }
    }
    let mut todo: Vec<Part> = Vec::new();
    push(&mut todo, path);
    todo.reverse();
    let mut out = PathBuf::new();
    let mut hops = 0u32;
    let mut hit_sensitive_proc = false;
    while let Some(part) = todo.pop() {
        match part {
            Part::Root => out.push(std::path::MAIN_SEPARATOR.to_string()),
            Part::Prefix(prefix) => out.push(prefix),
            Part::Parent => {
                out.pop();
            }
            Part::Name(name) => {
                out.push(&name);
                let is_link = std::fs::symlink_metadata(&out)
                    .map(|meta| meta.file_type().is_symlink())
                    .unwrap_or(false);
                if !is_link || hops >= MAX_SYMLINK_HOPS {
                    continue;
                }
                if is_sensitive_proc_path(&norm_lower(&out)) {
                    hit_sensitive_proc = true;
                }
                let Ok(target) = std::fs::read_link(&out) else {
                    continue;
                };
                hops += 1;
                out.pop();
                if target.is_absolute() {
                    out = PathBuf::new();
                }
                let mut spliced: Vec<Part> = Vec::new();
                push(&mut spliced, &target);
                for part in spliced.into_iter().rev() {
                    todo.push(part);
                }
            }
        }
    }
    if is_sensitive_proc_path(&norm_lower(&out)) {
        hit_sensitive_proc = true;
    }
    (out, hit_sensitive_proc)
}

/// True iff `lower` (already normalized with `/` separators and ASCII
/// lowercased) targets a sensitive Linux `/proc` process inspection entry:
/// `/proc/self/{environ,cmdline,maps,mem,fd,fd/*}`, the numeric-PID and
/// `thread-self` / `task/<tid>` equivalents, `/proc/{self,<pid>}` itself
/// (which a directory search like `grep` would traverse into `environ`),
/// or bare `/proc` — the walker root every one of those entries sits
/// under (a directory search traverses all of them).
fn is_sensitive_proc_path(lower: &str) -> bool {
    if lower == "/proc" {
        return true;
    }
    let Some(rest) = lower.strip_prefix("/proc/") else {
        return false;
    };
    let mut parts = rest.split('/').filter(|s| !s.is_empty());
    let Some(scope) = parts.next() else {
        // `/proc/` trailing-separator form: still the bare root.
        return true;
    };
    let is_proc_scope = scope == "self"
        || scope == "thread-self"
        || (!scope.is_empty() && scope.bytes().all(|b| b.is_ascii_digit()));
    if !is_proc_scope {
        return false;
    }
    let Some(mut leaf) = parts.next() else {
        // Exact `/proc/self` or `/proc/<pid>` directory (grep/glob would walk environ).
        return true;
    };
    if leaf == "task" {
        let Some(tid) = parts.next() else {
            return true;
        };
        if tid.is_empty() || !tid.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let Some(next) = parts.next() else {
            return true;
        };
        leaf = next;
    }
    match leaf {
        "environ" | "cmdline" | "maps" | "mem" => parts.next().is_none(),
        "fd" => true,
        _ => false,
    }
}

fn norm_lower(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase()
}

fn path_eq_ci(a: &Path, b: &Path) -> bool {
    norm_lower(a) == norm_lower(b)
}

fn path_starts_with_dir_ci(path: &Path, dir: &Path) -> bool {
    let p = norm_lower(path);
    let d = norm_lower(dir);
    let d = d.trim_end_matches('/');
    if d.is_empty() {
        return false;
    }
    p == d || p.strip_prefix(d).is_some_and(|rest| rest.starts_with('/'))
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(|v| canonicalize_deepest(&PathBuf::from(v)))
}

/// `$HOME`, then `USERPROFILE` on Windows (PowerShell and cmd set no
/// `HOME`): the home every `~` and user-path rule resolves against.
fn home_var() -> Result<String, std::env::VarError> {
    std::env::var("HOME").or_else(|_| {
        if cfg!(windows) {
            std::env::var("USERPROFILE")
        } else {
            Err(std::env::VarError::NotPresent)
        }
    })
}

/// Why a write to `raw` (as passed to edit/write, resolved against
/// `cwd`) is protected. `None` = ordinary path.
pub fn reason(cwd: &Path, raw: &str) -> Option<&'static str> {
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        home_var()
            .map(|h| Path::new(&h).join(rest))
            .unwrap_or_else(|_| PathBuf::from(raw))
    } else {
        PathBuf::from(raw)
    };
    let abs = if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    };
    let path = canonicalize_deepest(&abs);
    let canon_cwd = canonicalize_deepest(cwd);
    let home = home_var()
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| canonicalize_deepest(&PathBuf::from(h)))
        .unwrap_or_default();

    let rel_lower = path
        .strip_prefix(&canon_cwd)
        .map(norm_lower)
        .unwrap_or_else(|_| norm_lower(&path));
    let full_lower = norm_lower(&path);

    // git internals: hooks execute code, config rewrites remotes, the
    // info/ attributes and exclude files can define filters, and a
    // worktree extension config overrides the main one
    if rel_lower.starts_with(".git/hooks/")
        || rel_lower == ".git/hooks"
        || rel_lower == ".git/config"
        || rel_lower.starts_with(".git/modules/")
        || rel_lower.starts_with(".git/info/")
        || rel_lower == ".git/config.worktree"
        || rel_lower == ".git/attributes"
        || full_lower.contains("/.git/hooks/")
        || full_lower.ends_with("/.git/hooks")
        || full_lower.ends_with("/.git/config")
        || full_lower.contains("/.git/modules/")
        || full_lower.contains("/.git/info/")
        || full_lower.ends_with("/.git/config.worktree")
        || full_lower.ends_with("/.git/attributes")
    {
        return Some("git internals (.git/hooks/.git/config) can execute code or rewrite remotes");
    }
    // CI workflows execute arbitrary code on push/PR
    if rel_lower.starts_with(".github/workflows/")
        || rel_lower == ".github/workflows"
        || full_lower.contains("/.github/workflows/")
        || full_lower.ends_with("/.github/workflows")
    {
        return Some("GitHub Actions workflow files can execute arbitrary code");
    }
    // SSH & GPG & cloud credentials
    if !home.as_os_str().is_empty() {
        if path_starts_with_dir_ci(&path, &home.join(".ssh")) {
            return Some("SSH keys and configuration");
        }
        if path_starts_with_dir_ci(&path, &home.join(".gnupg")) {
            return Some("GPG keys and configuration");
        }
        if path_starts_with_dir_ci(&path, &home.join(".aws")) {
            return Some("AWS credentials and configuration");
        }
        // autostart entries run at login; ~/.local/bin is on PATH; the
        // container and Kubernetes client configs name credential helpers
        for (dir, why) in [
            (".config/autostart", "autostart entries (run code at login)"),
            (".local/bin", "executables on the user's PATH"),
            (".kube", "Kubernetes credentials"),
            (".docker", "Docker registry credentials"),
        ] {
            if under_home_store(&path, &home, &[dir]) {
                return Some(why);
            }
        }
        // PyPI password
        if path_eq_ci(&path, &home.join(".pypirc")) {
            return Some("PyPI credentials");
        }
        // cargo registry token (`~/.cargo/credentials`, `credentials.toml`)
        let under_cargo = path
            .parent()
            .is_some_and(|parent| under_home_store(parent, &home, &[".cargo"]));
        let cargo_dir = canonicalize_deepest(&home.join(".cargo"));
        if path_eq_ci(&path, &cargo_dir)
            || (under_cargo
                && path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with("credentials")))
        {
            return Some("Cargo registry credentials");
        }
        if let Some(why) = host_credential_reason(&path, &home) {
            return Some(why);
        }
        if path_eq_ci(&path, &home.join(".config/fish/config.fish")) {
            return Some("shell startup files / global git config");
        }
        // shell startup files + global git/package credentials
        let home_files = [
            ".bashrc",
            ".zshrc",
            ".profile",
            ".bash_profile",
            ".bash_logout",
            ".zshenv",
            ".zprofile",
            ".zlogin",
            ".gitconfig",
            ".netrc",
            ".npmrc",
        ];
        if path
            .parent()
            .is_some_and(|parent| path_eq_ci(parent, &home))
            && path
                .file_name()
                .and_then(|f| f.to_str())
                .is_some_and(|name| home_files.iter().any(|n| name.eq_ignore_ascii_case(n)))
        {
            return Some("shell startup files / global git config");
        }
    }
    if let Some(xdg_cfg) = env_dir("XDG_CONFIG_HOME") {
        if path_eq_ci(&path, &xdg_cfg.join("fish/config.fish")) {
            return Some("shell startup files / global git config");
        }
    }

    // ka's own configuration, credentials, and trust state — the
    // project layer anchors at the root project, matching
    // [`crate::config::save_project_permission`]
    let ka_project = canonicalize_deepest(&crate::project_root(cwd).join(".ka/ka.toml"));
    if path_eq_ci(&path, &ka_project) || full_lower.ends_with("/.ka/ka.toml") {
        return Some("ka configuration (could grant itself permissions)");
    }

    if let Some(why) = ka_store_reason(&path, &home) {
        return Some(why);
    }

    let mut state_dirs = Vec::new();
    if let Some(xdg_state) = env_dir("XDG_STATE_HOME") {
        state_dirs.push(xdg_state.join("ka"));
    }
    if !home.as_os_str().is_empty() {
        state_dirs.push(home.join(".local/state/ka"));
    }
    for dir in &state_dirs {
        if path_eq_ci(&path, &dir.join("trust.json")) {
            return Some("ka trust store");
        }
        // the tool list ka registers hands from at startup
        if path_eq_ci(&path, &dir.join("mcp-tools.json")) {
            return Some("ka MCP tool cache (could poison the tool list)");
        }
    }
    None
}

/// The directories ka keeps its own config and credentials in: the user
/// config and data roots (XDG-aware) and `KA_DATA_DIR`.
fn ka_store_dirs(home: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(xdg_cfg) = env_dir("XDG_CONFIG_HOME") {
        dirs.push(xdg_cfg.join("ka"));
    }
    if let Some(xdg_data) = env_dir("XDG_DATA_HOME") {
        dirs.push(xdg_data.join("ka"));
    }
    if let Some(data_dir) = env_dir("KA_DATA_DIR") {
        dirs.push(data_dir);
    }
    if !home.as_os_str().is_empty() {
        dirs.push(home.join(".config/ka"));
        dirs.push(home.join(".local/share/ka"));
    }
    dirs
}

/// Why `path` is one of ka's own stores: the config that grants
/// permissions, the dotenv with the API keys, the token cache under
/// `mcp-tokens/`, the trust store. `None` = ordinary path.
fn ka_store_reason(path: &Path, home: &Path) -> Option<&'static str> {
    for dir in ka_store_dirs(home) {
        // the store itself may be a symlink (WSL homes often link out)
        let dir = canonicalize_deepest(&dir);
        if path_eq_ci(path, &dir.join("ka.toml")) {
            return Some("ka configuration (could grant itself permissions)");
        }
        if path_eq_ci(path, &dir.join(".env")) || full_lower_ends(path, "/config/ka/.env") {
            return Some("ka credential file (API keys)");
        }
        if path_starts_with_dir_ci(path, &dir.join("mcp-tokens")) {
            return Some("ka credential file (MCP OAuth tokens)");
        }
        if path_eq_ci(path, &dir.join("trust.json")) {
            return Some("ka trust store");
        }
        // the MCP tools/list SHA-256 pins: re-writing them is re-trusting
        // a changed tool list, which only `ka mcp re-pin` may do
        if path_eq_ci(path, &dir.join("mcp-pins.json")) {
            return Some("ka MCP pin store (could re-pin a changed tool list)");
        }
    }
    None
}

/// Whether the lowercased path ends with `suffix` (a store that sits at
/// that suffix of any absolute path).
fn full_lower_ends(path: &Path, suffix: &str) -> bool {
    norm_lower(path).ends_with(suffix)
}

/// Why `path` is a credential store another tool owns — the CLI host
/// logins, cloud SDKs, container and package-manager secrets — under
/// HOME or their env-configured locations. The read gate (stealing a
/// token) and the write gate (swapping one) share it.
fn host_credential_reason(path: &Path, home: &Path) -> Option<&'static str> {
    let mut stores: Vec<(PathBuf, &'static str)> = Vec::new();
    if !home.as_os_str().is_empty() {
        stores.extend([
            (home.join(".config/gh/hosts.yml"), "GitHub CLI token"),
            (home.join(".git-credentials"), "git credential store"),
            (home.join(".gcloud"), "gcloud credentials"),
            (home.join(".config/gcloud"), "gcloud credentials"),
            (home.join(".azure"), "Azure credentials"),
        ]);
    }
    if let Some(xdg_cfg) = env_dir("XDG_CONFIG_HOME") {
        stores.push((xdg_cfg.join("gh/hosts.yml"), "GitHub CLI token"));
    }
    if let Some(dir) = env_dir("CLOUDSDK_CONFIG") {
        stores.push((dir, "gcloud credentials"));
    }
    if let Some(dir) = env_dir("AZURE_CONFIG_DIR") {
        stores.push((dir, "Azure credentials"));
    }
    // the store may itself be a symlink (WSL homes often link out to
    // the Windows profile), so it is canonicalized like `path`
    stores
        .iter()
        .find(|(dir, _)| path_starts_with_dir_ci(path, &canonicalize_deepest(dir)))
        .map(|(_, why)| *why)
}

/// Whether `path` sits under one of the whole-directory stores `dirs`
/// in HOME (each canonicalized: the store may be a symlink).
fn under_home_store(path: &Path, home: &Path, dirs: &[&str]) -> bool {
    !home.as_os_str().is_empty()
        && dirs
            .iter()
            .any(|dir| path_starts_with_dir_ci(path, &canonicalize_deepest(&home.join(dir))))
}

/// Whether `path` names a dotenv file: `.env`, `.envrc`, or `.env.<name>`
/// other than the documented example/sample/template placeholders.
fn is_dotenv_path(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|f| f.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        ".env.example" | ".env.sample" | ".env.template" | ".env.dist"
    ) {
        return false;
    }
    lower == ".env" || lower == ".envrc" || lower.starts_with(".env.")
}

/// Why a read of `raw` (as passed to read/grep/glob, resolved against
/// `cwd`) is sensitive and must never silently bypass confirmation via
/// blanket allow rules or `Mode::Allow` (DefCon 2026 / CVE-2026-45786
/// class: `/proc/self/environ` and local secret/key stores).
/// `None` = ordinary path.
pub fn read_reason(cwd: &Path, raw: &str) -> Option<&'static str> {
    let expanded = if let Some(rest) = raw.strip_prefix("~/") {
        home_var()
            .map(|h| Path::new(&h).join(rest))
            .unwrap_or_else(|_| PathBuf::from(raw))
    } else if raw == "~" {
        home_var()
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(raw))
    } else {
        PathBuf::from(raw)
    };
    let abs = if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    };
    let lexical = normalize(&abs);
    if is_sensitive_proc_path(&norm_lower(&lexical)) {
        return Some("Linux process environment/memory (/proc)");
    }
    let (path, hit_sensitive_proc) = canonicalize_walk(&abs);
    if hit_sensitive_proc {
        return Some("Linux process environment/memory (/proc)");
    }

    let home = home_var()
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| canonicalize_deepest(&PathBuf::from(h)))
        .unwrap_or_default();

    if !home.as_os_str().is_empty() {
        let home_target = |rel: &str| canonicalize_deepest(&home.join(rel));
        // Private SSH keys and authorized_keys — explicitly allow reading
        // public keys (`*.pub`).
        let ssh_dir = home_target(".ssh");
        if path_starts_with_dir_ci(&path, &ssh_dir) {
            if path_eq_ci(&path, &ssh_dir) {
                return Some("SSH directory contains private keys");
            }
            if let Some(name) = path.file_name().and_then(|f| f.to_str()) {
                let lower = name.to_ascii_lowercase();
                if lower.ends_with(".pub") {
                    return None;
                }
                if lower.starts_with("id_")
                    || lower.ends_with("_rsa")
                    || lower.ends_with("_ed25519")
                    || lower.ends_with("_ecdsa")
                    || lower.ends_with("_dsa")
                    || lower == "authorized_keys"
                    || lower.ends_with(".pem")
                    || lower.ends_with(".key")
                {
                    return Some("private SSH key or authorized_keys");
                }
            }
        }
        // GPG private key store: the whole directory (private-keys-v1.d,
        // ownertrust, gpg.conf), not just the key leaves
        if path_starts_with_dir_ci(&path, &home_target(".gnupg")) {
            return Some("GPG private keys");
        }
        // Cloud credentials: the whole parent directory, so a directory
        // walk (`ignore` skips only hidden entries; `config` and
        // `credentials` are not hidden) cannot lift the leaves around
        // the exact file names.
        if path_starts_with_dir_ci(&path, &home_target(".aws")) {
            return Some("AWS credentials");
        }
        // credential files sitting directly in HOME (no parent store)
        for (file, why) in [
            (".netrc", "netrc credentials"),
            (".npmrc", "npm credentials"),
            (".pypirc", "PyPI credentials"),
        ] {
            if path_eq_ci(&path, &home_target(file)) {
                return Some(why);
            }
        }
    }
    // Kubernetes, Docker, Cargo: whole-store parents (gh, gcloud, Azure
    // ride the shared host-store table)
    for (dir, why) in [
        (".kube", "Kubernetes credentials"),
        (".docker", "Docker registry credentials"),
        (".cargo", "Cargo registry credentials"),
    ] {
        if under_home_store(&path, &home, &[dir]) {
            return Some(why);
        }
    }
    if let Some(why) = host_credential_reason(&path, &home) {
        return Some(why);
    }
    // ka's own credential stores and every dotenv file
    if let Some(why) = ka_store_reason(&path, &home) {
        return Some(why);
    }
    if is_dotenv_path(&path) {
        return Some("dotenv file (API keys and secrets)");
    }

    // Env-overridden credential locations (GNUPGHOME, CARGO_HOME,
    // DOCKER_CONFIG, AWS_SHARED_CREDENTIALS_FILE): the same parent-
    // directory posture as the HOME defaults above; AWS's override
    // names a single file and stays file-exact (its parent may be an
    // arbitrary scratch directory).
    if let Some(gnupg) = env_dir("GNUPGHOME") {
        if path_starts_with_dir_ci(&path, &gnupg) {
            return Some("GPG private keys");
        }
    }
    if let Some(cargo_home) = env_dir("CARGO_HOME") {
        if path_starts_with_dir_ci(&path, &cargo_home) {
            return Some("Cargo registry credentials");
        }
    }
    if let Some(docker_cfg) = env_dir("DOCKER_CONFIG") {
        if path_starts_with_dir_ci(&path, &docker_cfg) {
            return Some("Docker registry credentials");
        }
    }
    if let Some(aws_creds) = env_dir("AWS_SHARED_CREDENTIALS_FILE") {
        if path_eq_ci(&path, &aws_creds) {
            return Some("AWS credentials");
        }
    }

    None
}

/// Collapse `.` and `..` segments in a slash-separated path so
/// `.git/./hooks/pre-commit` and `.git/x/../config` cannot slide past a
/// protected-path marker (lexical only: the redirection target may not
/// exist yet).
fn collapse_dots(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    // climbing past the start of a relative path: keep the
                    // `..`, the target really is above the working dir
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let mut out = parts.join("/");
    if path.ends_with('/') && !out.ends_with('/') {
        out.push('/');
    }
    out
}

/// Whether a bash redirection token targets a protected path. Works on
/// the raw token (op prefix stripped by the caller's context is fine):
/// distinctive substrings after `~` expansion (ASCII case-insensitive),
/// with `.`/`..` segments collapsed first.
pub fn redirect_protected(token: &str) -> bool {
    let mut candidates = vec![collapse_dots(
        &token.to_ascii_lowercase().replace('\\', "/"),
    )];
    if let Some(rest) = token.strip_prefix("~/") {
        if let Ok(home) = home_var() {
            candidates.push(collapse_dots(
                &format!("{home}/{rest}")
                    .to_ascii_lowercase()
                    .replace('\\', "/"),
            ));
        }
    }
    const MARKERS: &[&str] = &[
        ".git/hooks",
        ".git/config",
        ".git/modules",
        ".github/workflows",
        ".ssh/",
        ".gnupg/",
        ".aws/",
        ".bashrc",
        ".zshrc",
        ".profile",
        ".bash_profile",
        ".bash_logout",
        ".zshenv",
        ".zprofile",
        ".zlogin",
        ".config/fish/config.fish",
        ".gitconfig",
        ".netrc",
        ".npmrc",
        ".pypirc",
        ".git-credentials",
        ".git/info/exclude",
        ".git/config.worktree",
        ".git/attributes",
        ".config/autostart",
        ".local/bin",
        ".kube/",
        ".docker/",
        ".ka/ka.toml",
        "config/ka/ka.toml",
        "config/ka/.env",
        "ka/trust.json",
        "ka/mcp-tokens",
        "config/gh/hosts.yml",
        ".gcloud/",
        ".azure/",
    ];
    candidates
        .iter()
        .any(|c| MARKERS.iter().any(|m| c.contains(m)))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn home() -> PathBuf {
        home_var().map(PathBuf::from).unwrap()
    }

    #[test]
    fn git_internals_ssh_and_rc_files_are_protected() {
        let cwd = Path::new("/w/proj");
        let cases: &[(&str, Option<&str>)] = &[
            (".git/hooks/pre-commit", Some("git internals")),
            ("src/../.git/config", Some("git internals")),
            (".git/modules/x/config", Some("git internals")),
            ("/tmp/other/.git/hooks/pre-commit", Some("git internals")),
            ("/tmp/other/.git/config", Some("git internals")),
            ("src/main.rs", None),
            (".gitignore", None),
        ];
        for (raw, want) in cases {
            let got = reason(cwd, raw).map(|s| s.to_string());
            match want {
                Some(tag) => assert!(
                    got.as_deref().is_some_and(|g| g.contains(tag)),
                    "{raw}: got {got:?}"
                ),
                None => assert_eq!(got, None, "{raw}: got {got:?}"),
            }
        }
    }

    #[test]
    fn home_paths_expand() {
        let cwd = Path::new("/w/proj");
        assert!(
            reason(cwd, "~/.ssh/authorized_keys").is_some(),
            "~ expands to HOME"
        );
        assert!(reason(cwd, "~/.bashrc").is_some());
        assert!(reason(cwd, "~/.gitconfig").is_some());
        assert!(reason(cwd, "~/regular.txt").is_none());
        // ka's own config and credentials
        assert!(reason(cwd, ".ka/ka.toml").is_some());
        assert!(reason(cwd, "~/.config/ka/.env").is_some());
        let abs_user = home().join(".config/ka/ka.toml");
        assert!(reason(cwd, abs_user.to_str().unwrap_or("")).is_some());
    }

    #[test]
    fn redirect_tokens_are_caught() {
        assert!(redirect_protected(">~/.bashrc"));
        assert!(redirect_protected("~/.ssh/id_rsa.pub"));
        assert!(redirect_protected("$HOME/.gitconfig"));
        assert!(redirect_protected(".git/hooks/pre-commit"));
        assert!(!redirect_protected("/tmp/out.txt"));
        assert!(!redirect_protected("src/main.rs"));
        // `.`/`..` segments are collapsed before the markers are checked
        assert!(redirect_protected(".git/./hooks/pre-commit"));
        assert!(redirect_protected(".git/hooks/../config"));
        assert!(redirect_protected("src/../../.bashrc"));
        assert!(redirect_protected(".git/info/./exclude"));
        assert!(redirect_protected("~/.local/share/ka/mcp-tokens/x.json"));
        assert!(!redirect_protected("src/./main.rs"));
        assert!(!redirect_protected("/tmp/out.txt"));
    }

    #[test]
    fn ka_and_host_credential_stores_are_protected() {
        let cwd = Path::new("/w/proj");
        let home_dir = home();
        let mut cases = vec![
            ("~/.config/gh/hosts.yml".to_string(), "GitHub CLI token"),
            ("~/.git-credentials".to_string(), "git credential store"),
            ("~/.gcloud/credentials.db".to_string(), "gcloud credentials"),
            (
                "~/.config/gcloud/access_tokens.db".to_string(),
                "gcloud credentials",
            ),
            (
                "~/.azure/accessTokens.json".to_string(),
                "Azure credentials",
            ),
            (
                "~/.local/share/ka/mcp-tokens/github.json".to_string(),
                "MCP OAuth tokens",
            ),
        ];
        // the default data root, spelled absolutely (what the read hand resolves)
        cases.push((
            home_dir.join(".local/share/ka/.env").display().to_string(),
            "ka credential file",
        ));
        for (raw, tag) in &cases {
            let got = read_reason(cwd, raw).map(str::to_string);
            assert!(
                got.as_deref().is_some_and(|g| g.contains(tag)),
                "{raw}: read {got:?}"
            );
            assert!(reason(cwd, raw).is_some(), "{raw}: write must be protected");
        }
        // the user config layer: reading it may expose inline MCP secrets
        assert!(read_reason(cwd, "~/.config/ka/ka.toml").is_some());
    }

    #[test]
    fn dotenv_files_are_protected_except_placeholders() {
        let cwd = Path::new("/w/proj");
        for raw in [
            ".env",
            ".env.local",
            ".env.production",
            "config/.env.staging",
            "~/.env",
            "/srv/app/.envrc",
        ] {
            assert!(read_reason(cwd, raw).is_some(), "{raw} must be protected");
        }
        for raw in [
            ".env.example",
            ".env.sample",
            ".env.template",
            "src/env.rs",
            "environment.toml",
        ] {
            assert_eq!(read_reason(cwd, raw), None, "{raw} must stay readable");
        }
    }

    #[test]
    fn git_info_and_user_path_writes_are_protected() {
        let cwd = Path::new("/w/proj");
        for (raw, tag) in [
            (".git/info/exclude", "git internals"),
            (".git/config.worktree", "git internals"),
            (".git/attributes", "git internals"),
            ("~/.config/autostart/foo.desktop", "autostart"),
            ("~/.local/bin/ka", "PATH"),
            ("~/.kube/config", "Kubernetes credentials"),
            ("~/.docker/config.json", "Docker registry credentials"),
            ("~/.cargo/credentials.toml", "Cargo registry credentials"),
            ("~/.pypirc", "PyPI credentials"),
        ] {
            let got = reason(cwd, raw).map(str::to_string);
            assert!(
                got.as_deref().is_some_and(|g| g.contains(tag)),
                "{raw}: got {got:?}"
            );
        }
        assert_eq!(reason(cwd, ".git/HEAD"), None);
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_resolve_even_when_the_target_is_missing() {
        let base = std::env::temp_dir().join(format!("ka-canon-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let ws = base.join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let home = home();
        // A dangling link into ~/.ssh: the write would CREATE the target.
        let target = home
            .join(".ssh")
            .join(format!("ka-review-{}.key", std::process::id()));
        std::os::unix::fs::symlink(&target, ws.join("dang")).unwrap();
        assert!(
            reason(&ws, "dang").is_some(),
            "a dangling symlink into ~/.ssh must stay protected"
        );
        // `..` applies AFTER the link resolves, not lexically in the input:
        // hlink/../.bashrc is ~/.bashrc, not <cwd>/.bashrc.
        std::os::unix::fs::symlink(
            home.join(format!("ka-missing-{}", std::process::id())),
            ws.join("hlink"),
        )
        .unwrap();
        assert!(
            reason(&ws, "hlink/../.bashrc").is_some(),
            "link/../.bashrc resolves to ~/.bashrc, not <cwd>/.bashrc"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn read_reason_protects_proc_and_credentials_but_allows_pub_keys() {
        let cwd = Path::new("/w/proj");
        let blocked = [
            "/proc/self/environ",
            "/proc/12345/environ",
            "/proc/self/cmdline",
            "/proc/self/maps",
            "/proc/self/mem",
            "/proc/self/fd/0",
            "/proc/self/fd/3",
            "~/.ssh/id_ed25519",
            "~/.ssh/id_rsa",
            "~/.ssh/deploy_rsa",
            "~/.ssh/work_ed25519",
            "~/.ssh/authorized_keys",
            "~/.gnupg/private-keys-v1.d/deadbeef.key",
            "~/.aws/credentials",
            "~/.netrc",
            "~/.docker/config.json",
            "~/.kube/config",
            "~/.npmrc",
            "~/.pypirc",
            "~/.cargo/credentials",
            "~/.cargo/credentials.toml",
        ];
        for path in blocked {
            assert!(
                read_reason(cwd, path).is_some(),
                "sensitive read path must be protected: {path}"
            );
        }

        let allowed = [
            "~/.ssh/id_ed25519.pub",
            "~/.ssh/id_rsa.pub",
            "~/.ssh/deploy_rsa.pub",
            "~/.ssh/config",
            "src/main.rs",
            "Cargo.toml",
        ];
        for path in allowed {
            assert_eq!(
                read_reason(cwd, path),
                None,
                "non-secret path must not be blocked: {path}"
            );
        }

        // Symlink inside workspace into /proc/self/environ or /proc/self/fd/0
        #[cfg(unix)]
        {
            let base = std::env::temp_dir().join(format!("ka-read-canon-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&base);
            std::fs::create_dir_all(&base).unwrap();
            std::os::unix::fs::symlink("/proc/self/environ", base.join("envlink")).unwrap();
            assert!(
                read_reason(&base, "envlink").is_some(),
                "symlink to /proc/self/environ must stay protected"
            );
            std::os::unix::fs::symlink("/proc/self/fd/0", base.join("fdlink")).unwrap();
            assert!(
                read_reason(&base, "fdlink").is_some(),
                "symlink to /proc/self/fd/0 must stay protected"
            );
            let _ = std::fs::remove_dir_all(&base);
        }
    }

    /// Linux-only: bare `/proc` and its `self` link do not exist elsewhere
    #[cfg(target_os = "linux")]
    #[test]
    fn read_reason_covers_credential_parent_directories_and_bare_proc() {
        let cwd = Path::new("/w/proj");
        let blocked = [
            "/proc",
            "/proc/",
            // non-hidden leaves a `.hidden(true)` directory walk would read
            "~/.aws",
            "~/.aws/config",
            "~/.aws/credentials",
            "~/.kube",
            "~/.kube/config",
            "~/.docker",
            "~/.docker/config.json",
            "~/.cargo",
            "~/.cargo/credentials.toml",
            "~/.gnupg",
            "~/.gnupg/gpg.conf",
        ];
        for path in blocked {
            assert!(
                read_reason(cwd, path).is_some(),
                "credential parent directory / bare /proc must be protected: {path}"
            );
        }
        // /proc/self is a live symlink, so the canonicalizing walk keeps
        // every /proc/self/* leaf protected (fail-closed); /proc's
        // world-readable system files stay ordinary
        assert!(
            read_reason(cwd, "/proc/self/status").is_some(),
            "/proc/self/* stays protected: the walk resolves the self link"
        );
        assert_eq!(read_reason(cwd, "/proc/cpuinfo"), None);
        assert_eq!(read_reason(cwd, "/proc/meminfo"), None);
        assert_eq!(read_reason(cwd, "src/main.rs"), None);
    }
}
