//! Task contracts (Seed #9): lightweight 5-line specs that mechanically
//! enforce scope, diff discipline, verification, and human approval gates
//! via `ka`'s clearance gate and post-edit `[verify]` loop.
//!
//! Contracts parse from strict TOML (`.toml`) or Markdown (`.md` / `.markdown`)
//! carrying `+++` TOML frontmatter, `---` YAML-style frontmatter, or a fenced
//! ```` ```toml ```` block. Unknown keys are hard errors with exact file line
//! numbers.

use std::path::Path;
use std::sync::Arc;

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

/// Live active contract shared between `Voice` and optional routers (e.g.
/// `CodeRouter`).
pub type ContractSlot = Arc<RwLock<Option<TaskContract>>>;

/// Mechanical task contract enforced by `ka`'s clearance gate and post-edit
/// verification loop.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TaskContract {
    /// Concise description of the desired outcome / definition of done.
    pub outcome: String,
    /// Glob patterns relative to workspace root. When non-empty, any write
    /// outside `allowed_paths` escalates (`Gate::Deny` in headless/readonly/
    /// dont-ask, `ask_gate` in interactive modes).
    #[serde(default)]
    pub allowed_paths: Vec<String>,
    /// Glob patterns relative to workspace root that are strictly `Gate::Deny`
    /// even in `Mode::Allow`.
    #[serde(default)]
    pub forbidden_paths: Vec<String>,
    /// Soft diff-churn budget (cumulative added + removed lines in the
    /// session). Exceeding it warns and asks before further writes.
    #[serde(default)]
    pub max_diff_lines: Option<usize>,
    /// Mandatory verification command for this contract (wired into `[verify]`).
    #[serde(default)]
    pub verify: Option<String>,
    /// Tool names or globs (`tool` or `tool:arg_glob`) that must always ask
    /// for human confirmation under this contract.
    #[serde(default)]
    pub require_human_approval: Vec<String>,
}

/// Gate verdict for a write target evaluated against a [`TaskContract`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContractVerdict {
    /// Write target satisfies the contract's path constraints.
    Allow,
    /// Write target falls outside non-empty `allowed_paths`; interactive
    /// sessions prompt the human, headless/readonly/dont-ask deny.
    Ask(String),
    /// Write target matches `forbidden_paths`; strictly denied even in
    /// `Mode::Allow`.
    Deny(String),
}

/// Load and strictly validate a [`TaskContract`] from disk.
///
/// Supports strict TOML (`.toml` or other plain files) and Markdown
/// (`.md` / `.markdown`) with `+++` TOML frontmatter, `---` frontmatter,
/// or a fenced ```` ```toml ```` block.
pub fn load_contract(path: &Path) -> Result<TaskContract, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read task contract `{}`: {e}", path.display()))?;
    let is_markdown = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown"));
    let origin = path.display().to_string();
    parse_contract(&text, &origin, is_markdown)
}

/// [`load_contract`] for a live session. In safe mode the contract's gate
/// posture stays (paths, diff budget, human approvals) but its `verify`
/// command — a user-configured executable — is stripped and never runs.
pub fn load_contract_for_session(path: &Path) -> Result<TaskContract, String> {
    let mut contract = load_contract(path)?;
    if crate::conventions::bare_mode() {
        contract.verify = None;
    }
    Ok(contract)
}

/// Parse a [`TaskContract`] from text. Unknown fields are hard errors carrying
/// exact 1-based file line numbers.
pub fn parse_contract(text: &str, origin: &str, is_markdown: bool) -> Result<TaskContract, String> {
    let cleaned = text.strip_prefix('\u{feff}').unwrap_or(text);
    let contract = if is_markdown {
        parse_markdown_contract(cleaned, origin)?
    } else {
        parse_toml_contract(cleaned, 0, origin)?
    };
    if contract.outcome.trim().is_empty() {
        return Err(format!(
            "{origin}: task contract `outcome` must not be empty"
        ));
    }
    Ok(contract)
}

/// Parse a strict TOML contract block, padding `leading_lines` blank lines so
/// `toml` error spans report exact 1-based line numbers in the original file.
fn parse_toml_contract(
    body: &str,
    leading_lines: usize,
    origin: &str,
) -> Result<TaskContract, String> {
    let padded = if leading_lines == 0 {
        body.to_string()
    } else {
        let mut s = String::with_capacity(leading_lines + body.len());
        for _ in 0..leading_lines {
            s.push('\n');
        }
        s.push_str(body);
        s
    };
    toml::from_str::<TaskContract>(&padded).map_err(|e| format!("{origin}: {e}"))
}

fn parse_markdown_contract(text: &str, origin: &str) -> Result<TaskContract, String> {
    let lines: Vec<&str> = text.lines().collect();
    if let Some((body, start_line)) = extract_delimited_frontmatter(&lines, "+++") {
        return parse_toml_contract(&body, start_line, origin);
    }
    if let Some((fm_lines, start_line)) = extract_frontmatter_lines(&lines, "---") {
        return parse_yaml_frontmatter(&fm_lines, start_line, origin);
    }
    if let Some((body, start_line)) = extract_fenced_toml(&lines) {
        return parse_toml_contract(&body, start_line, origin);
    }
    Err(format!(
        "{origin}: markdown contract must contain `+++` TOML frontmatter, `---` frontmatter, or a ```toml fenced block"
    ))
}

fn extract_delimited_frontmatter(lines: &[&str], delim: &str) -> Option<(String, usize)> {
    let (fm_lines, start_line) = extract_frontmatter_lines(lines, delim)?;
    Some((fm_lines.join("\n"), start_line))
}

/// Extract lines between opening `delim` on line 1 (skipping nothing except
/// optional trailing whitespace) and the matching closing `delim`.
/// Returns `(content_lines, 0-based line index of the first content line)`.
fn extract_frontmatter_lines<'a>(lines: &[&'a str], delim: &str) -> Option<(Vec<&'a str>, usize)> {
    if lines.first().map(|l| l.trim()) != Some(delim) {
        return None;
    }
    for (idx, line) in lines.iter().enumerate().skip(1) {
        if line.trim() == delim {
            return Some((lines[1..idx].to_vec(), 1));
        }
    }
    None
}

/// Extract the first ```` ```toml ```` fenced block from Markdown lines.
/// Returns `(body, 0-based line index of the first body line)`.
fn extract_fenced_toml(lines: &[&str]) -> Option<(String, usize)> {
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed.strip_prefix("```") {
            let lang = rest.trim();
            if lang.eq_ignore_ascii_case("toml") {
                let start = i + 1;
                for (j, line) in lines.iter().enumerate().skip(start) {
                    if line.trim() == "```" {
                        return Some((lines[start..j].join("\n"), start));
                    }
                }
                return None;
            }
        }
        i += 1;
    }
    None
}

/// Strict zero-dependency parser for `---` YAML-style frontmatter in Markdown
/// task contracts. Unknown keys and malformed values report exact 1-based file
/// line numbers.
fn parse_yaml_frontmatter(
    lines: &[&str],
    start_line_zero_based: usize,
    origin: &str,
) -> Result<TaskContract, String> {
    const ALLOWED_KEYS: &str = "`outcome`, `allowed_paths`, `forbidden_paths`, `max_diff_lines`, `verify`, `require_human_approval`";
    let mut outcome: Option<String> = None;
    let mut allowed_paths: Vec<String> = Vec::new();
    let mut forbidden_paths: Vec<String> = Vec::new();
    let mut max_diff_lines: Option<usize> = None;
    let mut verify: Option<String> = None;
    let mut require_human_approval: Vec<String> = Vec::new();

    let mut active_list: Option<&str> = None;

    for (offset, raw_line) in lines.iter().enumerate() {
        let line_no = start_line_zero_based + offset + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            let Some(list_key) = active_list else {
                return Err(format!(
                    "{origin}: line {line_no}: unexpected list item without a preceding list key"
                ));
            };
            let val = parse_yaml_scalar(item, origin, line_no)?;
            match list_key {
                "allowed_paths" => allowed_paths.push(val),
                "forbidden_paths" => forbidden_paths.push(val),
                "require_human_approval" => require_human_approval.push(val),
                _ => {
                    return Err(format!(
                        "{origin}: line {line_no}: key `{list_key}` does not accept list items"
                    ));
                }
            }
            continue;
        }
        active_list = None;
        let Some((key_raw, val_raw)) = trimmed.split_once(':') else {
            return Err(format!(
                "{origin}: line {line_no}: expected `key: value` in frontmatter"
            ));
        };
        let key = key_raw.trim();
        let val_trimmed = val_raw.trim();
        match key {
            "outcome" => {
                outcome = Some(parse_yaml_scalar(val_trimmed, origin, line_no)?);
            }
            "verify" => {
                let s = parse_yaml_scalar(val_trimmed, origin, line_no)?;
                if !s.is_empty() {
                    verify = Some(s);
                }
            }
            "max_diff_lines" => {
                let s = strip_inline_comment(val_trimmed).trim();
                let n = s.parse::<usize>().map_err(|_| {
                    format!(
                        "{origin}: line {line_no}: invalid `max_diff_lines` value {s:?} (expected non-negative integer)"
                    )
                })?;
                max_diff_lines = Some(n);
            }
            "allowed_paths" | "forbidden_paths" | "require_human_approval" => {
                let target = match key {
                    "allowed_paths" => &mut allowed_paths,
                    "forbidden_paths" => &mut forbidden_paths,
                    _ => &mut require_human_approval,
                };
                let stripped = strip_inline_comment(val_trimmed).trim();
                if stripped.is_empty() {
                    active_list = Some(key);
                } else if stripped.starts_with('[') && stripped.ends_with(']') {
                    let inner = &stripped[1..stripped.len() - 1];
                    for part in split_yaml_flow_list(inner) {
                        let p = part.trim();
                        if !p.is_empty() {
                            target.push(parse_yaml_scalar(p, origin, line_no)?);
                        }
                    }
                } else {
                    return Err(format!(
                        "{origin}: line {line_no}: `{key}` must be a YAML list (`[...]` or indented `- item` lines)"
                    ));
                }
            }
            other => {
                return Err(format!(
                    "{origin}: line {line_no}: unknown field `{other}`, expected one of {ALLOWED_KEYS}"
                ));
            }
        }
    }

    let Some(outcome) = outcome else {
        return Err(format!("{origin}: missing required field `outcome`"));
    };
    Ok(TaskContract {
        outcome,
        allowed_paths,
        forbidden_paths,
        max_diff_lines,
        verify,
        require_human_approval,
    })
}

fn strip_inline_comment(s: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single
                && !in_double
                && (idx == 0 || s[..idx].ends_with(char::is_whitespace)) =>
            {
                return &s[..idx];
            }
            _ => {}
        }
    }
    s
}

fn split_yaml_flow_list(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_double => escaped = true,
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            ',' if !in_single && !in_double => {
                out.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        out.push(&s[start..]);
    }
    out
}

fn parse_yaml_scalar(raw: &str, origin: &str, line_no: usize) -> Result<String, String> {
    let s = strip_inline_comment(raw).trim();
    if let Some(rest) = s.strip_prefix('"') {
        let Some(inner) = rest.strip_suffix('"') else {
            return Err(format!(
                "{origin}: line {line_no}: unterminated double-quoted string"
            ));
        };
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        return Ok(out);
    }
    if let Some(rest) = s.strip_prefix('\'') {
        let Some(inner) = rest.strip_suffix('\'') else {
            return Err(format!(
                "{origin}: line {line_no}: unterminated single-quoted string"
            ));
        };
        return Ok(inner.replace("''", "'"));
    }
    Ok(s.to_string())
}

/// Resolve a tool write target against `cwd` (expanding `~/`, normalizing `.`
/// and `..`, and canonicalizing symlinks via `canonicalize_deepest`) and return
/// its forward-slash workspace-relative path. Targets landing outside `cwd`
/// return their canonical absolute path (e.g. `/etc/passwd`) so they never
/// falsely satisfy workspace-relative `allowed_paths` patterns.
pub fn workspace_rel_path(cwd: &Path, target: &str) -> String {
    let expanded = if let Some(rest) = target.strip_prefix("~/") {
        std::env::var("HOME")
            .map(|h| Path::new(&h).join(rest))
            .unwrap_or_else(|_| std::path::PathBuf::from(target))
    } else if target == "~" {
        std::env::var("HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(target))
    } else {
        std::path::PathBuf::from(target)
    };
    let abs = if expanded.is_absolute() {
        expanded
    } else {
        cwd.join(expanded)
    };
    let resolved = crate::hands::protected::canonicalize_deepest(&abs);
    let root = crate::hands::protected::canonicalize_deepest(cwd);
    if let Ok(rel) = resolved.strip_prefix(&root) {
        normalize_rel_path(&rel.to_string_lossy())
    } else {
        resolved.to_string_lossy().replace('\\', "/")
    }
}

/// Lexically normalize a slash path (`.` removed, `..` popped only against
/// prior normal segments; leading `/` or leading `..` preserved so outside-
/// workspace paths stay distinguishable from workspace-relative paths).
pub fn normalize_rel_path(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    let is_abs = replaced.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in replaced.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if let Some(&last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                        continue;
                    }
                }
                if !is_abs {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let joined = parts.join("/");
    if is_abs { format!("/{joined}") } else { joined }
}

/// Match a workspace-relative path against a contract glob pattern.
///
/// Segment-aware matching:
/// - normalized `/` separators and stripped leading `./`,
/// - `*` and `?` match within ONE path segment, never across `/` —
///   `src/*.rs` accepts `src/a.rs` but rejects `src/a/b.rs` (this is the
///   documented `src/` vs `src/**` distinction),
/// - `**` as a whole segment spans any number of segments: a trailing `/`
///   directory prefix (`src/` ≡ `src/**`), and `**/` matching zero or more
///   directories (`src/**/*.rs` matches both `src/lib.rs` and
///   `src/a/b.rs`; `**/Cargo.toml` matches both `Cargo.toml` and
///   `crates/a/Cargo.toml`),
/// - rejecting outside-workspace paths (leading `/` or `..`) against
///   workspace-relative patterns.
pub fn path_glob_match(pattern: &str, rel_path: &str) -> bool {
    let mut pat = pattern.trim().replace('\\', "/");
    while let Some(stripped) = pat.strip_prefix("./") {
        pat = stripped.to_string();
    }
    if pat.ends_with('/') {
        pat.push_str("**");
    }
    if pat.is_empty() {
        return false;
    }
    // A written `***` run collapses to `**`; `src/**/` above becomes
    // `src/**/**`, and adjacent `**` segments dedup to one `**` below so
    // `src/**/**` collapses back to `src/**`.
    while pat.contains("***") {
        pat = pat.replace("***", "**");
    }
    let norm = normalize_rel_path(rel_path);
    let pat_is_outside = pat.starts_with('/') || pat == ".." || pat.starts_with("../");
    let path_is_outside = norm.starts_with('/') || norm == ".." || norm.starts_with("../");
    if path_is_outside && !pat_is_outside {
        return false;
    }
    let mut pat_segs: Vec<&str> = pat.split('/').collect();
    // `**` spans any number of segments, so adjacent `**` segments
    // (`src/**/**/x.rs`) match the same paths as one `**` — dedup them
    // or every extra `**` multiplies the branch factor of
    // `match_path_segments` (exponential backtracking on deep paths)
    pat_segs.dedup_by(|a, b| *a == "**" && *b == "**");
    let path_segs: Vec<&str> = norm.split('/').collect();
    match_path_segments(&pat_segs, &path_segs)
}

/// Match pattern segments against path segments one-to-one: a `**`
/// segment spans any number of path segments (including none); every
/// other pattern segment matches exactly one path segment via
/// [`crate::voice::glob_match`] — safe for `*`/`?` staying in-segment
/// because neither side contains a `/`.
fn match_path_segments(pat: &[&str], path: &[&str]) -> bool {
    let Some((first, rest)) = pat.split_first() else {
        return path.is_empty();
    };
    if *first == "**" {
        return (0..=path.len()).any(|skip| match_path_segments(rest, &path[skip..]));
    }
    match path.split_first() {
        Some((seg, tail)) => {
            crate::voice::glob_match(first, seg) && match_path_segments(rest, tail)
        }
        None => false,
    }
}

/// Evaluate a write target path (relative to workspace root) against a
/// [`TaskContract`]. `forbidden_paths` always takes precedence over
/// `allowed_paths`.
pub fn check_write_path(contract: &TaskContract, rel_path: &str) -> ContractVerdict {
    let norm = normalize_rel_path(rel_path);
    for pat in &contract.forbidden_paths {
        if path_glob_match(pat, &norm) {
            return ContractVerdict::Deny(format!(
                "task contract forbids writes to `{norm}` (matches forbidden_paths `{pat}`)"
            ));
        }
    }
    if !contract.allowed_paths.is_empty()
        && !contract
            .allowed_paths
            .iter()
            .any(|pat| path_glob_match(pat, &norm))
    {
        return ContractVerdict::Ask(format!(
            "path `{norm}` is outside task contract allowed_paths [{}]",
            contract.allowed_paths.join(", ")
        ));
    }
    ContractVerdict::Allow
}

/// Check whether a tool call matches the contract's `require_human_approval`
/// list. Each entry is either a tool glob (`"bash"`, `"github__*"`) or a
/// `tool_glob:arg_glob` pair (`"bash:git push*"`).
pub fn check_human_approval(
    contract: &TaskContract,
    tool: &str,
    primary_arg: &str,
) -> Option<String> {
    for raw in &contract.require_human_approval {
        let pat = raw.trim();
        if pat.is_empty() {
            continue;
        }
        let matched = if let Some((tool_pat, arg_pat)) = pat.split_once(':') {
            crate::voice::glob_match(tool_pat.trim(), tool)
                && crate::voice::glob_match(arg_pat.trim(), primary_arg)
        } else {
            crate::voice::glob_match(pat, tool)
        };
        if matched {
            return Some(format!(
                "task contract requires human approval for `{tool}` (matches `{pat}`)"
            ));
        }
    }
    None
}

/// Render a concise `<task-contract>` block injected into the ephemeral
/// trailing turn context (never mutating the static cached system prompt).
pub fn format_prompt_block(contract: &TaskContract) -> String {
    let mut out = String::from("<task-contract>\n");
    out.push_str(&format!("outcome: {}\n", contract.outcome.trim()));
    if !contract.allowed_paths.is_empty() {
        out.push_str(&format!(
            "allowed_paths: {}\n",
            contract.allowed_paths.join(", ")
        ));
    }
    if !contract.forbidden_paths.is_empty() {
        out.push_str(&format!(
            "forbidden_paths: {}\n",
            contract.forbidden_paths.join(", ")
        ));
    }
    if let Some(max) = contract.max_diff_lines {
        out.push_str(&format!("max_diff_lines: {max}\n"));
    }
    if let Some(verify) = contract.verify.as_deref().map(str::trim) {
        if !verify.is_empty() {
            out.push_str(&format!("verify: {verify}\n"));
        }
    }
    if !contract.require_human_approval.is_empty() {
        out.push_str(&format!(
            "require_human_approval: {}\n",
            contract.require_human_approval.join(", ")
        ));
    }
    out.push_str("</task-contract>");
    out
}

/// Format a human-facing summary for `/contract` and startup notes.
pub fn format_summary(contract: &TaskContract, source: Option<&str>) -> String {
    let header = match source {
        Some(src) if !src.is_empty() => {
            format!("contract · {} ({src})", contract.outcome.trim())
        }
        _ => format!("contract · {}", contract.outcome.trim()),
    };
    let mut lines = vec![header];
    if !contract.allowed_paths.is_empty() {
        lines.push(format!(
            "  allowed_paths: {}",
            contract.allowed_paths.join(", ")
        ));
    }
    if !contract.forbidden_paths.is_empty() {
        lines.push(format!(
            "  forbidden_paths: {}",
            contract.forbidden_paths.join(", ")
        ));
    }
    if let Some(max) = contract.max_diff_lines {
        lines.push(format!("  max_diff_lines: {max}"));
    }
    if let Some(verify) = contract.verify.as_deref().map(str::trim) {
        if !verify.is_empty() {
            lines.push(format!("  verify: {verify}"));
        }
    }
    if !contract.require_human_approval.is_empty() {
        lines.push(format!(
            "  require_human_approval: {}",
            contract.require_human_approval.join(", ")
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn strict_toml_parses_minimal_and_full_contract() {
        let minimal = parse_contract("outcome = \"Fix parser edge case\"\n", "t.toml", false)
            .expect("minimal TOML contract parses");
        assert_eq!(minimal.outcome, "Fix parser edge case");
        assert!(minimal.allowed_paths.is_empty());
        assert!(minimal.forbidden_paths.is_empty());
        assert_eq!(minimal.max_diff_lines, None);
        assert_eq!(minimal.verify, None);
        assert!(minimal.require_human_approval.is_empty());

        let full = parse_contract(
            r#"
outcome = "Add rate limiter to HTTP gateway"
allowed_paths = ["src/gateway/**", "tests/gateway/**"]
forbidden_paths = ["Cargo.lock", ".env*"]
max_diff_lines = 150
verify = "cargo test -p gateway"
require_human_approval = ["bash", "github__*"]
"#,
            "full.toml",
            false,
        )
        .expect("full TOML contract parses");
        assert_eq!(full.outcome, "Add rate limiter to HTTP gateway");
        assert_eq!(
            full.allowed_paths,
            vec!["src/gateway/**", "tests/gateway/**"]
        );
        assert_eq!(full.forbidden_paths, vec!["Cargo.lock", ".env*"]);
        assert_eq!(full.max_diff_lines, Some(150));
        assert_eq!(full.verify.as_deref(), Some("cargo test -p gateway"));
        assert_eq!(full.require_human_approval, vec!["bash", "github__*"]);
    }

    #[test]
    fn strict_toml_rejects_unknown_keys_with_line_number_and_empty_outcome() {
        let err = parse_contract(
            "outcome = \"ok\"\n\nmade_up_key = true\n",
            "bad.toml",
            false,
        )
        .expect_err("unknown key must be rejected");
        assert!(
            err.contains("made_up_key") && err.contains("line 3"),
            "expected unknown key and line 3, got: {err}"
        );

        let empty = parse_contract("outcome = \"   \"\n", "empty.toml", false)
            .expect_err("blank outcome must be rejected");
        assert!(empty.contains("outcome"), "got: {empty}");
    }

    #[test]
    fn markdown_plus_frontmatter_parses_and_preserves_line_numbers() {
        let md = "\
+++
outcome = \"Tighten sandbox policy\"
allowed_paths = [\"crates/ka-sandbox/**\"]
forbidden_paths = [\"Cargo.lock\"]
max_diff_lines = 80
verify = \"cargo test -p ka-sandbox\"
+++

# Task Notes
Keep the diff focused.
";
        let c = parse_contract(md, "task.md", true).expect("+++ TOML frontmatter parses");
        assert_eq!(c.outcome, "Tighten sandbox policy");
        assert_eq!(c.allowed_paths, vec!["crates/ka-sandbox/**"]);
        assert_eq!(c.forbidden_paths, vec!["Cargo.lock"]);
        assert_eq!(c.max_diff_lines, Some(80));
        assert_eq!(c.verify.as_deref(), Some("cargo test -p ka-sandbox"));

        let bad_md = "\
+++
outcome = \"ok\"
bogus_field = 42
+++
body
";
        let err = parse_contract(bad_md, "bad.md", true).expect_err("unknown field rejected");
        assert!(
            err.contains("bogus_field") && err.contains("line 3"),
            "expected exact file line 3, got: {err}"
        );
    }

    #[test]
    fn markdown_fenced_toml_block_parses_and_preserves_line_numbers() {
        let md = "\
# Sprint Task

Some context prose.

```toml
outcome = \"Ship contract gate\"
allowed_paths = [\"src/**\"]
max_diff_lines = 200
```
";
        let c = parse_contract(md, "sprint.md", true).expect("fenced toml block parses");
        assert_eq!(c.outcome, "Ship contract gate");
        assert_eq!(c.allowed_paths, vec!["src/**"]);
        assert_eq!(c.max_diff_lines, Some(200));

        let bad_md = "\
# Sprint Task

```toml
outcome = \"ok\"
nope = \"bad\"
```
";
        let err = parse_contract(bad_md, "sprint.md", true).expect_err("unknown field rejected");
        assert!(
            err.contains("nope") && err.contains("line 5"),
            "expected exact file line 5, got: {err}"
        );
    }

    #[test]
    fn markdown_yaml_frontmatter_parses_and_rejects_unknown_keys() {
        let md = "\
---
outcome: \"Migrate config parser\"
allowed_paths:
  - src/config/**
  - tests/config/**
forbidden_paths: [\"Cargo.lock\", \".env*\"]
max_diff_lines: 90
verify: cargo test config
require_human_approval: [bash]
---

# Details
";
        let c = parse_contract(md, "yaml.md", true).expect("--- YAML frontmatter parses");
        assert_eq!(c.outcome, "Migrate config parser");
        assert_eq!(c.allowed_paths, vec!["src/config/**", "tests/config/**"]);
        assert_eq!(c.forbidden_paths, vec!["Cargo.lock", ".env*"]);
        assert_eq!(c.max_diff_lines, Some(90));
        assert_eq!(c.verify.as_deref(), Some("cargo test config"));
        assert_eq!(c.require_human_approval, vec!["bash"]);

        let bad = "\
---
outcome: ok
unknown_yaml_key: 123
---
";
        let err = parse_contract(bad, "yaml.md", true).expect_err("unknown YAML key rejected");
        assert!(
            err.contains("unknown_yaml_key") && err.contains("line 3"),
            "expected exact file line 3, got: {err}"
        );
    }

    #[test]
    fn check_write_path_enforces_allowed_and_forbidden_precedence() {
        let contract = TaskContract {
            outcome: "Edit only src/api".into(),
            allowed_paths: vec!["src/api/**/*.rs".into(), "tests/api/**".into()],
            forbidden_paths: vec!["src/api/secrets.rs".into(), "**/Cargo.lock".into()],
            ..Default::default()
        };

        // Inside allowed_paths (including zero-depth ** and nested **)
        assert_eq!(
            check_write_path(&contract, "src/api/handler.rs"),
            ContractVerdict::Allow
        );
        assert_eq!(
            check_write_path(&contract, "./src/api/v2/handler.rs"),
            ContractVerdict::Allow
        );
        assert_eq!(
            check_write_path(&contract, "tests/api/smoke.rs"),
            ContractVerdict::Allow
        );

        // Forbidden overrides allowed even when inside allowed_paths
        assert!(matches!(
            check_write_path(&contract, "src/api/secrets.rs"),
            ContractVerdict::Deny(msg) if msg.contains("forbidden_paths")
        ));
        assert!(matches!(
            check_write_path(&contract, "Cargo.lock"),
            ContractVerdict::Deny(msg) if msg.contains("Cargo.lock")
        ));
        assert!(matches!(
            check_write_path(&contract, "crates/sub/Cargo.lock"),
            ContractVerdict::Deny(msg) if msg.contains("Cargo.lock")
        ));

        // Outside allowed_paths -> Ask
        assert!(matches!(
            check_write_path(&contract, "src/other/mod.rs"),
            ContractVerdict::Ask(msg) if msg.contains("allowed_paths")
        ));
        // Traversal out of allowed_paths -> Ask (never fooled by `..`)
        assert!(matches!(
            check_write_path(&contract, "src/api/../../README.md"),
            ContractVerdict::Ask(_)
        ));
        // Outside-workspace paths never match relative allowed_paths
        let wildcard = TaskContract {
            outcome: "Workspace only".into(),
            allowed_paths: vec!["**".into()],
            ..Default::default()
        };
        assert_eq!(
            check_write_path(&wildcard, "src/lib.rs"),
            ContractVerdict::Allow
        );
        assert!(matches!(
            check_write_path(&wildcard, "/etc/passwd"),
            ContractVerdict::Ask(_)
        ));
        assert!(matches!(
            check_write_path(&wildcard, "../escape.rs"),
            ContractVerdict::Ask(_)
        ));
    }

    /// F26: a single `*` must not cross `/`; `**` still spans segments.
    #[test]
    fn single_star_glob_stays_within_one_path_segment() {
        assert!(path_glob_match("src/*.rs", "src/a.rs"));
        assert!(!path_glob_match("src/*.rs", "src/a/b.rs"));
        assert!(!path_glob_match("src/*.rs", "src/auth/internal/secrets.rs"));

        // `**` patterns keep spanning directories (and match zero of them)
        assert!(path_glob_match("src/**/*.rs", "src/a.rs"));
        assert!(path_glob_match(
            "src/**/*.rs",
            "src/auth/internal/secrets.rs"
        ));
        assert!(path_glob_match("src/**", "src/auth/internal/secrets.rs"));
        assert!(path_glob_match("src/", "src/auth/internal/secrets.rs"));
        assert!(path_glob_match("**/Cargo.toml", "Cargo.toml"));
        assert!(path_glob_match("**/Cargo.toml", "crates/a/Cargo.toml"));

        // `*` still matches freely within its own segment; `?` too
        assert!(path_glob_match("src/au*.rs", "src/auth.rs"));
        assert!(!path_glob_match("src/au*.rs", "src/au/x.rs"));
        assert!(path_glob_match("src/a?c.rs", "src/abc.rs"));
        assert!(!path_glob_match("src/a?c.rs", "src/a/c.rs"));
    }

    /// Adjacent `**` pattern segments collapse to one `**`: the match
    /// semantics are identical (`**` already spans any number of
    /// segments) and the dedup keeps backtracking linear instead of
    /// exponential on deep-nested patterns.
    #[test]
    fn adjacent_doublestar_segments_dedup_to_keep_matching_linear() {
        // semantics: `**/**` ≡ `**`, matching zero directories too
        assert!(path_glob_match("src/**/**/x.rs", "src/x.rs"));
        assert!(path_glob_match("src/**/**/x.rs", "src/a/x.rs"));
        assert!(path_glob_match("src/**/**/x.rs", "src/a/b/c/x.rs"));
        assert!(path_glob_match("**/**/Cargo.toml", "crates/a/Cargo.toml"));
        assert!(!path_glob_match("src/**/**/x.rs", "src/other.rs"));
        // deep-nested `**` pattern against a deep path: without the
        // adjacent-`**` dedup every extra `**` multiplies the branch
        // factor (binomial backtracking) — this match would effectively
        // hang the contract gate
        let pat = "**/**/**/**/**/**/**/**/**/**/**/**/target.rs";
        let path = "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/target.rs";
        assert!(path_glob_match(pat, path));
        // a trailing `/` prefix expands to `**/**`; still matches
        assert!(path_glob_match("src/**/", "src/auth/internal/secrets.rs"));
    }

    #[test]
    fn check_human_approval_matches_tool_globs_and_arg_patterns() {
        let contract = TaskContract {
            outcome: "Safe deploy".into(),
            require_human_approval: vec!["github__*".into(), "bash:git push*".into()],
            ..Default::default()
        };
        assert!(check_human_approval(&contract, "github__create_pr", "{}").is_some());
        assert!(check_human_approval(&contract, "bash", "git push origin main").is_some());
        assert!(check_human_approval(&contract, "bash", "cargo test").is_none());
        assert!(check_human_approval(&contract, "read", "src/lib.rs").is_none());
    }

    #[test]
    fn format_prompt_block_renders_concisely() {
        let contract = TaskContract {
            outcome: "Fix bug #42".into(),
            allowed_paths: vec!["src/**".into()],
            forbidden_paths: vec!["Cargo.lock".into()],
            max_diff_lines: Some(60),
            verify: Some("cargo test".into()),
            require_human_approval: vec!["bash".into()],
        };
        let block = format_prompt_block(&contract);
        assert!(block.starts_with("<task-contract>\n"), "{block}");
        assert!(block.ends_with("</task-contract>"), "{block}");
        assert!(block.contains("outcome: Fix bug #42\n"), "{block}");
        assert!(block.contains("allowed_paths: src/**\n"), "{block}");
        assert!(block.contains("forbidden_paths: Cargo.lock\n"), "{block}");
        assert!(block.contains("max_diff_lines: 60\n"), "{block}");
        assert!(block.contains("verify: cargo test\n"), "{block}");
        assert!(block.contains("require_human_approval: bash\n"), "{block}");

        let minimal = TaskContract {
            outcome: "Minimal".into(),
            ..Default::default()
        };
        let min_block = format_prompt_block(&minimal);
        assert_eq!(
            min_block,
            "<task-contract>\noutcome: Minimal\n</task-contract>"
        );
    }

    #[test]
    fn load_contract_reads_toml_and_markdown_files() {
        let dir = std::env::temp_dir().join(format!("ka-contract-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let toml_path = dir.join("task.toml");
        std::fs::write(
            &toml_path,
            "outcome = \"From TOML\"\nallowed_paths = [\"src/**\"]\n",
        )
        .unwrap();
        let c1 = load_contract(&toml_path).expect("load .toml");
        assert_eq!(c1.outcome, "From TOML");

        let md_path = dir.join("task.md");
        std::fs::write(
            &md_path,
            "+++\noutcome = \"From MD\"\nforbidden_paths = [\".env\"]\n+++\nNotes\n",
        )
        .unwrap();
        let c2 = load_contract(&md_path).expect("load .md");
        assert_eq!(c2.outcome, "From MD");
        assert_eq!(c2.forbidden_paths, vec![".env"]);

        assert!(load_contract(&dir.join("missing.toml")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
