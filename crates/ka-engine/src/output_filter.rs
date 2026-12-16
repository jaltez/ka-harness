//! Data-driven deterministic shell output compaction (`output_filters.toml`).
//!
//! When a passing (`exit 0`) `bash` command produces verbose output matching a
//! built-in profile in `output_filters.toml`, this filter collapses repetitive
//! noise (e.g. `Compiling ...`, passing test rows, git hint lines) while
//! keeping summaries, warnings, errors, and head/tail context. The caller parks
//! the full redacted raw output in `spill://` and prepends a concise 1-line
//! `<output-filter ...>` header pointing to it.

use std::borrow::Cow;
use std::sync::LazyLock;

use serde::Deserialize;

const FILTERS_TOML: &str = include_str!("output_filters.toml");

const fn default_min_lines() -> usize {
    25
}

const fn default_max_lines() -> usize {
    60
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilterFile {
    filters: Vec<Filter>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Filter {
    name: String,
    command_prefixes: Vec<String>,
    #[serde(default = "default_min_lines")]
    min_lines: usize,
    #[serde(default)]
    keep_prefixes: Vec<String>,
    #[serde(default)]
    keep_contains: Vec<String>,
    #[serde(default)]
    drop_prefixes: Vec<String>,
    #[serde(default)]
    drop_contains: Vec<String>,
    #[serde(default)]
    dedup_consecutive: bool,
    #[serde(default = "default_max_lines")]
    max_lines: usize,
}

/// Compacted output produced by [`compress`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedOutput {
    /// Filtered output body (ANSI-stripped, noise collapsed/capped).
    pub text: String,
    /// Profile name from `output_filters.toml`.
    pub filter_name: &'static str,
    /// Line count of the ANSI-stripped raw output.
    pub raw_lines: usize,
    /// Line count of `text`.
    pub kept_lines: usize,
    /// Byte length of the ANSI-stripped raw output.
    pub raw_bytes: usize,
    /// Byte length of `text`.
    pub kept_bytes: usize,
}

impl CompressedOutput {
    /// Format the 1-line `<output-filter ...>` metadata header.
    pub fn header(&self, spill_ptr: Option<&str>) -> String {
        match spill_ptr {
            Some(ptr) => format!(
                "<output-filter profile=\"{}\" lines=\"{}->{}\" raw=\"{ptr}\">",
                self.filter_name, self.raw_lines, self.kept_lines
            ),
            None => format!(
                "<output-filter profile=\"{}\" lines=\"{}->{}\">",
                self.filter_name, self.raw_lines, self.kept_lines
            ),
        }
    }

    /// Render the `<output-filter ...>` header line followed by the filtered
    /// output body.
    pub fn render(&self, spill_ptr: Option<&str>) -> String {
        format!("{}\n{}", self.header(spill_ptr), self.text)
    }
}

static FILTERS: LazyLock<Vec<Filter>> = LazyLock::new(|| {
    toml::from_str::<FilterFile>(FILTERS_TOML)
        .map(|f| f.filters)
        .unwrap_or_default()
});

fn load_filters() -> &'static [Filter] {
    FILTERS.as_slice()
}

/// Compress verbose output of a passing bash command using embedded
/// `output_filters.toml` profiles.
///
/// Returns `None` when:
/// - `command` does not match any profile (or contains a shell pipeline /
///   compound list after stripping leading `cd ... &&` and env assignments),
/// - the ANSI-stripped output has fewer than `filter.min_lines` lines, or
/// - the filtered output does not save at least 25% bytes.
pub fn compress(command: &str, raw_output: &str) -> Option<CompressedOutput> {
    let filter = match_filter(command)?;

    let clean: Cow<'_, str> = if raw_output.contains('\x1b') || raw_output.contains('\r') {
        let stripped = crate::hands::bash::strip_ansi(raw_output);
        Cow::Owned(crate::hands::bash::collapse_cr(&stripped))
    } else {
        Cow::Borrowed(raw_output)
    };

    let raw_bytes = clean.len();
    if raw_bytes == 0 {
        return None;
    }
    let raw_lines = clean.lines().count();
    if raw_lines < filter.min_lines {
        return None;
    }

    let mut kept: Vec<LineEntry> = Vec::new();
    let mut dropped_count: usize = 0;

    for line in clean.lines() {
        let trimmed = line.trim_end();
        let lead = trimmed.trim_start();
        if lead.is_empty() {
            if kept.last().is_some_and(|e| !e.text.is_empty()) {
                kept.push(LineEntry {
                    text: String::new(),
                    high_signal: false,
                });
            }
            continue;
        }

        let is_keep = filter
            .keep_prefixes
            .iter()
            .any(|p| lead.starts_with(p.as_str()) || trimmed.starts_with(p.as_str()))
            || filter
                .keep_contains
                .iter()
                .any(|tok| trimmed.contains(tok.as_str()));

        let is_drop = !is_keep
            && (filter
                .drop_prefixes
                .iter()
                .any(|p| lead.starts_with(p.as_str()) || trimmed.starts_with(p.as_str()))
                || filter
                    .drop_contains
                    .iter()
                    .any(|tok| trimmed.contains(tok.as_str())));

        if is_drop {
            dropped_count += 1;
            continue;
        }

        kept.push(LineEntry {
            text: cap_line(trimmed),
            high_signal: is_keep,
        });
    }

    while kept.last().is_some_and(|e| e.text.is_empty()) {
        kept.pop();
    }

    if kept.is_empty() && dropped_count > 0 {
        kept.push(LineEntry {
            text: format!("[{dropped_count} lines filtered]"),
            high_signal: false,
        });
    }

    if filter.dedup_consecutive {
        kept = dedup_consecutive_lines(kept);
    }

    let final_lines = cap_entries(kept, filter.max_lines);
    let kept_lines = final_lines.len();
    let text = final_lines.join("\n");
    let kept_bytes = text.len();

    // Require at least 25% byte savings so already-compact outputs pass verbatim.
    if kept_bytes.saturating_mul(4) > raw_bytes.saturating_mul(3) {
        return None;
    }

    Some(CompressedOutput {
        text,
        filter_name: filter.name.as_str(),
        raw_lines,
        kept_lines,
        raw_bytes,
        kept_bytes,
    })
}

#[derive(Debug, Clone)]
struct LineEntry {
    text: String,
    high_signal: bool,
}

fn cap_line(line: &str) -> String {
    let cap = crate::hands::bash::LINE_CAP;
    if line.chars().count() > cap {
        let cut: String = line.chars().take(cap).collect();
        format!("{cut}…")
    } else {
        line.to_string()
    }
}

fn dedup_consecutive_lines(entries: Vec<LineEntry>) -> Vec<LineEntry> {
    let mut out: Vec<LineEntry> = Vec::with_capacity(entries.len());
    let mut iter = entries.into_iter().peekable();
    while let Some(mut cur) = iter.next() {
        if cur.text.is_empty() {
            out.push(cur);
            continue;
        }
        let mut count: usize = 1;
        while let Some(next) = iter.peek() {
            if next.text == cur.text {
                cur.high_signal |= next.high_signal;
                count += 1;
                iter.next();
            } else {
                break;
            }
        }
        if count > 1 {
            cur.text = format!("{} (×{count})", cur.text);
        }
        out.push(cur);
    }
    out
}

fn cap_entries(entries: Vec<LineEntry>, max_lines: usize) -> Vec<String> {
    let cap = max_lines.max(6);
    let len = entries.len();
    if len <= cap {
        return entries.into_iter().map(|e| e.text).collect();
    }

    let budget = cap - 1;
    let head = ((budget * 2) / 3).max(1);
    let tail = (budget - head).max(1);
    let mid_start = head;
    let mid_end = len - tail;

    let mid_high_count = (mid_start..mid_end)
        .filter(|&i| entries[i].high_signal)
        .count();

    // Preserve a small number of isolated high-signal middle lines (such as a
    // warning or unhealthy container) while strictly honoring `cap`. When many
    // middle lines are high-signal (e.g. `git status` with 80 modified files),
    // use clean head + tail truncation.
    let max_mid_keep = cap / 4;
    if mid_high_count > 0 && mid_high_count <= max_mid_keep && cap >= 8 {
        let slots_for_mid = mid_high_count + 2;
        let remaining = cap.saturating_sub(slots_for_mid);
        let adj_head = ((remaining * 2) / 3).max(1);
        let adj_tail = remaining.saturating_sub(adj_head).max(1);
        let tail_start = len - adj_tail;

        let mid_indices: Vec<usize> = (adj_head..tail_start)
            .filter(|&i| entries[i].high_signal)
            .collect();

        if !mid_indices.is_empty() && adj_head + mid_indices.len() + 2 + adj_tail <= cap {
            let mut out = Vec::with_capacity(cap);
            for e in &entries[..adj_head] {
                out.push(e.text.clone());
            }
            let first_mid = mid_indices[0];
            let omitted_before = first_mid - adj_head;
            let total_mid_omitted = (tail_start - adj_head) - mid_indices.len();
            if omitted_before > 0 {
                out.push(format!("... ({omitted_before} lines omitted) ..."));
            }
            for &idx in &mid_indices {
                out.push(entries[idx].text.clone());
            }
            let omitted_after = total_mid_omitted.saturating_sub(omitted_before);
            if omitted_after > 0 {
                out.push(format!("... ({omitted_after} lines omitted) ..."));
            }
            for e in &entries[tail_start..] {
                out.push(e.text.clone());
            }
            return out;
        }
    }

    let omitted = mid_end - mid_start;
    let mut out = Vec::with_capacity(cap);
    for e in &entries[..head] {
        out.push(e.text.clone());
    }
    out.push(format!("... ({omitted} lines omitted) ..."));
    for e in &entries[mid_end..] {
        out.push(e.text.clone());
    }
    out
}

fn match_filter(command: &str) -> Option<&'static Filter> {
    let norm = normalize_command(command)?;
    load_filters().iter().find(|f| {
        f.command_prefixes
            .iter()
            .any(|prefix| matches_prefix(&norm, prefix))
    })
}

fn matches_prefix(norm_cmd: &str, prefix: &str) -> bool {
    if let Some(rest) = norm_cmd.strip_prefix(prefix) {
        rest.is_empty() || rest.starts_with(' ')
    } else {
        false
    }
}

/// Normalize a bash command line for profile matching:
/// - peel leading `cd <dir> &&` prefixes,
/// - peel leading `env`, `time`, `command`, and `KEY=VALUE` assignments,
/// - normalize `cargo +<toolchain> ...` and `git -C <dir> ...` / `git --no-pager ...`,
/// - collapse unquoted whitespace runs to single spaces, and
/// - return `None` if an unquoted pipe or compound operator (`|`, `;`, `&&`, `||`)
///   remains (so user pipelines and multi-command chains pass untouched).
fn normalize_command(command: &str) -> Option<String> {
    // Simple `&&` chains (e.g. `cd foo && cargo test`): filter the final
    // command (compress is only called on exit-0 runs). Any pipe,
    // redirect, `;`, or background `&` disqualifies the chain.
    let segments = split_simple_and_chain(command)?;
    let last = segments.last().copied()?.trim();
    let mut s = last;

    // Peel leading `cd <dir> && ...` (for any caller that passes a chain
    // through the legacy path)
    while let Some(after_cd) = strip_cd_and_prefix(s) {
        s = after_cd.trim_start();
    }

    // Reject commands with remaining unquoted pipes or compound operators
    if has_unquoted_shell_operator(s) {
        return None;
    }

    // Peel leading `env`, `time`, `command`, and `KEY=VALUE` env assignments
    loop {
        let next = peel_leading_wrapper(s);
        if next.len() == s.len() {
            break;
        }
        s = next.trim_start();
    }

    if s.is_empty() {
        return None;
    }

    let mut collapsed = collapse_unquoted_whitespace(s);

    // Strip `cargo +<toolchain> ` so `cargo +nightly test` matches `cargo test`
    if let Some(rest) = collapsed.strip_prefix("cargo +") {
        if let Some(space) = rest.find(' ') {
            collapsed = format!("cargo {}", rest[space + 1..].trim_start());
        }
    }

    // Strip `git --no-pager ` and `git -C <dir> ` so they match `git <subcmd>`
    loop {
        if let Some(rest) = collapsed.strip_prefix("git --no-pager ") {
            collapsed = format!("git {}", rest.trim_start());
        } else if let Some(rest) = collapsed.strip_prefix("git -C ") {
            let after_dir = skip_shell_token(rest).trim_start();
            if after_dir.is_empty() {
                break;
            }
            collapsed = format!("git {after_dir}");
        } else {
            break;
        }
    }

    Some(collapsed)
}

/// Split a simple `&&`-separated chain into top-level segments. Returns
/// `None` when any unquoted pipe, redirect, semicolon, subshell, or
/// single-`&` operator appears anywhere in the line.
fn split_simple_and_chain(s: &str) -> Option<Vec<&str>> {
    let bytes = s.as_bytes();
    let mut segments = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                segments.push(&s[start..i]);
                i += 2;
                start = i;
            }
            b'|' | b';' | b'<' | b'>' | b'&' | b'(' | b')' | b'`' => return None,
            _ => i += 1,
        }
    }
    if in_single || in_double {
        return None;
    }
    segments.push(&s[start..]);
    if segments.iter().any(|seg| seg.trim().is_empty()) {
        return None;
    }
    Some(segments)
}

fn strip_cd_and_prefix(s: &str) -> Option<&str> {
    let rest = s.strip_prefix("cd")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                return Some(&s[i + 2..]);
            }
            b'|' | b';' => return None,
            _ => i += 1,
        }
    }
    None
}

fn has_unquoted_shell_operator(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b'|' | b';' => return true,
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => return true,
            _ => i += 1,
        }
    }
    false
}

fn peel_leading_wrapper(s: &str) -> &str {
    for kw in ["env", "time", "command"] {
        if let Some(rest) = s.strip_prefix(kw) {
            if rest.starts_with(char::is_whitespace) {
                return rest;
            }
        }
    }

    // Check for `KEY=VALUE` assignment token at start
    let after = skip_shell_token(s);
    let token_len = s.len() - after.len();
    let token = &s[..token_len];
    if let Some(eq) = token.find('=') {
        let key = &token[..eq];
        let valid_key = !key.is_empty()
            && key.bytes().enumerate().all(|(idx, b)| {
                b.is_ascii_alphabetic() || b == b'_' || (idx > 0 && b.is_ascii_digit())
            });
        if valid_key && after.starts_with(char::is_whitespace) {
            return after;
        }
    }

    s
}

fn skip_shell_token(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'\\' if i + 1 < bytes.len() => i += 2,
            b'\'' => {
                in_single = true;
                i += 1;
            }
            b'"' => {
                in_double = true;
                i += 1;
            }
            b if b.is_ascii_whitespace() => break,
            _ => i += 1,
        }
    }
    &s[i..]
}

fn collapse_unquoted_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_space = false;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if in_single {
            if c == '\'' {
                in_single = false;
            }
            out.push(c);
            prev_space = false;
            continue;
        }
        if in_double {
            if c == '\\' {
                out.push(c);
                if let Some(next) = chars.next() {
                    out.push(next);
                }
                prev_space = false;
                continue;
            }
            if c == '"' {
                in_double = false;
            }
            out.push(c);
            prev_space = false;
            continue;
        }
        match c {
            '\\' => {
                out.push(c);
                if let Some(next) = chars.next() {
                    out.push(next);
                }
                prev_space = false;
            }
            '\'' => {
                in_single = true;
                out.push(c);
                prev_space = false;
            }
            '"' => {
                in_double = true;
                out.push(c);
                prev_space = false;
            }
            c if c.is_ascii_whitespace() => {
                if !prev_space && !out.is_empty() {
                    out.push(' ');
                    prev_space = true;
                }
            }
            _ => {
                out.push(c);
                prev_space = false;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::collections::HashSet;

    use super::*;

    #[test]
    fn embedded_filters_parse_strictly_with_at_least_eight_profiles() {
        let parsed: FilterFile =
            toml::from_str(FILTERS_TOML).expect("embedded output_filters.toml must parse strictly");
        assert!(
            parsed.filters.len() >= 8,
            "expected at least 8 built-in profiles, got {}",
            parsed.filters.len()
        );
        let mut names = HashSet::new();
        for f in &parsed.filters {
            assert!(!f.name.is_empty());
            assert!(names.insert(f.name.as_str()), "duplicate filter {}", f.name);
            assert!(
                !f.command_prefixes.is_empty(),
                "filter {} must have command_prefixes",
                f.name
            );
            assert!(f.min_lines > 0, "filter {} min_lines must be > 0", f.name);
            assert!(f.max_lines >= 6, "filter {} max_lines must be >= 6", f.name);
        }
        assert_eq!(load_filters().len(), parsed.filters.len());
    }

    #[test]
    fn unknown_toml_field_is_rejected() {
        let bad = r#"
[[filters]]
name = "bad"
command_prefixes = ["echo"]
bogus_knob = true
"#;
        assert!(toml::from_str::<FilterFile>(bad).is_err());
    }

    #[test]
    fn cargo_test_120_passing_tests_compresses_at_least_60_percent() {
        let mut raw = String::new();
        for i in 0..15 {
            raw.push_str(&format!("   Compiling dep-{i} v0.1.0\n"));
        }
        raw.push_str("    Finished `test` profile [unoptimized + debuginfo] target(s) in 2.1s\n");
        raw.push_str("     Running unittests src/lib.rs (target/debug/deps/ka_engine-1234)\n\n");
        raw.push_str("running 120 tests\n");
        for i in 0..120 {
            raw.push_str(&format!(
                "test module::tests::case_{i:03}_passes_cleanly ... ok\n"
            ));
        }
        raw.push_str(
            "\ntest result: ok. 120 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.42s\n",
        );

        let comp = compress("cargo test -p ka-engine", &raw).expect("cargo test should compress");
        assert_eq!(comp.filter_name, "cargo_test");
        assert!(
            comp.text.contains("test result: ok. 120 passed; 0 failed"),
            "{}",
            comp.text
        );
        assert!(comp.text.contains("running 120 tests"), "{}", comp.text);
        assert!(
            !comp.text.contains("case_050_passes_cleanly"),
            "passing test lines should be dropped: {}",
            comp.text
        );
        assert!(
            !comp.text.contains("Compiling dep-"),
            "compiling noise should be dropped: {}",
            comp.text
        );
        // >= 60% byte compression
        assert!(
            comp.kept_bytes * 100 <= comp.raw_bytes * 40,
            "expected >= 60% reduction, raw={} kept={}",
            comp.raw_bytes,
            comp.kept_bytes
        );

        let rendered = comp.render(Some("spill://abc-1"));
        assert!(
            rendered.starts_with(&format!(
                "<output-filter profile=\"cargo_test\" lines=\"{}->{}\" raw=\"spill://abc-1\">\n",
                comp.raw_lines, comp.kept_lines
            )),
            "{rendered}"
        );
    }

    #[test]
    fn cargo_build_collapses_compiling_noise_and_keeps_warnings_and_finished() {
        let mut raw = String::new();
        for i in 0..80 {
            raw.push_str(&format!(
                "\x1b[1;32m   Compiling\x1b[0m crate-{i:02} v1.0.{i}\n"
            ));
        }
        raw.push_str("\x1b[1;33mwarning\x1b[0m: unused variable: `alpha_token`\n");
        raw.push_str(" --> crates/ka-engine/src/demo.rs:14:9\n");
        raw.push_str("    Finished `dev` profile [unoptimized + debuginfo] target(s) in 5.2s\n");

        let comp = compress("RUST_LOG=info cargo build --workspace", &raw)
            .expect("cargo build should compress");
        assert_eq!(comp.filter_name, "cargo_build");
        assert!(
            comp.text
                .contains("warning: unused variable: `alpha_token`"),
            "{}",
            comp.text
        );
        assert!(
            comp.text.contains("--> crates/ka-engine/src/demo.rs:14:9"),
            "{}",
            comp.text
        );
        assert!(
            comp.text.contains("Finished `dev` profile"),
            "{}",
            comp.text
        );
        assert!(!comp.text.contains("Compiling crate-"), "{}", comp.text);
        assert!(!comp.text.contains('\x1b'), "ANSI must be stripped");
    }

    #[test]
    fn git_status_drops_hints_and_caps_long_file_lists() {
        let mut raw = String::from(
            "On branch main\n\
             Your branch is ahead of 'origin/main' by 1 commit.\n\
               (use \"git push\" to publish your local commits)\n\n\
             Changes not staged for commit:\n\
               (use \"git add <file>...\" to update what will be committed)\n\
               (use \"git restore <file>...\" to discard changes in working directory)\n",
        );
        for i in 0..90 {
            raw.push_str(&format!(
                "\tmodified:   crates/ka-engine/src/file_{i:03}.rs\n"
            ));
        }

        let comp = compress("git status", &raw).expect("verbose git status should compress");
        assert_eq!(comp.filter_name, "git_status");
        assert!(comp.text.contains("On branch main"), "{}", comp.text);
        assert!(
            !comp.text.contains("(use \"git "),
            "hint lines should be dropped: {}",
            comp.text
        );
        assert!(comp.text.contains("lines omitted"), "{}", comp.text);
        assert!(
            comp.text.contains("file_089.rs"),
            "tail kept: {}",
            comp.text
        );
        assert!(comp.kept_lines <= 40, "kept_lines={}", comp.kept_lines);
    }

    #[test]
    fn git_log_filters_trailers_and_caps_long_history() {
        let mut raw = String::new();
        for i in 0..40 {
            raw.push_str(&format!(
                "commit {:040x}\nAuthor: Dev <dev@example.com>\nDate:   Sat Dec 13 10:00:00 2026 +0000\n\n    feat: change {i}\n    Signed-off-by: Dev <dev@example.com>\n\n",
                i + 1
            ));
        }

        let comp = compress("git -C /tmp/repo log", &raw).expect("verbose git log should compress");
        assert_eq!(comp.filter_name, "git_log");
        assert!(comp.text.contains("feat: change 0"), "{}", comp.text);
        assert!(comp.text.contains("feat: change 39"), "{}", comp.text);
        assert!(!comp.text.contains("Signed-off-by:"), "{}", comp.text);
        assert!(comp.kept_lines <= 35, "kept_lines={}", comp.kept_lines);
    }

    #[test]
    fn pytest_drops_passing_rows_and_keeps_summary() {
        let mut raw = String::from(
            "============================= test session starts ==============================\n\
             collected 80 items\n\n",
        );
        for i in 0..80 {
            raw.push_str(&format!(
                "tests/test_suite.py::test_case_{i:02} PASSED                                [ {:3}%]\n",
                (i * 100) / 80
            ));
        }
        raw.push_str(
            "============================== 80 passed in 1.12s ==============================\n",
        );

        let comp = compress("pytest -v", &raw).expect("verbose pytest should compress");
        assert_eq!(comp.filter_name, "pytest");
        assert!(comp.text.contains("collected 80 items"), "{}", comp.text);
        assert!(comp.text.contains("80 passed in 1.12s"), "{}", comp.text);
        assert!(!comp.text.contains("test_case_40"), "{}", comp.text);
    }

    #[test]
    fn go_test_drops_run_and_pass_rows_and_keeps_package_summary() {
        let mut raw = String::new();
        for i in 0..60 {
            raw.push_str(&format!("=== RUN   TestAlpha{i:02}\n"));
            raw.push_str(&format!("--- PASS: TestAlpha{i:02} (0.00s)\n"));
        }
        raw.push_str("PASS\n");
        raw.push_str("ok  \tgithub.com/org/repo/pkg/core\t0.142s\n");

        let comp = compress("go test -v ./...", &raw).expect("verbose go test should compress");
        assert_eq!(comp.filter_name, "go_test");
        assert!(comp.text.contains("PASS"), "{}", comp.text);
        assert!(
            comp.text.contains("ok  \tgithub.com/org/repo/pkg/core"),
            "{}",
            comp.text
        );
        assert!(!comp.text.contains("=== RUN"), "{}", comp.text);
        assert!(!comp.text.contains("--- PASS:"), "{}", comp.text);
    }

    #[test]
    fn docker_ps_preserves_isolated_unhealthy_middle_row() {
        let mut raw = String::from(
            "CONTAINER ID   IMAGE          COMMAND   CREATED       STATUS          PORTS     NAMES\n",
        );
        for i in 0..70 {
            if i == 35 {
                raw.push_str(
                    "deadbeef0035   worker:latest  \"run\"     2 hours ago   Up 2 hours (Unhealthy)   worker-35\n",
                );
            } else {
                raw.push_str(&format!(
                    "abc1234500{i:02}   nginx:latest   \"nginx\"   2 hours ago   Up 2 hours      80/tcp    web-{i:02}\n"
                ));
            }
        }

        let comp = compress("docker ps", &raw).expect("verbose docker ps should compress");
        assert_eq!(comp.filter_name, "docker_ps");
        assert!(comp.text.contains("CONTAINER ID"), "{}", comp.text);
        assert!(
            comp.text.contains("worker-35"),
            "middle unhealthy row must be preserved: {}",
            comp.text
        );
        assert!(comp.kept_lines <= 35, "kept_lines={}", comp.kept_lines);
    }

    #[test]
    fn dedup_consecutive_collapses_repeated_lines() {
        let mut raw = String::new();
        for _ in 0..40 {
            raw.push_str("retrying connection to registry...\n");
        }
        raw.push_str("    Finished `dev` profile in 3.0s\n");

        let comp = compress("cargo check", &raw).expect("repeated lines should compress");
        assert!(
            comp.text
                .contains("retrying connection to registry... (×40)"),
            "{}",
            comp.text
        );
        assert!(
            comp.text.contains("Finished `dev` profile"),
            "{}",
            comp.text
        );
    }

    #[test]
    fn short_output_and_pipelines_and_unknown_commands_pass_verbatim() {
        // Below min_lines
        let short = "running 3 tests\ntest a ... ok\ntest b ... ok\ntest result: ok. 2 passed\n";
        assert!(compress("cargo test", short).is_none());

        // Unknown command
        let verbose: String = (0..100).map(|i| format!("line {i}\n")).collect();
        assert!(compress("seq 1 100", &verbose).is_none());

        // Piped command must not be filtered
        let mut cargo_out = String::new();
        for i in 0..60 {
            cargo_out.push_str(&format!("test t_{i} ... ok\n"));
        }
        cargo_out.push_str("test result: ok. 60 passed; 0 failed\n");
        assert!(compress("cargo test | grep t_1", &cargo_out).is_none());

        // cd wrapper + env var still matches
        assert!(
            compress(
                "cd crates/ka-engine && RUST_LOG=warn cargo test",
                &cargo_out
            )
            .is_some()
        );
    }

    #[test]
    fn git_diff_stat_npm_and_ls_long_compact_cleanly() {
        // git diff --stat keeps bottom summary line
        let mut diff_stat = String::new();
        for i in 0..80 {
            diff_stat.push_str(&format!(
                " crates/ka-engine/src/mod_{i:02}.rs | 12 ++++++------\n"
            ));
        }
        diff_stat.push_str(" 80 files changed, 480 insertions(+), 480 deletions(-)\n");
        let comp = compress("git diff --stat main", &diff_stat).expect("git diff --stat compacts");
        assert_eq!(comp.filter_name, "git_diff_stat");
        assert!(comp.text.contains("80 files changed, 480 insertions(+)"));
        assert!(comp.kept_lines <= 35);

        // npm test drops passing checkmarks and keeps summary
        let mut npm_out = String::new();
        for i in 0..60 {
            npm_out.push_str(&format!("  ✓ handles case {i:02} (2 ms)\n"));
        }
        npm_out.push_str("Test Suites: 3 passed, 3 total\n");
        npm_out.push_str("Tests:       60 passed, 60 total\n");
        let comp = compress("npm test", &npm_out).expect("npm test compacts");
        assert_eq!(comp.filter_name, "npm_yarn_pnpm");
        assert!(comp.text.contains("Tests:       60 passed, 60 total"));
        assert!(!comp.text.contains("handles case 30"));

        // ls -la keeps total header and head/tail entries
        let mut ls_out = String::from("total 4096\n");
        for i in 0..80 {
            ls_out.push_str(&format!(
                "-rw-r--r-- 1 user group 1024 Dec 13 10:00 file_{i:03}.rs\n"
            ));
        }
        let comp = compress("ls -la crates/ka-engine/src", &ls_out).expect("ls -la compacts");
        assert_eq!(comp.filter_name, "ls_long");
        assert!(comp.text.contains("total 4096"));
        assert!(comp.text.contains("file_079.rs"));
        assert!(comp.kept_lines <= 35);
    }

    #[test]
    fn skips_when_savings_below_25_percent() {
        // 30 distinct ls -l lines (above min_lines=25, below max_lines=35): nothing dropped -> 0% saved
        let mut ls_out = String::from("total 128\n");
        for i in 0..29 {
            ls_out.push_str(&format!(
                "-rw-r--r-- 1 user group 1024 Dec 13 10:00 entry_{i:02}.rs\n"
            ));
        }
        assert!(compress("ls -l", &ls_out).is_none());
    }

    #[test]
    fn header_omits_raw_when_not_spilled() {
        let comp = CompressedOutput {
            text: "ok".into(),
            filter_name: "cargo_test",
            raw_lines: 100,
            kept_lines: 1,
            raw_bytes: 5000,
            kept_bytes: 2,
        };
        assert_eq!(
            comp.header(None),
            "<output-filter profile=\"cargo_test\" lines=\"100->1\">"
        );
        assert_eq!(
            comp.header(Some("spill://1-2")),
            "<output-filter profile=\"cargo_test\" lines=\"100->1\" raw=\"spill://1-2\">"
        );
    }

    #[test]
    fn new_dev_tool_profiles_parse_and_compress() {
        let names: HashSet<&str> = load_filters().iter().map(|f| f.name.as_str()).collect();
        for required in [
            "docker_build",
            "make_cmake_ninja",
            "tsc_eslint_biome",
            "ruff_mypy_uv",
            "kubectl_terraform",
            "git_diff",
            "gh_cli",
        ] {
            assert!(names.contains(required), "missing profile {required}");
        }
        let cases: [(&str, &str, &str); 7] = [
            (
                "docker_build",
                "docker build .",
                "#1 CACHED\nERROR: failed to solve: boom\n",
            ),
            (
                "make_cmake_ninja",
                "make all",
                "[ 10%] Building CXX object foo.cpp.o\nwarning: unused variable\n",
            ),
            (
                "tsc_eslint_biome",
                "tsc --noEmit",
                "src/a.ts(1,1): error TS2322: bad type\n",
            ),
            (
                "ruff_mypy_uv",
                "ruff check .",
                "src/a.py:1:1: error: unused import\nFound 1 error.\n",
            ),
            (
                "kubectl_terraform",
                "terraform plan",
                "still creating...\nPlan: 1 to add, 0 to change, 0 to destroy.\n",
            ),
            (
                "git_diff",
                "git diff",
                "diff --git a/a.rs b/a.rs\n@@ -1 +1 @@\n+added line\n",
            ),
            (
                "gh_cli",
                "gh pr list",
                "Showing 1 of 1 open pull request\n#12 Fix bug\n",
            ),
        ];
        for (name, cmd, keep) in cases {
            let mut raw = String::new();
            let noise_lines = if name == "git_diff" { 220 } else { 80 };
            for i in 0..noise_lines {
                let line = if name == "git_diff" {
                    format!(" context line {i} repeated noise\n")
                } else {
                    format!("noise line {i} that should be dropped\n")
                };
                raw.push_str(&line);
            }
            raw.push_str(keep);
            let comp = compress(cmd, &raw)
                .unwrap_or_else(|| panic!("profile {name} should compress its sample"));
            assert_eq!(comp.filter_name, name, "{comp:?}");
        }
    }

    #[test]
    fn simple_and_chain_filters_final_command_and_rejects_pipelines() {
        let mut raw = String::from("running 120 tests\n");
        for i in 0..120 {
            raw.push_str(&format!("test suite::case_{i:03} ... ok\n"));
        }
        raw.push_str("test result: ok. 120 passed; 0 failed\n");
        let comp = compress("cd sub && cargo test --workspace", &raw)
            .expect("final command in a simple && chain should match");
        assert_eq!(comp.filter_name, "cargo_test");
        let comp = compress("cargo build && cargo test", &raw)
            .expect("last command of simple && chain matches");
        assert_eq!(comp.filter_name, "cargo_test");
        assert!(
            compress("cargo test | tee log", &raw).is_none(),
            "pipelines never filter"
        );
        assert!(
            compress("cargo test > out.log", &raw).is_none(),
            "redirects never filter"
        );
    }
}
