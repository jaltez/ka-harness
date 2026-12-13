//! The edit hand: exact-match replacement, hash-anchored line-range ops, and
//! atomic multi-file batches — all guarded by the read ledger and snapshots.

use std::collections::HashSet;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use ka_dialect::ToolDialect;
use serde_json::{Map, Value, json};

use super::read::{line_hash, parse_line_anchor};
use super::{Hand, HandContext, HandDef, ToolOutput};

/// The edit tool.
pub struct EditHand;

/// Normalize model-emitted `edit` arguments into ka's canonical shape
/// (`path`/`old`/`new`/`replace_all`, `ops`, `edits`, or `patch`), returning
/// `(normalized_args, repairs)` where `repairs` records every alias rewrite
/// and stripped hallucinated key so repairs are never silent.
///
/// Unknown keys are stripped only when canonical keys for a valid edit mode
/// are present, so genuinely malformed calls keep their raw fields for clear
/// error reporting.
pub fn normalize_edit_args(args: &Value) -> (Value, Vec<String>) {
    let Some(obj) = args.as_object() else {
        return (args.clone(), Vec::new());
    };
    let mut repairs = Vec::new();
    let normalized = normalize_edit_obj(obj, "", true, &mut repairs);
    (Value::Object(normalized), repairs)
}

fn normalize_edit_obj(
    obj: &Map<String, Value>,
    prefix: &str,
    allow_top_level_modes: bool,
    repairs: &mut Vec<String>,
) -> Map<String, Value> {
    // Explicit nulls for optional args (strict mode requires every
    // property) are dropped silently: they are absence, not a repair.
    let mut map: Map<String, Value> = obj
        .iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    // Alias mapping (canonical key always wins if already present).
    if !map.contains_key("path") && map.get("file_path").is_some_and(Value::is_string) {
        if let Some(v) = map.remove("file_path") {
            map.insert("path".to_string(), v);
            repairs.push(format!("{prefix}alias:file_path->path"));
        }
    }
    if !map.contains_key("old") {
        for alias in ["old_string", "oldText", "old_content"] {
            if map.get(alias).is_some_and(Value::is_string) {
                if let Some(v) = map.remove(alias) {
                    map.insert("old".to_string(), v);
                    repairs.push(format!("{prefix}alias:{alias}->old"));
                }
                break;
            }
        }
    }
    if !map.contains_key("new") {
        for alias in ["new_string", "newText", "new_content"] {
            if map.get(alias).is_some_and(Value::is_string) {
                if let Some(v) = map.remove(alias) {
                    map.insert("new".to_string(), v);
                    repairs.push(format!("{prefix}alias:{alias}->new"));
                }
                break;
            }
        }
    }
    if !map.contains_key("replace_all") && map.get("replaceAll").is_some_and(Value::is_boolean) {
        if let Some(v) = map.remove("replaceAll") {
            map.insert("replace_all".to_string(), v);
            repairs.push(format!("{prefix}alias:replaceAll->replace_all"));
        }
    }

    // Recurse into batch entries (`edits[*]`) and anchored ops (`ops[*]`).
    if allow_top_level_modes {
        if let Some(Value::Array(items)) = map.get_mut("edits") {
            for (i, item) in items.iter_mut().enumerate() {
                if let Some(item_obj) = item.as_object() {
                    let item_prefix = format!("{prefix}edits[{i}].");
                    let norm = normalize_edit_obj(item_obj, &item_prefix, false, repairs);
                    *item = Value::Object(norm);
                }
            }
        }
    }
    if let Some(Value::Array(ops)) = map.get_mut("ops") {
        for (i, op_val) in ops.iter_mut().enumerate() {
            if let Some(op_obj) = op_val.as_object_mut() {
                let valid_op = match op_obj.get("op").and_then(Value::as_str) {
                    Some("replace") => {
                        op_obj.get("start").is_some_and(Value::is_string)
                            && op_obj.get("content").is_some_and(Value::is_string)
                    }
                    Some("insert_after") => {
                        op_obj.get("after").is_some_and(Value::is_string)
                            && op_obj.get("content").is_some_and(Value::is_string)
                    }
                    Some("delete") => op_obj.get("start").is_some_and(Value::is_string),
                    _ => false,
                };
                if valid_op {
                    const ALLOWED_OP: &[&str] = &["op", "start", "end", "after", "content"];
                    let mut extras: Vec<String> = op_obj
                        .keys()
                        .filter(|k| !ALLOWED_OP.contains(&k.as_str()))
                        .cloned()
                        .collect();
                    extras.sort();
                    for k in extras {
                        op_obj.remove(&k);
                        repairs.push(format!("{prefix}ops[{i}].stripped:{k}"));
                    }
                }
            }
        }
    }

    // Strip unknown/hallucinated keys ONLY when canonical keys for a valid
    // mode are present.
    let has_valid_edits = allow_top_level_modes
        && map
            .get("edits")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty() && arr.iter().all(is_valid_single_edit_obj));
    let has_valid_patch = allow_top_level_modes
        && map
            .get("patch")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty());
    let has_valid_ops = map
        .get("path")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
        && map
            .get("ops")
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty());
    let has_valid_exact = map
        .get("path")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
        && map.get("old").is_some_and(Value::is_string)
        && map.get("new").is_some_and(Value::is_string);

    let allowed: Option<&[&str]> = if has_valid_edits {
        Some(&["edits"])
    } else if has_valid_patch {
        Some(&["patch"])
    } else if has_valid_ops {
        Some(&["path", "ops"])
    } else if has_valid_exact {
        Some(&["path", "old", "new", "replace_all"])
    } else {
        None
    };

    if let Some(allowed) = allowed {
        let mut extras: Vec<String> = map
            .keys()
            .filter(|k| !allowed.contains(&k.as_str()))
            .cloned()
            .collect();
        extras.sort();
        for k in extras {
            map.remove(&k);
            repairs.push(format!("{prefix}stripped:{k}"));
        }
    }

    map
}

fn is_valid_single_edit_obj(v: &Value) -> bool {
    let Some(m) = v.as_object() else {
        return false;
    };
    let has_path = m
        .get("path")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    if !has_path {
        return false;
    }
    let has_ops = m
        .get("ops")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    let has_exact =
        m.get("old").is_some_and(Value::is_string) && m.get("new").is_some_and(Value::is_string);
    has_ops || has_exact
}

/// Return every file path targeted by an `edit` call: `edits[*].path` for
/// atomic multi-file batches, every file header in `patch` (Codex or unified
/// diff), or `[path]` / `[file_path]` for single-file mode. Empty when none
/// of those shapes is present.
pub fn target_paths(args: &Value) -> Vec<String> {
    if let Some(items) = args.get("edits").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            if let Some(p) = item
                .get("path")
                .or_else(|| item.get("file_path"))
                .and_then(Value::as_str)
            {
                out.push(p.to_string());
            }
        }
        return out;
    }
    if let Some(patch) = args.get("patch").and_then(Value::as_str) {
        return extract_patch_paths(patch);
    }
    args.get("path")
        .or_else(|| args.get("file_path"))
        .and_then(Value::as_str)
        .map(|p| vec![p.to_string()])
        .unwrap_or_default()
}

/// Compute a capped unified diff preview for an `edit` call without mutating
/// disk (used by the ask modal). Returns `None` if the arguments do not parse
/// cleanly or produce no change.
pub fn preview_diff(ctx: &HandContext, args: &Value) -> Option<String> {
    let (normalized, _) = normalize_edit_args(args);
    let specs = parse_file_specs(&normalized).ok()?;
    let mut parts: Vec<String> = Vec::new();
    let per_file_cap = if specs.len() > 1 { 12 } else { 24 };
    for spec in specs {
        let full = super::read::resolve(ctx, &spec.path);
        let old = std::fs::read_to_string(&full).ok()?;
        let (new, _) = compute_file_update(&full, &old, &spec.mode).ok()?;
        let diff = super::unified_diff(&spec.path, &old, &new, per_file_cap);
        if !diff.is_empty() {
            parts.push(diff);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

enum FileEditMode<'a> {
    Exact {
        old: &'a str,
        new: &'a str,
        replace_all: bool,
    },
    Anchored {
        ops: Vec<AnchoredOp<'a>>,
    },
    Patch {
        hunks: Vec<PatchHunk>,
    },
}

struct PatchHunk {
    old_lines: Vec<String>,
    new_lines: Vec<String>,
    line_hint: Option<usize>,
    anchor_hint: Option<String>,
    eof: bool,
    no_trailing_newline: bool,
}

enum AnchoredOp<'a> {
    Replace {
        start: (usize, String),
        end: (usize, String),
        content: &'a str,
    },
    InsertAfter {
        /// `None` means line 0 (prepend before line 1).
        after: Option<(usize, String)>,
        content: &'a str,
    },
    Delete {
        start: (usize, String),
        end: (usize, String),
    },
}

struct FileEditSpec<'a> {
    path: String,
    mode: FileEditMode<'a>,
}

fn parse_file_specs(args: &Value) -> Result<Vec<FileEditSpec<'_>>, String> {
    if let Some(items) = args.get("edits").and_then(Value::as_array) {
        if items.is_empty() {
            return Err("edit: `edits` must be a non-empty array".to_string());
        }
        let mut specs = Vec::with_capacity(items.len());
        let mut seen = HashSet::new();
        for (i, item) in items.iter().enumerate() {
            let spec = parse_one_spec(item).map_err(|e| format!("edit.edits[{i}]: {e}"))?;
            if !seen.insert(spec.path.clone()) {
                return Err(format!(
                    "edit: duplicate path {:?} inside `edits`; combine its operations into one entry",
                    spec.path
                ));
            }
            specs.push(spec);
        }
        return Ok(specs);
    }
    if let Some(patch) = args.get("patch").and_then(Value::as_str) {
        return parse_patch_specs(patch);
    }
    Ok(vec![parse_one_spec(args)?])
}

fn split_patch_lines(patch: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = patch
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect();
    if patch.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn strip_diff_timestamp(raw: &str) -> &str {
    raw.split('\t').next().unwrap_or(raw).trim()
}

fn parse_unified_header_pair<'a>(
    minus_line: &'a str,
    plus_line: &'a str,
) -> Option<(&'a str, &'a str)> {
    let old_raw = strip_diff_timestamp(minus_line.strip_prefix("--- ")?);
    let new_raw = strip_diff_timestamp(plus_line.strip_prefix("+++ ")?);
    if old_raw.is_empty() || new_raw.is_empty() {
        return None;
    }
    // Distinguish genuine file headers from a removed `-- ...` line followed
    // by an added `++ ...` line inside a hunk.
    let paired_ab = old_raw.starts_with("a/") && new_raw.starts_with("b/");
    let same_path = old_raw == new_raw;
    let dev_null = old_raw == "/dev/null" || new_raw == "/dev/null";
    if !(paired_ab || same_path || dev_null) {
        return None;
    }
    Some((old_raw, new_raw))
}

fn normalize_unified_paths<'a>(old_raw: &'a str, new_raw: &'a str) -> (&'a str, &'a str) {
    match (old_raw.strip_prefix("a/"), new_raw.strip_prefix("b/")) {
        (Some(o), Some(n)) => (o, n),
        _ => (old_raw, new_raw),
    }
}

/// Extract every file path referenced by a Codex or unified diff patch header
/// (deduped in order). Used by `target_paths` so protected-path gates catch
/// every target even if a later hunk fails validation.
fn extract_patch_paths(patch: &str) -> Vec<String> {
    let lines = split_patch_lines(patch);
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_unique = |p: &str| {
        let p = p.trim();
        if !p.is_empty() && p != "/dev/null" && seen.insert(p.to_string()) {
            out.push(p.to_string());
        }
    };

    let mut i = 0;
    // Declared `@@ -o,len +n,len @@` counts of the hunk being scanned.
    // While any remain, lines are hunk body and never reinterpreted as
    // file headers — a literal `--- x` / `+++ x` pair inside a hunk must
    // not fabricate a spurious path. Uncounted/headerless hunks keep the
    // lenient scan below.
    let mut hunk_counts: Option<(usize, usize)> = None;
    while i < lines.len() {
        let line = lines[i];
        if let Some((old_left, new_left)) = hunk_counts {
            if old_left > 0 || new_left > 0 {
                // Codex directives stay unambiguous even mid-hunk.
                if let Some(rest) = line
                    .strip_prefix("*** Update File:")
                    .or_else(|| line.strip_prefix("*** Add File:"))
                    .or_else(|| line.strip_prefix("*** Delete File:"))
                    .or_else(|| line.strip_prefix("*** Move to:"))
                {
                    push_unique(rest);
                    i += 1;
                    continue;
                }
                // A new multi-file diff section resets counted-hunk mode,
                // exactly like parse_unified_patch — otherwise an
                // over-counted hunk would swallow the next file's
                // `--- a/x` / `+++ b/x` headers and hide it from the
                // protected-path gates.
                if line.starts_with("diff --git ") {
                    hunk_counts = None;
                    i += 1;
                    continue;
                }
                if line == "@@" || line.starts_with("@@ ") {
                    hunk_counts = parse_hunk_counts(line);
                    i += 1;
                    continue;
                }
                if line == "\\ No newline at end of file" {
                    i += 1;
                    continue;
                }
                if line.is_empty() {
                    if !next_non_empty_is_unified_boundary(&lines, i + 1) {
                        hunk_counts =
                            Some((old_left.saturating_sub(1), new_left.saturating_sub(1)));
                    }
                    i += 1;
                    continue;
                }
                if line.starts_with(' ') || line.starts_with('-') || line.starts_with('+') {
                    let (old_used, new_used) = hunk_line_counts(line);
                    hunk_counts = Some((
                        old_left.saturating_sub(old_used),
                        new_left.saturating_sub(new_used),
                    ));
                }
                i += 1;
                continue;
            }
        }
        if let Some(rest) = line
            .strip_prefix("*** Update File:")
            .or_else(|| line.strip_prefix("*** Add File:"))
            .or_else(|| line.strip_prefix("*** Delete File:"))
            .or_else(|| line.strip_prefix("*** Move to:"))
        {
            push_unique(rest);
            i += 1;
            continue;
        }
        if let Some(next) = lines.get(i + 1) {
            if let Some((old_raw, new_raw)) = parse_unified_header_pair(line, next) {
                let (old_p, new_p) = normalize_unified_paths(old_raw, new_raw);
                push_unique(old_p);
                push_unique(new_p);
                i += 2;
                continue;
            }
        }
        if line == "@@" || line.starts_with("@@ ") {
            hunk_counts = parse_hunk_counts(line);
        }
        i += 1;
    }
    out
}

fn parse_hunk_header(line: &str) -> (Option<usize>, Option<String>) {
    if let Some(after_minus) = line.strip_prefix("@@ -") {
        if let Some(close_idx) = after_minus.find(" @@") {
            let range_part = &after_minus[..close_idx];
            let old_num_str = range_part
                .split([' ', ','])
                .next()
                .unwrap_or_default()
                .trim();
            if let Ok(n) = old_num_str.parse::<usize>() {
                return (Some(n), None);
            }
        }
    }
    let rest = line.strip_prefix("@@").unwrap_or("").trim();
    if rest.is_empty() {
        (None, None)
    } else {
        (None, Some(rest.to_string()))
    }
}

/// Parse the declared old/new line counts from a unified hunk header
/// (`@@ -o[,ol] +n[,nl] @@`). `None` when either count is missing or
/// unparseable — such headerless/broken hunks keep the lenient uncounted
/// parse and never enter counted hunk mode.
fn parse_hunk_counts(line: &str) -> Option<(usize, usize)> {
    let after = line.strip_prefix("@@ -")?;
    let close = after.find(" @@")?;
    let mut ranges = after[..close].split(' ');
    let old_range = ranges.next()?;
    let new_range = ranges.next()?;
    if ranges.next().is_some() {
        return None;
    }
    let count = |range: &str| -> Option<usize> {
        let mut parts = range.trim_start_matches('+').split(',');
        parts.next()?.parse::<usize>().ok()?;
        match parts.next() {
            None => Some(1),
            Some(len) if parts.next().is_none() => len.parse().ok(),
            Some(_) => None,
        }
    };
    Some((count(old_range)?, count(new_range)?))
}

/// Old/new line counts one classified unified hunk body line consumes:
/// `-` lines only against old, `+` lines only against new, context lines
/// (leading space) against both. Only valid for ' '/'-'/'+' lines.
fn hunk_line_counts(line: &str) -> (usize, usize) {
    if line.starts_with('-') {
        (1, 0)
    } else if line.starts_with('+') {
        (0, 1)
    } else {
        (1, 1)
    }
}

fn next_non_empty_is_codex_boundary(lines: &[&str], from: usize) -> bool {
    for &l in lines.iter().skip(from) {
        if l.is_empty() {
            continue;
        }
        return l.starts_with("*** ");
    }
    true
}

fn next_non_empty_is_unified_boundary(lines: &[&str], from: usize) -> bool {
    for (offset, &l) in lines.iter().skip(from).enumerate() {
        if l.is_empty() {
            continue;
        }
        if l.starts_with("diff --git ") {
            return true;
        }
        if let Some(next) = lines.get(from + offset + 1) {
            if parse_unified_header_pair(l, next).is_some() {
                return true;
            }
        }
        return false;
    }
    true
}

fn push_hunk_if_nonempty(hunks: &mut Vec<PatchHunk>, current: &mut Option<PatchHunk>) {
    if let Some(h) = current.take() {
        if !h.old_lines.is_empty() || !h.new_lines.is_empty() {
            hunks.push(h);
        }
    }
}

fn parse_patch_specs(patch: &str) -> Result<Vec<FileEditSpec<'static>>, String> {
    let lines = split_patch_lines(patch);
    let is_codex = lines.iter().any(|l| {
        *l == "*** Begin Patch"
            || l.starts_with("*** Update File:")
            || l.starts_with("*** Add File:")
            || l.starts_with("*** Delete File:")
    });
    let is_unified = !is_codex
        && (lines.iter().any(|l| l.starts_with("diff --git "))
            || lines
                .windows(2)
                .any(|w| parse_unified_header_pair(w[0], w[1]).is_some()));

    let raw_files = if is_codex {
        parse_codex_patch(&lines)?
    } else if is_unified {
        parse_unified_patch(&lines)?
    } else {
        return Err(
            "edit: unrecognized patch format (expected Codex `*** Update File:` or unified diff `--- a/...` / `+++ b/...`)"
                .to_string(),
        );
    };

    if raw_files.is_empty() {
        return Err("edit: patch contains no file updates".to_string());
    }

    let mut seen = HashSet::new();
    let mut specs = Vec::with_capacity(raw_files.len());
    for (path, hunks) in raw_files {
        if !seen.insert(path.clone()) {
            return Err(format!(
                "edit: duplicate path {path:?} in patch; combine its hunks into one section"
            ));
        }
        if hunks.is_empty() || hunks.iter().all(|h| h.old_lines == h.new_lines) {
            return Err(format!("edit: patch for {path:?} contains no changes"));
        }
        specs.push(FileEditSpec {
            path,
            mode: FileEditMode::Patch { hunks },
        });
    }
    Ok(specs)
}

fn parse_codex_patch(lines: &[&str]) -> Result<Vec<(String, Vec<PatchHunk>)>, String> {
    let mut files: Vec<(String, Vec<PatchHunk>)> = Vec::new();
    let mut current_file: Option<(String, Vec<PatchHunk>)> = None;
    let mut current_hunk: Option<PatchHunk> = None;

    for (i, &line) in lines.iter().enumerate() {
        if line == "*** Begin Patch" {
            continue;
        }
        if line == "*** End Patch" {
            if let Some((path, mut hunks)) = current_file.take() {
                push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
                files.push((path, hunks));
            }
            break;
        }
        if let Some(rest) = line.strip_prefix("*** Update File:") {
            if let Some((path, mut hunks)) = current_file.take() {
                push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
                files.push((path, hunks));
            }
            let path = rest.trim();
            if path.is_empty() {
                return Err("edit: patch `*** Update File:` missing file path".to_string());
            }
            current_file = Some((path.to_string(), Vec::new()));
            continue;
        }
        if line.starts_with("*** Add File:") {
            return Err(
                "edit: patch directive `*** Add File:` is not supported by edit (use the write tool to create new files)"
                    .to_string(),
            );
        }
        if line.starts_with("*** Delete File:") {
            return Err(
                "edit: patch directive `*** Delete File:` is not supported by edit".to_string(),
            );
        }
        if line.starts_with("*** Move to:") {
            return Err(
                "edit: patch directive `*** Move to:` is not supported by edit".to_string(),
            );
        }
        if line == "*** End of File" {
            if let Some(h) = current_hunk.as_mut() {
                h.eof = true;
            }
            continue;
        }

        let Some((_, ref mut hunks)) = current_file else {
            if line.trim().is_empty() {
                continue;
            }
            return Err(format!(
                "edit: unexpected line before file header: {line:?}"
            ));
        };

        if line == "@@" || line.starts_with("@@ ") {
            push_hunk_if_nonempty(hunks, &mut current_hunk);
            let (line_hint, anchor_hint) = parse_hunk_header(line);
            current_hunk = Some(PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint,
                anchor_hint,
                eof: false,
                no_trailing_newline: false,
            });
            continue;
        }
        if line == "\\ No newline at end of file" {
            if let Some(h) = current_hunk.as_mut() {
                h.no_trailing_newline = true;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(' ') {
            let h = current_hunk.get_or_insert_with(|| PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint: None,
                anchor_hint: None,
                eof: false,
                no_trailing_newline: false,
            });
            h.old_lines.push(rest.to_string());
            h.new_lines.push(rest.to_string());
        } else if let Some(rest) = line.strip_prefix('-') {
            let h = current_hunk.get_or_insert_with(|| PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint: None,
                anchor_hint: None,
                eof: false,
                no_trailing_newline: false,
            });
            h.old_lines.push(rest.to_string());
        } else if let Some(rest) = line.strip_prefix('+') {
            let h = current_hunk.get_or_insert_with(|| PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint: None,
                anchor_hint: None,
                eof: false,
                no_trailing_newline: false,
            });
            h.new_lines.push(rest.to_string());
        } else if line.is_empty() {
            if current_hunk.is_some() && !next_non_empty_is_codex_boundary(lines, i + 1) {
                if let Some(h) = current_hunk.as_mut() {
                    h.old_lines.push(String::new());
                    h.new_lines.push(String::new());
                }
            }
        } else {
            return Err(format!("edit: unexpected line in patch hunk: {line:?}"));
        }
    }

    if let Some((path, mut hunks)) = current_file.take() {
        push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
        files.push((path, hunks));
    }
    Ok(files)
}

fn parse_unified_patch(lines: &[&str]) -> Result<Vec<(String, Vec<PatchHunk>)>, String> {
    let mut files: Vec<(String, Vec<PatchHunk>)> = Vec::new();
    let mut current_file: Option<(String, Vec<PatchHunk>)> = None;
    let mut current_hunk: Option<PatchHunk> = None;
    // Declared `@@ -o,len +n,len @@` counts of the active hunk. While any
    // remain, body lines are consumed against the counts and never
    // reinterpreted as file headers; hunks without parseable counts keep
    // the lenient uncounted parse below.
    let mut hunk_counts: Option<(usize, usize)> = None;

    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some((old_left, new_left)) = hunk_counts {
            if old_left > 0 || new_left > 0 {
                if line.starts_with("diff --git ") {
                    if let Some((path, mut hunks)) = current_file.take() {
                        push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
                        files.push((path, hunks));
                    }
                    hunk_counts = None;
                    i += 1;
                    continue;
                }
                if line == "@@" || line.starts_with("@@ ") {
                    let Some((_, ref mut hunks)) = current_file else {
                        return Err(format!(
                            "edit: unexpected line before unified diff header: {line:?}"
                        ));
                    };
                    push_hunk_if_nonempty(hunks, &mut current_hunk);
                    let (line_hint, anchor_hint) = parse_hunk_header(line);
                    hunk_counts = parse_hunk_counts(line);
                    current_hunk = Some(PatchHunk {
                        old_lines: Vec::new(),
                        new_lines: Vec::new(),
                        line_hint,
                        anchor_hint,
                        eof: false,
                        no_trailing_newline: false,
                    });
                    i += 1;
                    continue;
                }
                if line == "\\ No newline at end of file" {
                    if let Some(h) = current_hunk.as_mut() {
                        h.no_trailing_newline = true;
                    }
                    i += 1;
                    continue;
                }
                if line.is_empty() {
                    if current_hunk.is_some() && !next_non_empty_is_unified_boundary(lines, i + 1) {
                        if let Some(h) = current_hunk.as_mut() {
                            h.old_lines.push(String::new());
                            h.new_lines.push(String::new());
                        }
                        hunk_counts =
                            Some((old_left.saturating_sub(1), new_left.saturating_sub(1)));
                    }
                    i += 1;
                    continue;
                }
                if line.starts_with(' ') || line.starts_with('-') || line.starts_with('+') {
                    let h = current_hunk.get_or_insert_with(|| PatchHunk {
                        old_lines: Vec::new(),
                        new_lines: Vec::new(),
                        line_hint: None,
                        anchor_hint: None,
                        eof: false,
                        no_trailing_newline: false,
                    });
                    if let Some(rest) = line.strip_prefix(' ') {
                        h.old_lines.push(rest.to_string());
                        h.new_lines.push(rest.to_string());
                    } else if let Some(rest) = line.strip_prefix('-') {
                        h.old_lines.push(rest.to_string());
                    } else if let Some(rest) = line.strip_prefix('+') {
                        h.new_lines.push(rest.to_string());
                    }
                    let (old_used, new_used) = hunk_line_counts(line);
                    hunk_counts = Some((
                        old_left.saturating_sub(old_used),
                        new_left.saturating_sub(new_used),
                    ));
                    i += 1;
                    continue;
                }
                return Err(format!(
                    "edit: unexpected line in unified diff hunk: {line:?}"
                ));
            }
        }
        if line.starts_with("diff --git ") {
            if let Some((path, mut hunks)) = current_file.take() {
                push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
                files.push((path, hunks));
            }
            i += 1;
            continue;
        }
        if let Some(next) = lines.get(i + 1) {
            if let Some((old_raw, new_raw)) = parse_unified_header_pair(line, next) {
                if let Some((path, mut hunks)) = current_file.take() {
                    push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
                    files.push((path, hunks));
                }
                hunk_counts = None;
                if old_raw == "/dev/null" {
                    return Err(
                        "edit: unified diff file creation (`--- /dev/null`) is not supported by edit (use the write tool)"
                            .to_string(),
                    );
                }
                if new_raw == "/dev/null" {
                    return Err(
                        "edit: unified diff file deletion (`+++ /dev/null`) is not supported by edit"
                            .to_string(),
                    );
                }
                let (old_path, new_path) = normalize_unified_paths(old_raw, new_raw);
                if old_path != new_path {
                    return Err(format!(
                        "edit: unified diff file renames ({old_path:?} -> {new_path:?}) are not supported by edit"
                    ));
                }
                current_file = Some((new_path.to_string(), Vec::new()));
                i += 2;
                continue;
            }
        }

        let Some((_, ref mut hunks)) = current_file else {
            // Skip git diff metadata headers (`index ...`, `old mode ...`, etc.)
            // and blank lines before the first `---`/`+++` pair.
            if line.trim().is_empty()
                || line.starts_with("index ")
                || line.starts_with("old mode ")
                || line.starts_with("new mode ")
                || line.starts_with("similarity index ")
            {
                i += 1;
                continue;
            }
            return Err(format!(
                "edit: unexpected line before unified diff header: {line:?}"
            ));
        };

        if line == "@@" || line.starts_with("@@ ") {
            push_hunk_if_nonempty(hunks, &mut current_hunk);
            let (line_hint, anchor_hint) = parse_hunk_header(line);
            hunk_counts = parse_hunk_counts(line);
            current_hunk = Some(PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint,
                anchor_hint,
                eof: false,
                no_trailing_newline: false,
            });
            i += 1;
            continue;
        }
        if line == "\\ No newline at end of file" {
            if let Some(h) = current_hunk.as_mut() {
                h.no_trailing_newline = true;
            }
            i += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix(' ') {
            let h = current_hunk.get_or_insert_with(|| PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint: None,
                anchor_hint: None,
                eof: false,
                no_trailing_newline: false,
            });
            h.old_lines.push(rest.to_string());
            h.new_lines.push(rest.to_string());
        } else if let Some(rest) = line.strip_prefix('-') {
            let h = current_hunk.get_or_insert_with(|| PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint: None,
                anchor_hint: None,
                eof: false,
                no_trailing_newline: false,
            });
            h.old_lines.push(rest.to_string());
        } else if let Some(rest) = line.strip_prefix('+') {
            let h = current_hunk.get_or_insert_with(|| PatchHunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                line_hint: None,
                anchor_hint: None,
                eof: false,
                no_trailing_newline: false,
            });
            h.new_lines.push(rest.to_string());
        } else if line.is_empty() {
            if current_hunk.is_some() && !next_non_empty_is_unified_boundary(lines, i + 1) {
                if let Some(h) = current_hunk.as_mut() {
                    h.old_lines.push(String::new());
                    h.new_lines.push(String::new());
                }
            }
        } else {
            return Err(format!(
                "edit: unexpected line in unified diff hunk: {line:?}"
            ));
        }
        i += 1;
    }

    if let Some((path, mut hunks)) = current_file.take() {
        push_hunk_if_nonempty(&mut hunks, &mut current_hunk);
        files.push((path, hunks));
    }
    Ok(files)
}

fn apply_patch_hunks(
    path: &std::path::Path,
    text: &str,
    hunks: &[PatchHunk],
) -> Result<(String, String), String> {
    let (mut lines, eol, mut trailing_nl) = split_preserving_eol(text);
    let mut search_start: usize = 0;
    let mut line_delta: isize = 0;

    for (hunk_idx, hunk) in hunks.iter().enumerate() {
        if hunk.old_lines == hunk.new_lines {
            continue;
        }
        if hunk.old_lines.is_empty() {
            let insert_at = if lines.is_empty() {
                0
            } else if hunk.eof {
                lines.len()
            } else if let Some(anchor) = &hunk.anchor_hint {
                let needle = anchor.trim();
                let mut found: Vec<usize> = (search_start..lines.len())
                    .filter(|&idx| lines[idx].trim() == needle)
                    .collect();
                if found.is_empty() && search_start > 0 {
                    found = (0..lines.len())
                        .filter(|&idx| lines[idx].trim() == needle)
                        .collect();
                }
                if found.len() == 1 {
                    found[0] + 1
                } else {
                    return Err(format!(
                        "edit {}: patch hunk {} anchor {:?} matched {} lines",
                        path.display(),
                        hunk_idx + 1,
                        needle,
                        found.len()
                    ));
                }
            } else if let Some(hint) = hunk.line_hint {
                let target = (hint as isize + line_delta).clamp(0, lines.len() as isize);
                target as usize
            } else {
                return Err(format!(
                    "edit {}: patch hunk {} has no context lines to locate insertion point",
                    path.display(),
                    hunk_idx + 1
                ));
            };
            lines.splice(insert_at..insert_at, hunk.new_lines.iter().cloned());
            search_start = insert_at + hunk.new_lines.len();
            line_delta += hunk.new_lines.len() as isize;
            if hunk.no_trailing_newline && search_start == lines.len() {
                trailing_nl = false;
            }
            continue;
        }

        let needle_len = hunk.old_lines.len();
        let find_matches = |from: usize, hay: &[String]| -> Vec<usize> {
            if needle_len > hay.len() || from > hay.len().saturating_sub(needle_len) {
                return Vec::new();
            }
            (from..=hay.len() - needle_len)
                .filter(|&pos| hay[pos..pos + needle_len] == hunk.old_lines[..])
                .collect()
        };
        let mut matches = find_matches(search_start, &lines);
        if matches.is_empty() && search_start > 0 {
            matches = find_matches(0, &lines);
        }
        if matches.is_empty() {
            let first = hunk.old_lines.first().map(String::as_str).unwrap_or("");
            return Err(format!(
                "edit {}: patch hunk {} did not match file (starting with {:?}); re-read the file",
                path.display(),
                hunk_idx + 1,
                first
            ));
        }

        let pos = if matches.len() == 1 {
            matches[0]
        } else if hunk.eof && matches.last() == Some(&(lines.len() - needle_len)) {
            lines.len() - needle_len
        } else if let Some(anchor) = &hunk.anchor_hint {
            let needle = anchor.trim();
            let mut anchors: Vec<usize> = (0..lines.len())
                .filter(|&idx| lines[idx].trim() == needle)
                .collect();
            if anchors.is_empty() {
                anchors = (0..lines.len())
                    .filter(|&idx| lines[idx].contains(needle))
                    .collect();
            }
            if anchors.len() == 1 {
                let anchor_pos = anchors[0];
                match matches.iter().copied().find(|&m| m >= anchor_pos) {
                    Some(m) => m,
                    None => {
                        return Err(format!(
                            "edit {}: patch hunk {} matches {} locations, none after anchor {:?}",
                            path.display(),
                            hunk_idx + 1,
                            matches.len(),
                            needle
                        ));
                    }
                }
            } else {
                return Err(format!(
                    "edit {}: patch hunk {} matches {} locations and anchor {:?} is ambiguous ({} matches)",
                    path.display(),
                    hunk_idx + 1,
                    matches.len(),
                    needle,
                    anchors.len()
                ));
            }
        } else if let Some(hint) = hunk.line_hint {
            let expected = (hint.saturating_sub(1) as isize + line_delta).max(0) as usize;
            let mut ranked: Vec<(usize, usize)> =
                matches.iter().map(|&m| (m.abs_diff(expected), m)).collect();
            ranked.sort_unstable();
            if ranked.len() >= 2 && ranked[0].0 < ranked[1].0 {
                ranked[0].1
            } else {
                return Err(format!(
                    "edit {}: patch hunk {} matches {} locations equidistant from line {}; include more context lines",
                    path.display(),
                    hunk_idx + 1,
                    matches.len(),
                    hint
                ));
            }
        } else {
            return Err(format!(
                "edit {}: patch hunk {} matches {} locations; include more context lines",
                path.display(),
                hunk_idx + 1,
                matches.len()
            ));
        };

        lines.splice(pos..pos + needle_len, hunk.new_lines.iter().cloned());
        search_start = pos + hunk.new_lines.len();
        line_delta += hunk.new_lines.len() as isize - needle_len as isize;
        if hunk.no_trailing_newline && search_start == lines.len() {
            trailing_nl = false;
        }
    }

    let keep_nl = if text.is_empty() {
        !lines.is_empty() && !hunks.last().is_some_and(|h| h.no_trailing_newline)
    } else {
        trailing_nl
    };
    let updated = join_preserving_eol(&lines, eol, keep_nl);
    if updated == text {
        return Err(format!("edit {}: patch produced no change", path.display()));
    }
    Ok((updated, format!("{} patch hunk(s)", hunks.len())))
}

fn parse_one_spec(obj: &Value) -> Result<FileEditSpec<'_>, String> {
    let Some(path) = obj.get("path").and_then(Value::as_str) else {
        return Err("edit: missing required 'path'".to_string());
    };
    if let Some(ops_val) = obj.get("ops") {
        let Some(arr) = ops_val.as_array() else {
            return Err("edit: `ops` must be an array of anchored operations".to_string());
        };
        if arr.is_empty() {
            return Err("edit: `ops` must be non-empty".to_string());
        }
        let mut ops = Vec::with_capacity(arr.len());
        for (i, op_val) in arr.iter().enumerate() {
            let op = parse_anchored_op(op_val).map_err(|e| format!("op[{i}]: {e}"))?;
            ops.push(op);
        }
        return Ok(FileEditSpec {
            path: path.to_string(),
            mode: FileEditMode::Anchored { ops },
        });
    }
    let (Some(old), Some(new)) = (
        obj.get("old").and_then(Value::as_str),
        obj.get("new").and_then(Value::as_str),
    ) else {
        return Err("edit: missing required 'old'/'new' (or 'ops' for anchored edits)".to_string());
    };
    if old == new {
        return Err("edit: old and new are identical".to_string());
    }
    let replace_all = obj
        .get("replace_all")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(FileEditSpec {
        path: path.to_string(),
        mode: FileEditMode::Exact {
            old,
            new,
            replace_all,
        },
    })
}

fn parse_anchored_op(v: &Value) -> Result<AnchoredOp<'_>, String> {
    let kind = v.get("op").and_then(Value::as_str).ok_or_else(|| {
        "missing `op` (expected `replace`, `insert_after`, or `delete`)".to_string()
    })?;
    match kind {
        "replace" => {
            let start_raw = v
                .get("start")
                .and_then(Value::as_str)
                .ok_or_else(|| "replace requires `start` (`<line>:<hash>`)".to_string())?;
            let start = parse_line_anchor(start_raw)?;
            let end = match v.get("end").and_then(Value::as_str) {
                Some(e) => parse_line_anchor(e)?,
                None => start.clone(),
            };
            if end.0 < start.0 {
                return Err(format!(
                    "replace range inverted: start line {} > end line {}",
                    start.0, end.0
                ));
            }
            let content = v
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| "replace requires string `content`".to_string())?;
            Ok(AnchoredOp::Replace {
                start,
                end,
                content,
            })
        }
        "insert_after" => {
            let after_raw = v.get("after").and_then(Value::as_str).ok_or_else(|| {
                "insert_after requires `after` (`<line>:<hash>` or `\"0\"`)".to_string()
            })?;
            let after = if after_raw.trim() == "0" {
                None
            } else {
                Some(parse_line_anchor(after_raw)?)
            };
            let content = v
                .get("content")
                .and_then(Value::as_str)
                .ok_or_else(|| "insert_after requires string `content`".to_string())?;
            Ok(AnchoredOp::InsertAfter { after, content })
        }
        "delete" => {
            let start_raw = v
                .get("start")
                .and_then(Value::as_str)
                .ok_or_else(|| "delete requires `start` (`<line>:<hash>`)".to_string())?;
            let start = parse_line_anchor(start_raw)?;
            let end = match v.get("end").and_then(Value::as_str) {
                Some(e) => parse_line_anchor(e)?,
                None => start.clone(),
            };
            if end.0 < start.0 {
                return Err(format!(
                    "delete range inverted: start line {} > end line {}",
                    start.0, end.0
                ));
            }
            Ok(AnchoredOp::Delete { start, end })
        }
        other => Err(format!(
            "unknown op {other:?}: expected `replace`, `insert_after`, or `delete`"
        )),
    }
}

/// Split text into lines (without line endings), remembering whether the file
/// uses CRLF and whether it had a trailing newline.
fn split_preserving_eol(text: &str) -> (Vec<String>, &'static str, bool) {
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let trailing_nl = text.ends_with('\n');
    let lines: Vec<String> = text
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect();
    // If text ended with `\n`, `split('\n')` leaves one trailing empty element.
    let lines = if trailing_nl {
        lines[..lines.len().saturating_sub(1)].to_vec()
    } else if text.is_empty() {
        Vec::new()
    } else {
        lines
    };
    (lines, eol, trailing_nl)
}

fn join_preserving_eol(lines: &[String], eol: &str, trailing_nl: bool) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join(eol);
    if trailing_nl {
        out.push_str(eol);
    }
    out
}

fn split_replacement_lines(content: &str) -> Vec<String> {
    if content.is_empty() {
        return Vec::new();
    }
    let stripped = content
        .strip_suffix("\r\n")
        .or_else(|| content.strip_suffix('\n'))
        .unwrap_or(content);
    stripped
        .split('\n')
        .map(|l| l.strip_suffix('\r').unwrap_or(l).to_string())
        .collect()
}

/// Verify a single `(line_1based, expected_hash)` anchor against `lines`,
/// returning a rich diagnostic with ±2 context lines on mismatch so the model
/// can recover without an extra read.
fn verify_anchor(
    path: &std::path::Path,
    lines: &[String],
    line_num: usize,
    expected_hash: &str,
) -> Result<(), String> {
    if line_num == 0 || line_num > lines.len() {
        return Err(format!(
            "edit {}: anchor `{line_num}:{expected_hash}` out of bounds (file has {} lines)",
            path.display(),
            lines.len()
        ));
    }
    let actual = &lines[line_num - 1];
    let actual_hash = line_hash(actual);
    if actual_hash == expected_hash {
        return Ok(());
    }
    // Build a ±2 context window with fresh anchors so the model can self-correct in 1 step
    let lo = line_num.saturating_sub(3);
    let hi = (line_num + 2).min(lines.len());
    let mut ctx = String::new();
    for (idx, line) in lines.iter().enumerate().take(hi).skip(lo) {
        let n = idx + 1;
        let h = line_hash(line);
        let marker = if n == line_num { ">" } else { " " };
        ctx.push_str(&format!("{marker} {n}:{h}\t{line}\n"));
    }
    Err(format!(
        "edit {}: anchor `{line_num}:{expected_hash}` mismatch (actual `{line_num}:{actual_hash}`). Nearby lines:\n{ctx}",
        path.display()
    ))
}

fn compute_file_update(
    path: &std::path::Path,
    text: &str,
    mode: &FileEditMode<'_>,
) -> Result<(String, String), String> {
    match mode {
        FileEditMode::Exact {
            old,
            new,
            replace_all,
        } => {
            let count = text.matches(old).count();
            if count == 0 {
                return Err(format!(
                    "edit {}: `old` not found. It must match the file exactly (whitespace included); re-read the file.",
                    path.display()
                ));
            }
            if count > 1 && !replace_all {
                return Err(format!(
                    "edit {}: `old` matches {count} times; add \"replace_all\": true or use a longer, unique `old`.",
                    path.display()
                ));
            }
            let updated = if *replace_all {
                text.replace(old, new)
            } else {
                text.replacen(old, new, 1)
            };
            let n = if *replace_all { count } else { 1 };
            let preview = first_changed_line(old, new);
            Ok((updated, format!("{} replacement(s)\n~ {preview}", n)))
        }
        FileEditMode::Anchored { ops } => {
            let (mut lines, eol, trailing_nl) = split_preserving_eol(text);
            // 1. Validate every anchor upfront and check for overlapping ranges
            // Normalized span: (sort_key_line, is_insert_after, start_1based, end_1based, op_index)
            let mut spans: Vec<(usize, bool, usize, usize, usize)> = Vec::with_capacity(ops.len());
            for (idx, op) in ops.iter().enumerate() {
                match op {
                    AnchoredOp::Replace { start, end, .. } | AnchoredOp::Delete { start, end } => {
                        verify_anchor(path, &lines, start.0, &start.1)?;
                        if end.0 != start.0 {
                            verify_anchor(path, &lines, end.0, &end.1)?;
                        }
                        spans.push((start.0, false, start.0, end.0, idx));
                    }
                    AnchoredOp::InsertAfter { after, .. } => {
                        let line_num = match after {
                            Some((n, h)) => {
                                verify_anchor(path, &lines, *n, h)?;
                                *n
                            }
                            None => 0,
                        };
                        spans.push((line_num, true, line_num, line_num, idx));
                    }
                }
            }
            // Check overlaps among range-mutating ops (Replace / Delete)
            let mut mut_ranges: Vec<(usize, usize)> = spans
                .iter()
                .filter(|(_, is_ins, _, _, _)| !*is_ins)
                .map(|(_, _, s, e, _)| (*s, *e))
                .collect();
            mut_ranges.sort_unstable();
            for pair in mut_ranges.windows(2) {
                if pair[1].0 <= pair[0].1 {
                    return Err(format!(
                        "edit {}: overlapping anchored ops on lines {}..={} and {}..={}",
                        path.display(),
                        pair[0].0,
                        pair[0].1,
                        pair[1].0,
                        pair[1].1
                    ));
                }
            }
            // Also reject two insert_after ops targeting the exact same line
            let mut seen_inserts = HashSet::new();
            for (_, is_ins, s, _, _) in &spans {
                if *is_ins && !seen_inserts.insert(*s) {
                    return Err(format!(
                        "edit {}: multiple `insert_after` ops on line {s}; combine them into one op",
                        path.display()
                    ));
                }
            }
            // 2. Apply bottom-up: higher line numbers first; at the same line,
            //    `insert_after` runs before `replace`/`delete` on that line.
            spans.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
            for (_, _, _, _, op_idx) in &spans {
                match &ops[*op_idx] {
                    AnchoredOp::Replace {
                        start,
                        end,
                        content,
                    } => {
                        let repl = split_replacement_lines(content);
                        lines.splice((start.0 - 1)..end.0, repl);
                    }
                    AnchoredOp::Delete { start, end } => {
                        lines.drain((start.0 - 1)..end.0);
                    }
                    AnchoredOp::InsertAfter { after, content } => {
                        let ins_pos = after.as_ref().map(|(n, _)| *n).unwrap_or(0);
                        let repl = split_replacement_lines(content);
                        lines.splice(ins_pos..ins_pos, repl);
                    }
                }
            }
            let updated = join_preserving_eol(&lines, eol, trailing_nl || !lines.is_empty());
            if updated == text {
                return Err(format!(
                    "edit {}: anchored ops produced no change",
                    path.display()
                ));
            }
            Ok((updated, format!("{} anchored op(s)", ops.len())))
        }
        FileEditMode::Patch { hunks } => apply_patch_hunks(path, text, hunks),
    }
}

impl EditHand {
    /// Model-facing tool schema tailored to the active dialect's
    /// [`ToolDialect`]. Regardless of which schema is advertised, execution
    /// normalizes all dialects through the single canonical edit pipeline.
    pub fn def_for_dialect(dialect: ToolDialect) -> HandDef {
        match dialect {
            ToolDialect::Native => HandDef {
                name: "edit".to_string(),
                description: "Edit one or more files, guarded by the read ledger. Three modes:\n\
                    1) Exact match: `path`, `old`, `new` (optional `replace_all`).\n\
                    2) Hash-anchored ops: `path` + `ops` array using `line:hash` tags from `read` \
                       (`replace` {start, end?, content}, `insert_after` {after, content}, `delete` {start, end?}).\n\
                    3) Atomic multi-file batch: `edits` array of per-file entries (each using exact or anchored mode); \
                       all files validate before any write, rolling back all on error."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "File to edit (single-file mode)" },
                        "old": { "type": "string", "description": "Exact text to replace" },
                        "new": { "type": "string", "description": "Replacement text" },
                        "replace_all": { "type": "boolean", "description": "Replace every occurrence (exact mode)" },
                        "ops": {
                            "type": "array",
                            "description": "Hash-anchored line operations (anchored mode)",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "op": { "type": "string", "enum": ["replace", "insert_after", "delete"] },
                                    "start": { "type": "string", "description": "1-based `line:hash` anchor (replace/delete)" },
                                    "end": { "type": "string", "description": "Optional inclusive end `line:hash` anchor (defaults to start)" },
                                    "after": { "type": "string", "description": "`line:hash` anchor or \"0\" to prepend (insert_after)" },
                                    "content": { "type": "string", "description": "New text (replace/insert_after)" }
                                },
                                "required": ["op"]
                            }
                        },
                        "edits": {
                            "type": "array",
                            "description": "Atomic multi-file batch: each item has `path` plus either `old`/`new` or `ops`",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path": { "type": "string" },
                                    "old": { "type": "string" },
                                    "new": { "type": "string" },
                                    "replace_all": { "type": "boolean" },
                                    "ops": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "op": { "type": "string", "enum": ["replace", "insert_after", "delete"] },
                                                "start": { "type": "string" },
                                                "end": { "type": "string" },
                                                "after": { "type": "string" },
                                                "content": { "type": "string" }
                                            },
                                            "required": ["op"]
                                        }
                                    }
                                },
                                "required": ["path"]
                            }
                        }
                    }
                }),
                clearance: super::Clearance::Write,
                read_only: false,
            },
            ToolDialect::ClaudeEdit => HandDef {
                name: "edit".to_string(),
                description: "Edit a file by exact string replacement, guarded by the read ledger. \
                    Provide `file_path`, `old_string` (exact text to replace), `new_string` \
                    (replacement text), and optional `replace_all` (true to replace every occurrence)."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "Path to the file to edit" },
                        "old_string": { "type": "string", "description": "Exact text to replace" },
                        "new_string": { "type": "string", "description": "Replacement text" },
                        "replace_all": { "type": "boolean", "description": "Replace every occurrence (default false)" }
                    },
                    "required": ["file_path", "old_string", "new_string"],
                    "additionalProperties": false
                }),
                clearance: super::Clearance::Write,
                read_only: false,
            },
            ToolDialect::CodexPatch => HandDef {
                name: "edit".to_string(),
                description: "Edit one or more files using a patch, guarded by the read ledger. \
                    Provide `patch` in Codex format (`*** Begin Patch` / `*** Update File: <path>` / \
                    `@@` hunks / `*** End Patch`) or unified diff (`--- a/<path>` / `+++ b/<path>` / \
                    `@@` hunks). Exact-match (`path`, `old`, `new`, optional `replace_all`) is also accepted."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "patch": {
                            "type": "string",
                            "description": "Codex apply_patch (`*** Begin Patch` ... `*** End Patch`) or unified diff"
                        },
                        "path": { "type": "string", "description": "Fallback single-file path for exact-match edit" },
                        "old": { "type": "string", "description": "Fallback exact text to replace" },
                        "new": { "type": "string", "description": "Fallback replacement text" },
                        "replace_all": { "type": "boolean", "description": "Replace every occurrence (exact-match fallback)" }
                    }
                }),
                clearance: super::Clearance::Write,
                read_only: false,
            },
        }
    }
}

impl Hand for EditHand {
    fn def(&self) -> HandDef {
        Self::def_for_dialect(ToolDialect::Native)
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let (normalized, _) = normalize_edit_args(args);
            let specs = match parse_file_specs(&normalized) {
                Ok(s) => s,
                Err(e) => return ToolOutput::err(e),
            };

            // Phase 1: verify read ledger + compute every updated file in memory
            // before touching disk (all-or-nothing atomicity).
            struct Prepared {
                full: PathBuf,
                original: String,
                updated: String,
                summary: String,
            }
            let mut prepared: Vec<Prepared> = Vec::with_capacity(specs.len());
            for spec in &specs {
                let full = super::read::resolve(ctx, &spec.path);
                if let Err(e) = ctx.ledger.lock().verify(&full) {
                    return ToolOutput::err(format!("edit refused: {e}"));
                }
                let original = match std::fs::read_to_string(&full) {
                    Ok(t) => t,
                    Err(e) => return ToolOutput::err(format!("edit {}: {e}", full.display())),
                };
                let (updated, summary) = match compute_file_update(&full, &original, &spec.mode) {
                    Ok(u) => u,
                    Err(e) => return ToolOutput::err(e),
                };
                prepared.push(Prepared {
                    full,
                    original,
                    updated,
                    summary,
                });
            }

            // Phase 2: snapshot every file before mutating any of them
            for item in &prepared {
                if let Err(e) = ctx.snapshots.lock().snapshot(&item.full) {
                    return ToolOutput::err(format!(
                        "edit {}: snapshot before edit failed ({e}); refusing to mutate",
                        item.full.display()
                    ));
                }
            }

            // Phase 3: write all files, rolling back any earlier writes on failure
            let mut written: Vec<usize> = Vec::with_capacity(prepared.len());
            for (idx, item) in prepared.iter().enumerate() {
                if let Err(e) = std::fs::write(&item.full, &item.updated) {
                    for &prev in written.iter().rev() {
                        let _ = std::fs::write(&prepared[prev].full, &prepared[prev].original);
                    }
                    return ToolOutput::err(format!(
                        "edit {}: {e} (rolled back {} file(s))",
                        item.full.display(),
                        written.len()
                    ));
                }
                written.push(idx);
            }

            // Phase 4: refresh ledger for every written file
            {
                let mut ledger = ctx.ledger.lock();
                for item in &prepared {
                    if let Ok(meta) = std::fs::metadata(&item.full) {
                        ledger.mint(&item.full, &meta);
                    }
                }
            }

            if prepared.len() == 1 {
                let item = &prepared[0];
                ToolOutput::ok(format!("edited {}: {}", item.full.display(), item.summary))
            } else {
                let mut lines = vec![format!("edited {} files atomically:", prepared.len())];
                for item in &prepared {
                    let first_line = item.summary.lines().next().unwrap_or(&item.summary);
                    lines.push(format!("- {}: {first_line}", item.full.display()));
                }
                ToolOutput::ok(lines.join("\n"))
            }
        })
    }
}

fn first_changed_line(old: &str, new: &str) -> String {
    let old_line = old.lines().next().unwrap_or("");
    let new_line = new.lines().next().unwrap_or("");
    format!("{old_line} → {new_line}")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;
    use crate::hands::{Ledger, Spill};

    fn ctx_for(dir: &std::path::Path) -> HandContext {
        HandContext {
            cwd: dir.to_path_buf(),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            spill: Arc::new(Spill::new()),
            snapshots: Arc::new(parking_lot::Mutex::new(
                crate::hands::snapshots::Snapshots::inert(),
            )),
            jobs: std::sync::Arc::new(crate::hands::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        }
    }

    #[tokio::test]
    async fn edits_unique_match() {
        let dir = std::env::temp_dir().join(format!("ka-edit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("e.txt");
        std::fs::write(&f, "alpha\nbeta\ngamma\n").unwrap();
        let ctx = ctx_for(&dir);
        let meta = std::fs::metadata(&f).unwrap();
        ctx.ledger.lock().mint(&f, &meta);

        let out = EditHand
            .execute(
                &json!({"path": "e.txt", "old": "beta", "new": "BETA"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "alpha\nBETA\ngamma\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn refuses_unread_file() {
        let dir = std::env::temp_dir().join(format!("ka-edit-unread-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("u.txt"), "x\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = EditHand
            .execute(&json!({"path": "u.txt", "old": "x", "new": "y"}), &ctx)
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("has not been read"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn refuses_changed_since_read() {
        let dir = std::env::temp_dir().join(format!("ka-edit-stale-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("s.txt");
        std::fs::write(&f, "x\n").unwrap();
        let ctx = ctx_for(&dir);
        let meta = std::fs::metadata(&f).unwrap();
        ctx.ledger.lock().mint(&f, &meta);
        std::fs::write(&f, "changed externally\n").unwrap();
        let out = EditHand
            .execute(
                &json!({"path": "s.txt", "old": "changed externally", "new": "y"}),
                &ctx,
            )
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("changed since"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn ambiguous_match_demands_replace_all() {
        let dir = std::env::temp_dir().join(format!("ka-edit-multi-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("m.txt");
        std::fs::write(&f, "a\na\na\n").unwrap();
        let ctx = ctx_for(&dir);
        let meta = std::fs::metadata(&f).unwrap();
        ctx.ledger.lock().mint(&f, &meta);
        let out = EditHand
            .execute(&json!({"path": "m.txt", "old": "a", "new": "b"}), &ctx)
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("3 times"));
        let out = EditHand
            .execute(
                &json!({"path": "m.txt", "old": "a", "new": "b", "replace_all": true}),
                &ctx,
            )
            .await;
        assert!(!out.is_error);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "b\nb\nb\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn hash_anchored_replace_insert_delete_works_and_preserves_crlf() {
        let dir = std::env::temp_dir().join(format!("ka-edit-anchor-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("code.rs");
        std::fs::write(&f, "fn a() {}\r\nfn b() {}\r\nfn c() {}\r\nfn d() {}\r\n").unwrap();
        let ctx = ctx_for(&dir);
        ctx.ledger.lock().mint(&f, &std::fs::metadata(&f).unwrap());

        let h1 = line_hash("fn a() {}");
        let h2 = line_hash("fn b() {}");
        let h3 = line_hash("fn c() {}");
        let h4 = line_hash("fn d() {}");
        let out = EditHand
            .execute(
                &json!({
                    "path": "code.rs",
                    "ops": [
                        { "op": "replace", "start": format!("2:{h2}"), "end": format!("3:{h3}"), "content": "fn bc() {}" },
                        { "op": "insert_after", "after": format!("1:{h1}"), "content": "// inserted" },
                        { "op": "delete", "start": format!("4:{h4}") }
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(
            std::fs::read_to_string(&f).unwrap(),
            "fn a() {}\r\n// inserted\r\nfn bc() {}\r\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn hash_anchor_mismatch_refuses_and_prints_nearby_anchors() {
        let dir = std::env::temp_dir().join(format!("ka-edit-badhash-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("a.txt");
        std::fs::write(&f, "one\ntwo\nthree\n").unwrap();
        let ctx = ctx_for(&dir);
        ctx.ledger.lock().mint(&f, &std::fs::metadata(&f).unwrap());

        let wrong = if line_hash("two") == "00" { "ff" } else { "00" };
        let out = EditHand
            .execute(
                &json!({
                    "path": "a.txt",
                    "ops": [{ "op": "replace", "start": format!("2:{wrong}"), "content": "TWO" }]
                }),
                &ctx,
            )
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("mismatch"), "{}", out.content);
        assert!(
            out.content.contains(&format!("2:{}", line_hash("two"))),
            "diagnostic should include fresh anchor: {}",
            out.content
        );
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "one\ntwo\nthree\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn atomic_multi_file_batch_all_or_nothing() {
        let dir = std::env::temp_dir().join(format!("ka-edit-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f1 = dir.join("one.txt");
        let f2 = dir.join("two.txt");
        std::fs::write(&f1, "alpha\n").unwrap();
        std::fs::write(&f2, "beta\n").unwrap();
        let ctx = ctx_for(&dir);
        ctx.ledger
            .lock()
            .mint(&f1, &std::fs::metadata(&f1).unwrap());
        // f2 NOT minted yet -> entire batch must refuse without touching f1!
        let fail = EditHand
            .execute(
                &json!({
                    "edits": [
                        { "path": "one.txt", "old": "alpha", "new": "ALPHA" },
                        { "path": "two.txt", "old": "beta", "new": "BETA" }
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(fail.is_error);
        assert_eq!(
            std::fs::read_to_string(&f1).unwrap(),
            "alpha\n",
            "failed batch must not mutate earlier files"
        );

        // Now mint f2 and run a mixed exact + anchored multi-file batch
        ctx.ledger
            .lock()
            .mint(&f2, &std::fs::metadata(&f2).unwrap());
        let h = line_hash("beta");
        let ok = EditHand
            .execute(
                &json!({
                    "edits": [
                        { "path": "one.txt", "old": "alpha", "new": "ALPHA" },
                        { "path": "two.txt", "ops": [{ "op": "replace", "start": format!("1:{h}"), "content": "BETA" }] }
                    ]
                }),
                &ctx,
            )
            .await;
        assert!(!ok.is_error, "{}", ok.content);
        assert_eq!(std::fs::read_to_string(&f1).unwrap(), "ALPHA\n");
        assert_eq!(std::fs::read_to_string(&f2).unwrap(), "BETA\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalize_edit_args_maps_aliases_and_strips_hallucinated_keys() {
        // Claude shape + Ronacher-style hallucinated trailing keys
        let claude = json!({
            "file_path": "src/main.rs",
            "old_string": "fn old() {}",
            "new_string": "fn new() {}",
            "replace_all": false,
            "requireUnique": true,
            "in_file": "src/main.rs",
            "type": "replace"
        });
        let (norm, repairs) = normalize_edit_args(&claude);
        assert_eq!(
            norm,
            json!({
                "path": "src/main.rs",
                "old": "fn old() {}",
                "new": "fn new() {}",
                "replace_all": false
            })
        );
        assert_eq!(
            repairs,
            vec![
                "alias:file_path->path",
                "alias:old_string->old",
                "alias:new_string->new",
                "stripped:in_file",
                "stripped:requireUnique",
                "stripped:type",
            ]
        );
        // Idempotent on normalized output
        let (norm2, repairs2) = normalize_edit_args(&norm);
        assert_eq!(norm2, norm);
        assert!(repairs2.is_empty());

        // Pi shape (oldText / newText) + hallucinated keys
        let pi = json!({
            "path": "src/lib.rs",
            "oldText": "foo",
            "newText": "bar",
            "matchCase": true,
            "oldText2": "baz",
            "notes": "cleanup",
            "kind": "edit"
        });
        let (norm_pi, repairs_pi) = normalize_edit_args(&pi);
        assert_eq!(
            norm_pi,
            json!({ "path": "src/lib.rs", "old": "foo", "new": "bar" })
        );
        assert_eq!(
            repairs_pi,
            vec![
                "alias:oldText->old",
                "alias:newText->new",
                "stripped:kind",
                "stripped:matchCase",
                "stripped:notes",
                "stripped:oldText2",
            ]
        );

        // old_content / new_content inside batch edits
        let batch = json!({
            "edits": [
                {
                    "file_path": "a.rs",
                    "old_content": "1",
                    "new_content": "2",
                    "requireUnique": true
                }
            ],
            "notes": "batch note"
        });
        let (norm_b, repairs_b) = normalize_edit_args(&batch);
        assert_eq!(
            norm_b,
            json!({ "edits": [{ "path": "a.rs", "old": "1", "new": "2" }] })
        );
        assert_eq!(
            repairs_b,
            vec![
                "edits[0].alias:file_path->path",
                "edits[0].alias:old_content->old",
                "edits[0].alias:new_content->new",
                "edits[0].stripped:requireUnique",
                "stripped:notes",
            ]
        );

        // Malformed args missing canonical keys must NOT strip unknown keys
        let invalid = json!({ "path": "a.rs", "bogus": 42 });
        let (norm_inv, repairs_inv) = normalize_edit_args(&invalid);
        assert_eq!(norm_inv, invalid);
        assert!(repairs_inv.is_empty());
    }

    #[test]
    fn def_for_dialect_returns_distinct_schemas() {
        let native = EditHand::def_for_dialect(ToolDialect::Native);
        let claude = EditHand::def_for_dialect(ToolDialect::ClaudeEdit);
        let codex = EditHand::def_for_dialect(ToolDialect::CodexPatch);

        assert_eq!(native.name, "edit");
        assert_eq!(claude.name, "edit");
        assert_eq!(codex.name, "edit");

        let np = native.parameters["properties"].as_object().unwrap();
        assert!(np.contains_key("path"));
        assert!(np.contains_key("ops"));
        assert!(np.contains_key("edits"));
        assert!(!np.contains_key("file_path"));

        let cp = claude.parameters["properties"].as_object().unwrap();
        assert!(cp.contains_key("file_path"));
        assert!(cp.contains_key("old_string"));
        assert!(cp.contains_key("new_string"));
        assert!(cp.contains_key("replace_all"));
        assert!(!cp.contains_key("ops"));
        assert!(!cp.contains_key("edits"));
        assert_eq!(claude.parameters["additionalProperties"], false);

        let xp = codex.parameters["properties"].as_object().unwrap();
        assert!(xp.contains_key("patch"));
        assert!(xp.contains_key("path"));
        assert!(xp.contains_key("old"));
        assert!(xp.contains_key("new"));
        assert!(!xp.contains_key("ops"));
    }

    #[tokio::test]
    async fn codex_patch_applies_respects_ledger_and_extracts_target_paths() {
        let dir = std::env::temp_dir().join(format!("ka-edit-codex-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f1 = dir.join("a.rs");
        let f2 = dir.join("b.rs");
        std::fs::write(
            &f1,
            "fn first() {\n    let x = 1;\n}\n\nfn second() {\n    let x = 1;\n}\n",
        )
        .unwrap();
        std::fs::write(&f2, "alpha\r\nbeta\r\n").unwrap();

        let patch = "\
*** Begin Patch
*** Update File: a.rs
@@ fn second()
-    let x = 1;
+    let x = 2;
*** Update File: b.rs
@@
 alpha
-beta
+BETA
*** End Patch
";
        let args = json!({ "patch": patch });
        assert_eq!(target_paths(&args), vec!["a.rs", "b.rs"]);

        let ctx = ctx_for(&dir);
        // Only mint a.rs — b.rs unread must refuse atomically without touching a.rs
        ctx.ledger
            .lock()
            .mint(&f1, &std::fs::metadata(&f1).unwrap());
        let refused = EditHand.execute(&args, &ctx).await;
        assert!(refused.is_error, "unread file must fail");
        assert!(
            refused.content.contains("has not been read"),
            "{}",
            refused.content
        );
        assert!(
            std::fs::read_to_string(&f1)
                .unwrap()
                .contains("fn second() {\n    let x = 1;\n}"),
            "atomic refusal must leave a.rs untouched"
        );

        // Preview works too
        let preview = preview_diff(&ctx, &args).expect("diff preview");
        assert!(preview.contains("--- a/a.rs"), "{preview}");
        assert!(preview.contains("--- a/b.rs"), "{preview}");

        // Mint b.rs and apply
        ctx.ledger
            .lock()
            .mint(&f2, &std::fs::metadata(&f2).unwrap());
        let ok = EditHand.execute(&args, &ctx).await;
        assert!(!ok.is_error, "{}", ok.content);
        assert_eq!(
            std::fs::read_to_string(&f1).unwrap(),
            "fn first() {\n    let x = 1;\n}\n\nfn second() {\n    let x = 2;\n}\n"
        );
        assert_eq!(std::fs::read_to_string(&f2).unwrap(), "alpha\r\nBETA\r\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn unified_diff_patch_applies_and_handles_sql_dash_removal() {
        let dir = std::env::temp_dir().join(format!("ka-edit-udiff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("query.sql");
        std::fs::write(&f, "-- old comment\nSELECT 1;\nSELECT 1;\n").unwrap();
        let ctx = ctx_for(&dir);
        ctx.ledger.lock().mint(&f, &std::fs::metadata(&f).unwrap());

        let diff = "\
--- a/query.sql
+++ b/query.sql
@@ -1,3 +1,3 @@
--- old comment
+-- new comment
 SELECT 1;
-SELECT 1;
+SELECT 2;
";
        let args = json!({ "patch": diff });
        assert_eq!(target_paths(&args), vec!["query.sql"]);
        let ok = EditHand.execute(&args, &ctx).await;
        assert!(!ok.is_error, "{}", ok.content);
        assert_eq!(
            std::fs::read_to_string(&f).unwrap(),
            "-- new comment\nSELECT 1;\nSELECT 2;\n"
        );

        // /dev/null creation rejected instructively
        let create_diff = "--- /dev/null\n+++ b/new.txt\n@@ -0,0 +1 @@\n+hi\n";
        let err = EditHand
            .execute(&json!({ "patch": create_diff }), &ctx)
            .await;
        assert!(err.is_error);
        assert!(err.content.contains("write tool"), "{}", err.content);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn literal_header_lines_inside_hunk_stay_one_file() {
        // Removing `-- foo` then adding `++ foo` produces hunk-body lines
        // `--- foo` / `+++ foo`; hunk counts must keep them from being
        // reinterpreted as a second file header.
        let patch = "\
--- notes.md
+++ notes.md
@@ -1,4 +1,4 @@
 intro
--- foo
+++ foo
 outro
 tail
--- other.md
+++ other.md
@@ -1 +1 @@
-hi
+bye
";
        let args = json!({ "patch": patch });
        assert_eq!(target_paths(&args), vec!["notes.md", "other.md"]);

        let specs = parse_patch_specs(patch).expect("literal ---/+++ inside hunks parses");
        assert_eq!(specs.len(), 2, "exactly the two real files, no phantom");
        assert_eq!(specs[0].path, "notes.md");
        assert_eq!(specs[1].path, "other.md");
        let FileEditMode::Patch { hunks } = &specs[0].mode else {
            panic!("expected patch mode");
        };
        assert_eq!(hunks.len(), 1);
        assert_eq!(hunks[0].old_lines, vec!["intro", "-- foo", "outro", "tail"]);
        assert_eq!(hunks[0].new_lines, vec!["intro", "++ foo", "outro", "tail"]);
        let FileEditMode::Patch { hunks } = &specs[1].mode else {
            panic!("expected patch mode");
        };
        assert_eq!(hunks[0].old_lines, vec!["hi"]);
        assert_eq!(hunks[0].new_lines, vec!["bye"]);
    }

    #[test]
    fn over_counted_hunk_then_diff_git_reports_both_files() {
        // An over-counted first hunk must not swallow the next file's
        // headers once `diff --git` starts a new section — the gate
        // parser (extract_patch_paths via target_paths) must agree with
        // the executor parser (parse_patch_specs).
        let patch = "\
diff --git a/one.txt b/one.txt
--- a/one.txt
+++ b/one.txt
@@ -1,5 +1,5 @@
-alpha
+ALPHA
diff --git a/.git/hooks/pre-commit b/.git/hooks/pre-commit
--- a/.git/hooks/pre-commit
+++ b/.git/hooks/pre-commit
@@ -1 +1 @@
-echo old
+echo new
";
        let args = json!({ "patch": patch });
        assert_eq!(
            target_paths(&args),
            vec!["one.txt", ".git/hooks/pre-commit"],
            "both files must reach the protected-path gate"
        );
        let specs = parse_patch_specs(patch).expect("parses");
        let spec_paths: Vec<&str> = specs.iter().map(|s| s.path.as_str()).collect();
        assert_eq!(spec_paths, vec!["one.txt", ".git/hooks/pre-commit"]);
        assert_eq!(
            target_paths(&args),
            spec_paths,
            "gate and executor must agree"
        );
    }

    #[test]
    fn explicit_null_optional_args_do_not_log_repairs() {
        // Strict mode makes every property required; models satisfy that
        // by sending explicit nulls for optional args. Nulls are absence,
        // not a repair — no x.ka.tool_repair entry may be produced.
        let args = json!({
            "path": "f.txt",
            "ops": [{ "op": "replace", "start": "1:h", "content": "x" }],
            "old": null,
            "new": null,
            "replace_all": null,
            "edits": null,
            "patch": null
        });
        let (norm, repairs) = normalize_edit_args(&args);
        assert!(
            repairs.is_empty(),
            "null optionals must be silent: {repairs:?}"
        );
        assert!(norm.get("ops").is_some(), "real args survive");
        assert!(norm.get("old").is_none());
        assert!(norm.get("patch").is_none());
    }
}
