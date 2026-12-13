//! The edit hand: exact-match replacement, hash-anchored line-range ops, and
//! atomic multi-file batches — all guarded by the read ledger and snapshots.

use std::collections::HashSet;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;

use serde_json::{Value, json};

use super::read::{line_hash, parse_line_anchor};
use super::{Hand, HandContext, HandDef, ToolOutput};

/// The edit tool.
pub struct EditHand;

/// Return every file path targeted by an `edit` call: either `[path]` for
/// single-file mode or every `edits[*].path` for atomic multi-file batches.
/// Empty when neither shape is present.
pub fn target_paths(args: &Value) -> Vec<String> {
    if let Some(items) = args.get("edits").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            if let Some(p) = item.get("path").and_then(Value::as_str) {
                out.push(p.to_string());
            }
        }
        return out;
    }
    args.get("path")
        .and_then(Value::as_str)
        .map(|p| vec![p.to_string()])
        .unwrap_or_default()
}

/// Compute a capped unified diff preview for an `edit` call without mutating
/// disk (used by the ask modal). Returns `None` if the arguments do not parse
/// cleanly or produce no change.
pub fn preview_diff(ctx: &HandContext, args: &Value) -> Option<String> {
    let specs = parse_file_specs(args).ok()?;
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
    Ok(vec![parse_one_spec(args)?])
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
    }
}

impl Hand for EditHand {
    fn def(&self) -> HandDef {
        HandDef {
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
                                "ops": { "type": "array" }
                            },
                            "required": ["path"]
                        }
                    }
                }
            }),
            clearance: super::Clearance::Write,
            read_only: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let specs = match parse_file_specs(args) {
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
}
