//! The read hand: line-ranged file reads with caps and ledger minting.
//! Image files (png/jpg/webp/gif, detected by magic bytes) come back as
//! a placeholder plus an `ImagePart` for vision models.
use std::future::Future;
use std::io::{BufRead, Read};
use std::path::PathBuf;
use std::pin::Pin;

use serde_json::{Value, json};

use super::{Hand, HandContext, HandDef, ToolOutput};

/// Maximum lines returned in one read.
pub const MAX_LINES: usize = 2_000;
/// Maximum bytes returned in one read.
pub const MAX_BYTES: usize = 256_000;

/// Compute a compact 2-char lowercase hex content tag for one line (FNV-1a
/// folded to 8 bits). Paired with a 1-based line number (`42:a7`), this lets
/// the `edit` hand verify target lines without forcing the model to parrot
/// long verbatim `old` blocks.
pub fn line_hash(line: &str) -> String {
    let mut h: u32 = 0x811c_9dc5;
    for &b in line.as_bytes() {
        h ^= u32::from(b);
        h = h.wrapping_mul(0x0100_0193);
    }
    let folded = (h ^ (h >> 8) ^ (h >> 16) ^ (h >> 24)) as u8;
    format!("{folded:02x}")
}

/// Parse a hash-anchored line reference (`"42:a7"` or `"42#a7"`). Returns the
/// 1-based line number and the normalized 2-char lowercase hex hash.
pub fn parse_line_anchor(anchor: &str) -> Result<(usize, String), String> {
    let trimmed = anchor.trim();
    let Some((num_str, hash_str)) = trimmed.split_once(':').or_else(|| trimmed.split_once('#'))
    else {
        return Err(format!(
            "invalid line anchor {anchor:?}: expected `<line>:<hash>` (e.g. `42:a7`)"
        ));
    };
    let line: usize = num_str.trim().parse().map_err(|_| {
        format!("invalid line number in anchor {anchor:?}: expected 1-based integer")
    })?;
    if line == 0 {
        return Err(format!(
            "invalid line number 0 in anchor {anchor:?}: line numbers are 1-based"
        ));
    }
    let hash = hash_str.trim().to_ascii_lowercase();
    if hash.len() != 2 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!(
            "invalid hash in anchor {anchor:?}: expected 2 hex characters (e.g. `42:a7`)"
        ));
    }
    Ok((line, hash))
}

/// The read tool (unit struct: plain numbered lines unless `hashes: true` is
/// passed, keeping direct unit callers and MCP read-only surfaces stable).
pub struct ReadHand;

/// Configured read tool used by live engine voices: respects
/// `[tools.read] line_hashes` (default true) and optional LSP-backed
/// structural reads (`outline` / `symbol`).
pub struct ConfiguredReadHand {
    line_hashes: bool,
    lsp: Option<std::sync::Arc<crate::lsp::LspManager>>,
}

impl ConfiguredReadHand {
    /// Build with the session's line-hash default and optional LSP manager.
    pub fn new(line_hashes: bool, lsp: Option<std::sync::Arc<crate::lsp::LspManager>>) -> Self {
        Self { line_hashes, lsp }
    }
}

fn read_hand_def(default_hashes: bool) -> HandDef {
    let hash_note = if default_hashes {
        " Lines are prefixed `N:hh\\t` (1-based line + 2-hex content hash) for anchored `edit` ops; pass `hashes: false` for plain `N\\t`."
    } else {
        " Pass `hashes: true` to prefix lines with `N:hh\\t` content hashes for anchored `edit` ops."
    };
    HandDef {
        name: "read".to_string(),
        description: format!(
            "Read a file. Returns numbered lines. Use offset/limit for ranges, `outline: true` \
             for a compact symbol table (LSP or structural scan), or `symbol: \"Name\"` to read \
             just one symbol's span.{hash_note} Directories return a shallow listing. PDFs return \
             extracted text; xlsx workbooks render every sheet as a table, docx documents their \
             headings, lists, tables and footnotes; sqlite/sqlite3/db files render their schema \
             and sample rows; other zip/jar/apk/whl and tar/tar.gz archives list their members, \
             and archive_entry reads one raw member."
        ),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path (relative to cwd or absolute)" },
                "offset": { "type": "integer", "description": "1-based first line" },
                "limit": { "type": "integer", "description": "Max lines to return" },
                "hashes": { "type": "boolean", "description": "Prefix lines with 2-hex content hashes (`42:a7\\t`) for hash-anchored edits" },
                "outline": { "type": "boolean", "description": "Return only the structural symbol outline (declarations + line ranges + start-line anchors)" },
                "symbol": { "type": "string", "description": "Read only this symbol's span (bare or qualified name like `Voice::run_turn`); mints file into read ledger" },
                "archive_entry": { "type": "string", "description": "Member path inside an \
                    archive (zip/jar/apk/whl/tar/tar.gz) to read instead of listing it" }
            },
            "required": ["path"]
        }),
        clearance: super::Clearance::Read,
        read_only: true,
    }
}

impl Hand for ReadHand {
    fn def(&self) -> HandDef {
        read_hand_def(false)
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        execute_read(args, ctx, false, None)
    }
}

impl Hand for ConfiguredReadHand {
    fn def(&self) -> HandDef {
        read_hand_def(self.line_hashes)
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        execute_read(args, ctx, self.line_hashes, self.lsp.clone())
    }
}

fn execute_read<'a>(
    args: &'a Value,
    ctx: &'a HandContext,
    default_hashes: bool,
    lsp: Option<std::sync::Arc<crate::lsp::LspManager>>,
) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
    Box::pin(async move {
        let Some(path_str) = args.get("path").and_then(Value::as_str) else {
            return ToolOutput::err("read: missing required 'path'");
        };
        let path = resolve(ctx, path_str);
        let offset = args
            .get("offset")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let limit = args
            .get("limit")
            .and_then(Value::as_u64)
            .map(|l| (l as usize).min(MAX_LINES))
            .unwrap_or(MAX_LINES);
        let with_hashes = args
            .get("hashes")
            .and_then(Value::as_bool)
            .unwrap_or(default_hashes);
        let outline = args
            .get("outline")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let symbol = args
            .get("symbol")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if outline || symbol.is_some() {
            let lsp_syms = match lsp.as_ref() {
                Some(mgr) => mgr.document_symbols(&path).await,
                None => None,
            };
            let ledger = ctx.ledger.clone();
            let joined = tokio::task::spawn_blocking(move || {
                read_structural(
                    &path,
                    outline,
                    symbol.as_deref(),
                    with_hashes,
                    lsp_syms,
                    &ledger,
                )
            })
            .await;
            return match joined {
                Ok(output) => output,
                Err(e) => ToolOutput::err(format!("read: task failed: {e}")),
            };
        }

        // File reads are blocking I/O (image payloads reach MBs): run
        // them on the blocking pool so the single-threaded async
        // runtime keeps pumping events during the read.
        let entry = args
            .get("archive_entry")
            .and_then(Value::as_str)
            .map(str::to_string);
        let ledger = ctx.ledger.clone();
        let spill = ctx.spill.clone();
        let cap_mb = ctx.max_image_mb;
        let joined = tokio::task::spawn_blocking(move || {
            read_blocking(
                &path,
                offset,
                limit,
                with_hashes,
                cap_mb,
                &ledger,
                &spill,
                entry.as_deref(),
            )
        })
        .await;
        match joined {
            Ok(output) => output,
            Err(e) => ToolOutput::err(format!("read: task failed: {e}")),
        }
    })
}

/// Structural read worker: renders either an outline table (`outline = true`)
/// or a single symbol's exact line span (`symbol = Some(name)`), preferring
/// live LSP document symbols and falling back to [`heuristic_outline`].
fn read_structural(
    path: &std::path::Path,
    outline: bool,
    symbol: Option<&str>,
    with_hashes: bool,
    lsp_syms: Option<Vec<crate::lsp::SymbolSpan>>,
    ledger: &std::sync::Arc<parking_lot::Mutex<crate::hands::Ledger>>,
) -> ToolOutput {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    if !meta.is_file() {
        return ToolOutput::err(format!(
            "read {}: outline/symbol requires a regular file",
            path.display()
        ));
    }
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    let lines: Vec<String> = text
        .lines()
        .enumerate()
        .map(|(i, l)| {
            if i == 0 {
                l.strip_prefix('\u{FEFF}').unwrap_or(l).to_string()
            } else {
                l.to_string()
            }
        })
        .collect();
    let (source, syms) = match lsp_syms {
        Some(s) if !s.is_empty() => ("lsp", s),
        _ => ("scan", heuristic_outline(path, &lines)),
    };
    if let Some(query) = symbol {
        let matches: Vec<&crate::lsp::SymbolSpan> = syms
            .iter()
            .filter(|s| {
                s.qualified == query
                    || s.name == query
                    || s.qualified.ends_with(&format!("::{query}"))
                    || s.qualified.ends_with(&format!(".{query}"))
            })
            .collect();
        if matches.is_empty() {
            let preview: Vec<String> = syms
                .iter()
                .take(25)
                .map(|s| {
                    format!(
                        "{} {} (L{}-{})",
                        s.kind, s.qualified, s.start_line, s.end_line
                    )
                })
                .collect();
            let list = if preview.is_empty() {
                "(no symbols detected in this file)".to_string()
            } else {
                preview.join("\n")
            };
            return ToolOutput::err(format!(
                "read {}: symbol {query:?} not found ({source}). Available symbols:\n{list}",
                path.display()
            ));
        }
        // Prefer exact qualified match if multiple suffix matches exist
        let chosen = matches
            .iter()
            .find(|s| s.qualified == query)
            .copied()
            .unwrap_or(matches[0]);
        ledger.lock().mint(path, &meta);
        let start = chosen.start_line.saturating_sub(1).min(lines.len());
        let end = chosen.end_line.min(lines.len());
        let slice = &lines[start..end];
        let mut out = format!(
            "[symbol {} {} L{}-{} ({source})]\n",
            chosen.kind, chosen.qualified, chosen.start_line, chosen.end_line
        );
        out.push_str(&render_window_fmt(start, slice, lines.len(), with_hashes));
        if matches.len() > 1 && chosen.qualified != query {
            let others: Vec<String> = matches
                .iter()
                .skip(1)
                .take(5)
                .map(|s| format!("{} (L{}-{})", s.qualified, s.start_line, s.end_line))
                .collect();
            out.push_str(&format!("[other matches: {}]\n", others.join(", ")));
        }
        return ToolOutput::ok(out);
    }

    // outline == true
    let _ = outline;
    if syms.is_empty() {
        return ToolOutput::ok(format!(
            "[outline {} ({} lines, {source})]\n(no structural symbols detected)\n",
            path.display(),
            lines.len()
        ));
    }
    let mut out = format!(
        "[outline {} ({} symbols, {} lines, {source})]\n",
        path.display(),
        syms.len(),
        lines.len()
    );
    for s in &syms {
        let sig = lines
            .get(s.start_line.saturating_sub(1))
            .map(|l| l.trim())
            .unwrap_or("");
        let anchor = format!(
            "{}:{}",
            s.start_line,
            line_hash(
                lines
                    .get(s.start_line.saturating_sub(1))
                    .map(String::as_str)
                    .unwrap_or("")
            )
        );
        let sig_cut: String = sig.chars().take(100).collect();
        out.push_str(&format!(
            "{:<9} {:<32} L{:<5}-{:<5} {:<8} {}\n",
            s.kind, s.qualified, s.start_line, s.end_line, anchor, sig_cut
        ));
    }
    ToolOutput::ok(out)
}

/// Zero-dependency structural outline scanner for common languages (Rust,
/// Python, JS/TS, Go, C/C++/Java/Kotlin, Markdown). Used whenever LSP is
/// unavailable or not yet warm, and by `prewalk` to build a repo symbol atlas.
pub fn heuristic_outline(path: &std::path::Path, lines: &[String]) -> Vec<crate::lsp::SymbolSpan> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_py = ext == "py" || ext == "pyi";
    let is_md = ext == "md" || ext == "mdx";
    let mut syms: Vec<crate::lsp::SymbolSpan> = Vec::new();
    let mut current_container: Option<(String, usize)> = None; // (name, end_line)

    for (idx, raw) in lines.iter().enumerate() {
        let line_no = idx + 1;
        if let Some((_, end)) = &current_container {
            if line_no > *end {
                current_container = None;
            }
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with("/*") {
            continue;
        }
        if is_md {
            if let Some(rest) = trimmed.strip_prefix('#') {
                let title = rest.trim_start_matches('#').trim();
                if !title.is_empty() {
                    syms.push(crate::lsp::SymbolSpan {
                        name: title.to_string(),
                        qualified: title.to_string(),
                        kind: "section",
                        start_line: line_no,
                        end_line: line_no,
                    });
                }
            }
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }

        let detected = if is_py {
            detect_python_symbol(trimmed)
        } else {
            detect_brace_symbol(trimmed, &ext)
        };
        let Some((kind, name, is_container)) = detected else {
            continue;
        };
        let end_line = if is_py {
            find_indent_block_end(lines, idx)
        } else {
            find_brace_block_end(lines, idx)
        };
        let qualified = match (&current_container, is_container) {
            (Some((parent, _)), false) => format!("{parent}::{name}"),
            _ => name.clone(),
        };
        if is_container {
            current_container = Some((name.clone(), end_line));
        }
        syms.push(crate::lsp::SymbolSpan {
            name,
            qualified,
            kind,
            start_line: line_no,
            end_line,
        });
    }
    syms
}

fn first_ident(s: &str) -> Option<String> {
    let s = s.trim_start();
    let ident: String = s
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (!ident.is_empty()).then_some(ident)
}

fn detect_python_symbol(trimmed: &str) -> Option<(&'static str, String, bool)> {
    if let Some(rest) = trimmed.strip_prefix("class ") {
        return first_ident(rest).map(|n| ("class", n, true));
    }
    if let Some(rest) = trimmed
        .strip_prefix("async def ")
        .or_else(|| trimmed.strip_prefix("def "))
    {
        return first_ident(rest).map(|n| ("fn", n, false));
    }
    None
}

fn detect_brace_symbol(trimmed: &str, ext: &str) -> Option<(&'static str, String, bool)> {
    // Strip common visibility/modifier prefixes
    let mut s = trimmed;
    for prefix in [
        "pub(crate) ",
        "pub(super) ",
        "pub ",
        "export default ",
        "export ",
        "default ",
        "async ",
        "unsafe ",
        "const ",
        "static ",
        "abstract ",
        "declare ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
        }
    }
    // Rust / TS / JS / Go declarations
    if let Some(rest) = s.strip_prefix("fn ") {
        return first_ident(rest).map(|n| ("fn", n, false));
    }
    if let Some(rest) = s.strip_prefix("function ") {
        return first_ident(rest).map(|n| ("fn", n, false));
    }
    if let Some(rest) = s.strip_prefix("func ") {
        // Go: `func (r *Recv) Name(...)` or `func Name(...)`
        let after_recv = if let Some(after_paren) = rest.strip_prefix('(') {
            after_paren.split_once(')').map(|(_, r)| r).unwrap_or(rest)
        } else {
            rest
        };
        return first_ident(after_recv).map(|n| ("fn", n, false));
    }
    if let Some(rest) = s.strip_prefix("struct ") {
        return first_ident(rest).map(|n| ("struct", n, true));
    }
    if let Some(rest) = s.strip_prefix("enum ") {
        return first_ident(rest).map(|n| ("enum", n, true));
    }
    if let Some(rest) = s.strip_prefix("trait ") {
        return first_ident(rest).map(|n| ("trait", n, true));
    }
    if let Some(rest) = s.strip_prefix("class ") {
        return first_ident(rest).map(|n| ("class", n, true));
    }
    if let Some(rest) = s.strip_prefix("interface ") {
        return first_ident(rest).map(|n| ("interface", n, true));
    }
    if let Some(rest) = s.strip_prefix("mod ") {
        return first_ident(rest).map(|n| ("mod", n, true));
    }
    if let Some(rest) = s.strip_prefix("type ") {
        if matches!(ext, "ts" | "tsx" | "go" | "rs") {
            return first_ident(rest).map(|n| ("type", n, false));
        }
    }
    if let Some(rest) = s.strip_prefix("impl") {
        if rest.starts_with(' ') || rest.starts_with('<') {
            // Skip optional generics `impl<T> ...` and extract the target type name
            let body = if let Some(after_lt) = rest.trim_start().strip_prefix('<') {
                after_lt.split_once('>').map(|(_, r)| r).unwrap_or(rest)
            } else {
                rest
            };
            // `impl Trait for Type` -> take `Type`; `impl Type` -> take `Type`
            let target = body.split_once(" for ").map(|(_, t)| t).unwrap_or(body);
            return first_ident(target).map(|n| ("impl", n, true));
        }
    }
    None
}

fn find_indent_block_end(lines: &[String], start_idx: usize) -> usize {
    let base_indent = lines[start_idx]
        .chars()
        .take_while(|c| *c == ' ' || *c == '\t')
        .count();
    let mut last_non_empty = start_idx + 1;
    for (i, line) in lines.iter().enumerate().skip(start_idx + 1) {
        if line.trim().is_empty() {
            continue;
        }
        let indent = line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
        if indent <= base_indent {
            return last_non_empty;
        }
        last_non_empty = i + 1;
    }
    last_non_empty
}

fn find_brace_block_end(lines: &[String], start_idx: usize) -> usize {
    let mut depth: i32 = 0;
    let mut saw_open = false;
    for (i, line) in lines.iter().enumerate().skip(start_idx) {
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
                saw_open = true;
            } else if ch == '}' {
                depth -= 1;
            }
        }
        if saw_open && depth <= 0 {
            return i + 1;
        }
        // Single-line declaration (e.g., `type Foo = Bar;` or `mod foo;`)
        if !saw_open && line.trim_end().ends_with(';') {
            return i + 1;
        }
        // Don't scan forever on unbalanced macros/strings
        if i - start_idx > 2_000 {
            return i + 1;
        }
    }
    start_idx + 1
}

/// Build a compact working-set symbol atlas across up to `max_files` source
/// files (used by `prewalk` to give the model an immediate architectural map
/// without reading whole files).
pub fn working_set_atlas(
    cwd: &std::path::Path,
    paths: &[PathBuf],
    max_files: usize,
    max_symbols_per_file: usize,
) -> String {
    const CODE_EXTS: &[&str] = &[
        "rs", "py", "ts", "tsx", "js", "jsx", "go", "c", "cc", "cpp", "h", "hpp", "java", "kt",
    ];
    let mut rows = Vec::new();
    for p in paths {
        if rows.len() >= max_files {
            break;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !CODE_EXTS.contains(&ext.as_str()) {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(p) else {
            continue;
        };
        let lines: Vec<String> = text.lines().take(1_500).map(str::to_string).collect();
        let syms = heuristic_outline(p, &lines);
        if syms.is_empty() {
            continue;
        }
        let rel = p.strip_prefix(cwd).unwrap_or(p).display();
        let brief: Vec<String> = syms
            .iter()
            .take(max_symbols_per_file)
            .map(|s| {
                format!(
                    "{} {}(L{}-{})",
                    s.kind, s.qualified, s.start_line, s.end_line
                )
            })
            .collect();
        let more = if syms.len() > max_symbols_per_file {
            format!(" (+{} more)", syms.len() - max_symbols_per_file)
        } else {
            String::new()
        };
        rows.push(format!("- {rel}: {}{more}", brief.join(", ")));
    }
    rows.join("\n")
}

/// Extracted text over this size parks on the spill store; the model
/// gets a capped excerpt plus the `spill://` pointer.
const EXTRACT_SPILL_AT: usize = 32 * 1024;
/// Raw PDF files over this are refused (extraction reads them whole).
const PDF_RAW_CAP: u64 = 64 * 1024 * 1024;
/// Raw tar files over this are refused (tar parsing reads them whole).
const TAR_RAW_CAP: u64 = 256 * 1024 * 1024;
/// Decompressed gzip/tar content cap (zip-bomb guard).
const ARCHIVE_DECOMP_CAP: usize = 64 * 1024 * 1024;
/// Per-archive-member extraction cap.
const MEMBER_CAP: usize = 16 * 1024 * 1024;
/// Maximum bytes buffered for a single line (prevents OOM on newline-free files).
const MAX_LINE_BYTES: usize = 2 * 1024 * 1024;

/// Read a single line up to `cap` bytes; any remainder past `cap` up to
/// the next newline is discarded without allocating.
fn read_line_capped<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    cap: usize,
) -> std::io::Result<usize> {
    buf.clear();
    let n = reader.take(cap as u64).read_until(b'\n', buf)?;
    if n == cap && !buf.ends_with(b"\n") {
        loop {
            let avail = reader.fill_buf()?;
            if avail.is_empty() {
                break;
            }
            if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                reader.consume(pos + 1);
                break;
            }
            let len = avail.len();
            reader.consume(len);
        }
    }
    Ok(n)
}

/// Read up to `max` leading bytes of a file (binary sniffing / magic).
pub(crate) fn file_head(path: &std::path::Path, max: usize) -> Vec<u8> {
    let Ok(mut f) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let mut buf = vec![0u8; max];
    let n = f.read(&mut buf).unwrap_or(0);
    buf.truncate(n);
    buf
}

/// Binary sniff: NUL byte anywhere or a high control-byte ratio (>10%)
/// marks a file binary. Invalid UTF-8 alone is not binary (lossy line
/// decoding stays supported for files with one bad byte).
pub(crate) fn looks_binary(head: &[u8]) -> bool {
    if head.is_empty() {
        return false;
    }
    if head.contains(&0) {
        return true;
    }
    let control = head
        .iter()
        .filter(|&&b| matches!(b, 0x01..=0x08 | 0x0B | 0x0E..=0x1F | 0x7F))
        .count();
    control * 10 > head.len()
}

/// Concise magic-type summary for binary refusal messages.
pub(crate) fn magic_type(head: &[u8]) -> &'static str {
    if head.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        "PNG image"
    } else if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "JPEG image"
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        "GIF image"
    } else if head.len() >= 12 && head.starts_with(b"RIFF") && &head[8..12] == b"WEBP" {
        "WebP image"
    } else if head.starts_with(b"%PDF-") {
        "PDF document"
    } else if head.starts_with(b"PK\x03\x04") || head.starts_with(b"PK\x05\x06") {
        "ZIP archive"
    } else if head.starts_with(&[0x1f, 0x8b]) {
        "gzip stream"
    } else if head.starts_with(&[0x7F, b'E', b'L', b'F']) {
        "ELF executable"
    } else if head.starts_with(&[0xCF, 0xFA, 0xED, 0xFE])
        || head.starts_with(&[0xFE, 0xED, 0xFA, 0xCF])
    {
        "Mach-O executable"
    } else if head.starts_with(b"MZ") {
        "PE executable"
    } else if head.starts_with(b"\0asm") {
        "WebAssembly module"
    } else if head.starts_with(b"SQLite format 3\0") {
        "SQLite database"
    } else {
        "binary data"
    }
}

/// Blocking worker: the whole read — metadata, listing, minting, image
/// sniffing/base64, rich-format extraction, line windowing.
#[allow(clippy::too_many_arguments)]
fn read_blocking(
    path: &std::path::Path,
    offset: usize,
    limit: usize,
    with_hashes: bool,
    cap_mb: u32,
    ledger: &std::sync::Arc<parking_lot::Mutex<crate::hands::Ledger>>,
    spill: &std::sync::Arc<crate::hands::Spill>,
    archive_entry: Option<&str>,
) -> ToolOutput {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    if meta.is_dir() {
        return list_dir(path);
    }
    if !meta.is_file() {
        return ToolOutput::err(format!(
            "read {}: refusing non-regular file (FIFO, socket, or device)",
            path.display()
        ));
    }

    // rich formats first: magic-byte detection on the file head
    let mut head = [0u8; 262];
    let head_len = std::fs::File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .unwrap_or(0);
    let kind = crate::readers::classify(&head[..head_len]);
    if archive_entry.is_some()
        && matches!(
            kind,
            crate::readers::Kind::Other | crate::readers::Kind::Sqlite
        )
    {
        return ToolOutput::err(format!(
            "read {}: archive_entry was given, but the file has no zip/tar/gzip \
             signature — it is not an archive",
            path.display()
        ));
    }
    match kind {
        crate::readers::Kind::Pdf => return read_pdf(path, meta, offset, limit, ledger, spill),
        crate::readers::Kind::Zip => return read_zip(path, offset, limit, archive_entry, spill),
        crate::readers::Kind::Gzip | crate::readers::Kind::Tar => {
            return read_tar(path, kind, meta, offset, limit, archive_entry, spill);
        }
        crate::readers::Kind::Sqlite => return read_sqlite(path, offset, limit, spill),
        crate::readers::Kind::Other => {}
    }

    // extension-driven rich text formats (notebooks, CSV/TSV previews)
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "ipynb" {
        if meta.len() > PDF_RAW_CAP {
            return ToolOutput::err(format!(
                "read {}: notebook is {:.1} MB, over the {} MB read cap",
                path.display(),
                meta.len() as f64 / (1024.0 * 1024.0),
                PDF_RAW_CAP / (1024 * 1024)
            ));
        }
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
        };
        let text = String::from_utf8_lossy(&bytes);
        return match crate::readers::ipynb_text(&text) {
            Ok(rendered) => {
                ledger.lock().mint(path, &meta);
                render_extracted(rendered, "notebook", offset, limit, spill)
            }
            Err(e) => ToolOutput::err(format!("read {}: {e}", path.display())),
        };
    }
    if ext == "csv" || ext == "tsv" {
        if meta.len() > PDF_RAW_CAP {
            return ToolOutput::err(format!(
                "read {}: table is {:.1} MB, over the {} MB read cap",
                path.display(),
                meta.len() as f64 / (1024.0 * 1024.0),
                PDF_RAW_CAP / (1024 * 1024)
            ));
        }
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
        };
        let text = String::from_utf8_lossy(&bytes);
        let delim = if ext == "tsv" { '\t' } else { ',' };
        let preview = crate::readers::table_preview(&text, delim);
        ledger.lock().mint(path, &meta);
        return ToolOutput::ok(preview);
    }

    // image files: sniff by magic bytes, cap size, return a
    // placeholder plus the base64 payload for the vision wire
    if let Some(media_type) = sniff_image_type(path) {
        if cap_mb > 0 && meta.len() > cap_mb as u64 * 1024 * 1024 {
            return ToolOutput::err(format!(
                "read {}: image is {:.1} MB, over the {} MB cap \
                 ([tools.read] max_image_mb)",
                path.display(),
                meta.len() as f64 / (1024.0 * 1024.0),
                cap_mb
            ));
        }
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
        };
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("image");
        let kb = bytes.len().div_ceil(1024);
        ledger.lock().mint(path, &meta);
        return ToolOutput {
            content: format!("[image {name} {kb}KB]\n"),
            is_error: false,
            spill: None,
            images: vec![ka_protocol::ImagePart {
                data: b64_encode(&bytes),
                media_type: media_type.to_string(),
            }],
        };
    }

    // binary guard: sniff the first 8 KiB before lossy decoding; a
    // refused binary file is never minted into the edit ledger.
    let head = file_head(path, 8192);
    if looks_binary(&head) {
        return ToolOutput::err(format!(
            "read {}: binary file ({}; {}) — refusing to render bytes as text",
            path.display(),
            magic_type(&head),
            human_bytes(meta.len() as usize)
        ));
    }
    ledger.lock().mint(path, &meta);

    // stream the file line by line: never materialize the whole text,
    // keep only the requested window (lossy per line — one bad byte
    // must not fail the whole read)
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    let mut reader = std::io::BufReader::new(file);
    let start = offset.saturating_sub(1);
    let mut total = 0usize;
    let mut window: Vec<String> = Vec::new();
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match read_line_capped(&mut reader, &mut buf, MAX_LINE_BYTES) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
        }
        if total >= start && window.len() < limit {
            let mut line = String::from_utf8_lossy(&buf).into_owned();
            if line.ends_with('\n') {
                line.pop();
                if line.ends_with('\r') {
                    line.pop();
                }
            }
            if total == 0 {
                if let Some(rest) = line.strip_prefix('\u{FEFF}') {
                    line = rest.to_string();
                }
            }
            window.push(line);
        }
        total += 1;
    }
    ToolOutput::ok(render_window_fmt(start, &window, total, with_hashes))
}

/// Numbered-line rendering shared by the streaming path and the
/// extraction paths: `N\tline` (or `N:hh\tline` when `with_hashes` is
/// set) rows under the byte cap, plus a remainder trailer when more
/// lines exist.
fn render_window(start: usize, window: &[String], total: usize) -> String {
    render_window_fmt(start, window, total, false)
}

fn render_window_fmt(start: usize, window: &[String], total: usize, with_hashes: bool) -> String {
    let mut out = String::new();
    let mut bytes = 0usize;
    for (i, line) in window.iter().enumerate() {
        let num = start + i + 1;
        let numbered = if with_hashes {
            format!("{num}:{}\t{line}\n", line_hash(line))
        } else {
            format!("{num}\t{line}\n")
        };
        bytes += numbered.len();
        if bytes > MAX_BYTES {
            out.push_str("[...byte cap reached; narrow with offset/limit]\n");
            break;
        }
        out.push_str(&numbered);
    }
    let end = start + window.len();
    if end < total {
        out.push_str(&format!(
            "[...{} of {} lines shown; lines {}-{} remain]\n",
            end - start,
            total,
            end + 1,
            total
        ));
    }
    if out.is_empty() {
        out.push_str("(empty file)\n");
    }
    out
}

/// Render extracted (already in-memory) text with the same numbered
/// window the streaming path uses; text over [`EXTRACT_SPILL_AT`] parks
/// on the spill store and the excerpt points at it.
fn render_extracted(
    text: String,
    label: &str,
    offset: usize,
    limit: usize,
    spill: &crate::hands::Spill,
) -> ToolOutput {
    if text.trim().is_empty() {
        return ToolOutput::ok(format!("({label} contains no extractable text)\n"));
    }
    if text.len() > EXTRACT_SPILL_AT {
        let kb = text.len().div_ceil(1024);
        let pointer = spill.park(&text).ok();
        let mut excerpt: String = text.chars().take(20_000).collect();
        excerpt.push('\n');
        let lines: Vec<String> = excerpt.lines().map(str::to_string).collect();
        let start = offset.saturating_sub(1);
        let window: Vec<String> = lines.iter().skip(start).take(limit).cloned().collect();
        let mut out = render_window(start, &window, lines.len());
        match pointer {
            Some(ptr) => {
                out.push_str(&format!(
                    "[{label} is {kb} KB — full text parked at {ptr}]\n"
                ));
                let mut tool = ToolOutput::ok(out);
                tool.spill = Some(ptr);
                return tool;
            }
            None => out.push_str(&format!(
                "[{label} is {kb} KB; the spill store rejected the full text]"
            )),
        }
        return ToolOutput::ok(out);
    }
    let lines: Vec<String> = text.lines().map(str::to_string).collect();
    let start = offset.saturating_sub(1);
    let window: Vec<String> = lines.iter().skip(start).take(limit).cloned().collect();
    ToolOutput::ok(render_window(start, &window, lines.len()))
}

/// PDF text extraction: whole file (size-capped), page order from the
/// page tree. PDFs mint into the ledger like any file read.
fn read_pdf(
    path: &std::path::Path,
    meta: std::fs::Metadata,
    offset: usize,
    limit: usize,
    ledger: &std::sync::Arc<parking_lot::Mutex<crate::hands::Ledger>>,
    spill: &std::sync::Arc<crate::hands::Spill>,
) -> ToolOutput {
    if meta.len() > PDF_RAW_CAP {
        return ToolOutput::err(format!(
            "read {}: the PDF is {:.1} MB, over the {} MB extraction cap",
            path.display(),
            meta.len() as f64 / (1024.0 * 1024.0),
            PDF_RAW_CAP / (1024 * 1024)
        ));
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    match crate::readers::pdf_text(&bytes) {
        Ok(text) => {
            ledger.lock().mint(path, &meta);
            render_extracted(text, "PDF text", offset, limit, spill)
        }
        Err(e) => ToolOutput::err(format!("read {}: {e}", path.display())),
    }
}

/// ZIP family: an Office Open XML container (xlsx workbook, docx
/// document) read as itself renders semantically; otherwise no
/// `archive_entry` → member listing, with one → that member's raw text
/// (also for xlsx/docx: an explicit member always reads raw). Archives
/// are NOT minted into the ledger (they are not edit targets).
fn read_zip(
    path: &std::path::Path,
    offset: usize,
    limit: usize,
    entry: Option<&str>,
    spill: &std::sync::Arc<crate::hands::Spill>,
) -> ToolOutput {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    let dir = match crate::readers::ZipDir::open(&mut file) {
        Ok(d) => d,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    let Some(entry) = entry else {
        if let Some(rendered) = read_ooxml(path, &dir, &mut file) {
            return match rendered {
                Ok((text, label)) => render_extracted(text, label, offset, limit, spill),
                Err(e) => ToolOutput::err(format!("read {}: {e}", path.display())),
            };
        }
        return ToolOutput::ok(dir.listing());
    };
    match dir.read(&mut file, entry, MEMBER_CAP) {
        Ok(bytes) => {
            if bytes.len() > MEMBER_CAP || bytes.contains(&0) {
                // binary member (class files, images, native libs):
                // lossy decoding would just render garbage
                return ToolOutput::ok(format!(
                    "[archive entry '{entry}' is binary — {} bytes; text \
                     extraction not supported]\n",
                    human_bytes(bytes.len())
                ));
            }
            render_extracted(
                String::from_utf8_lossy(&bytes).into_owned(),
                &format!("archive entry '{entry}'"),
                offset,
                limit,
                spill,
            )
        }
        Err(e) => ToolOutput::err(format!("read {}: {e}", path.display())),
    }
}

/// An OOXML document inside a ZIP: a workbook when `xl/workbook.xml`
/// is present (or an `.xlsx` with `xl/` parts), a document when
/// `word/document.xml` is (or a `.docx` with `word/` parts); `None`
/// for any other archive. The text comes with the label the excerpt
/// trailer names.
fn read_ooxml(
    path: &std::path::Path,
    dir: &crate::readers::ZipDir,
    file: &mut std::fs::File,
) -> Option<Result<(String, &'static str), String>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let has_parts = |prefix: &str| dir.entries().iter().any(|e| e.name.starts_with(prefix));
    let is_xlsx = dir.find("xl/workbook.xml").is_some() || (ext == "xlsx" && has_parts("xl/"));
    let is_docx = dir.find("word/document.xml").is_some() || (ext == "docx" && has_parts("word/"));
    if is_xlsx {
        Some(crate::readers::xlsx_text(dir, file).map(|text| (text, "workbook")))
    } else if is_docx {
        Some(crate::readers::docx_text(dir, file).map(|text| (text, "document")))
    } else {
        None
    }
}

/// SQLite database (`SQLite format 3` magic): header, schema DDL and
/// per-table row counts with sample rows, parsed straight off the
/// bytes — no SQL runs. Never minted into the ledger (not an edit
/// target).
fn read_sqlite(
    path: &std::path::Path,
    offset: usize,
    limit: usize,
    spill: &std::sync::Arc<crate::hands::Spill>,
) -> ToolOutput {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    match crate::readers::sqlite_text(&mut file) {
        Ok(text) => render_extracted(text, "database", offset, limit, spill),
        Err(e) => ToolOutput::err(format!("read {}: {e}", path.display())),
    }
}

/// tar / tar.gz: listing or member read, like zip. A gzip that is not
/// a tar inside (a plain `.gz` file) renders as text.
fn read_tar(
    path: &std::path::Path,
    kind: crate::readers::Kind,
    meta: std::fs::Metadata,
    offset: usize,
    limit: usize,
    entry: Option<&str>,
    spill: &std::sync::Arc<crate::hands::Spill>,
) -> ToolOutput {
    let raw_cap = match kind {
        crate::readers::Kind::Gzip => ARCHIVE_DECOMP_CAP as u64,
        _ => TAR_RAW_CAP,
    };
    if meta.len() > raw_cap {
        return ToolOutput::err(format!(
            "read {}: the archive is {:.1} MB, over the {} MB extraction cap",
            path.display(),
            meta.len() as f64 / (1024.0 * 1024.0),
            raw_cap / (1024 * 1024)
        ));
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    let payload = if kind == crate::readers::Kind::Gzip {
        match crate::readers::gunzip(&bytes, ARCHIVE_DECOMP_CAP) {
            Ok(p) => p,
            Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
        }
    } else {
        bytes
    };
    // tar inside, or a plain gzip'd file?
    let looks_tar = payload.len() >= 262 && &payload[257..262] == b"ustar";
    if !looks_tar {
        let text = String::from_utf8_lossy(&payload).into_owned();
        return render_extracted(text, "decompressed gzip content", offset, limit, spill);
    }
    let entries = match crate::readers::tar_entries(&payload) {
        Ok(e) => e,
        Err(e) => return ToolOutput::err(format!("read {}: {e}", path.display())),
    };
    let Some(entry) = entry else {
        return ToolOutput::ok(crate::readers::tar_listing(&entries));
    };
    let Some(te) = entries.iter().find(|e| e.name == entry) else {
        return ToolOutput::err(format!(
            "read {}: entry '{entry}' not found in the archive — read it without \
             archive_entry for the member listing",
            path.display()
        ));
    };
    if te.is_dir {
        return ToolOutput::err(format!(
            "read {}: archive entry '{entry}' is a directory",
            path.display()
        ));
    }
    match crate::readers::tar_entry_data(&payload, te, MEMBER_CAP) {
        Ok(data) => {
            if data.contains(&0) {
                return ToolOutput::ok(format!(
                    "[archive entry '{entry}' is binary — {} bytes; text \
                     extraction not supported]\n",
                    human_bytes(data.len())
                ));
            }
            render_extracted(
                String::from_utf8_lossy(data).into_owned(),
                &format!("archive entry '{entry}'"),
                offset,
                limit,
                spill,
            )
        }
        Err(e) => ToolOutput::err(format!("read {}: {e}", path.display())),
    }
}

fn human_bytes(n: usize) -> String {
    if n < 1024 {
        format!("{n} B")
    } else {
        format!("{:.1} KB", n as f64 / 1024.0)
    }
}

fn list_dir(path: &std::path::Path) -> ToolOutput {
    let Ok(entries) = std::fs::read_dir(path) else {
        return ToolOutput::err(format!("read {}: cannot list", path.display()));
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| e.ok())
        .take(500)
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                format!("{name}/")
            } else {
                name
            }
        })
        .collect();
    names.sort();
    if names.is_empty() {
        return ToolOutput::ok("(empty directory)");
    }
    ToolOutput::ok(names.join("\n"))
}

/// Detect an image file by its leading magic bytes. Returns the IANA
/// media type.
fn sniff_image_type(path: &std::path::Path) -> Option<&'static str> {
    let mut head = [0u8; 12];
    let n = std::fs::File::open(path).ok()?.read(&mut head).ok()?;
    let h = &head[..n];
    if h.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if h.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if h.starts_with(b"GIF87a") || h.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if h.len() >= 12 && h.starts_with(b"RIFF") && &h[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// Minimal standard base64 encoder (keeps ka dependency-free).
fn b64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

pub(crate) fn resolve(ctx: &HandContext, p: &str) -> PathBuf {
    let expanded = if let Some(rest) = p.strip_prefix("~/") {
        std::env::var("HOME")
            .map(|h| PathBuf::from(h).join(rest))
            .unwrap_or_else(|_| PathBuf::from(p))
    } else {
        PathBuf::from(p)
    };
    if expanded.is_absolute() {
        return expanded;
    }
    let primary = ctx.cwd.join(&expanded);
    if primary.exists() {
        return primary;
    }
    // Multi-root workspace convenience: a relative path that exists only
    // inside an authorized extra root resolves there (absolute paths
    // always work directly).
    if !expanded.starts_with(".") {
        for root in &ctx.extra_dirs {
            let candidate = root.join(&expanded);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    primary
}

/// Resolve `raw` against `ctx.cwd` (expanding `~/`) and lexically
/// normalize `..`/`.` while canonicalizing the deepest existing
/// ancestor to defeat symlink escapes.
#[allow(dead_code)]
pub(crate) fn resolve_normalized(ctx: &HandContext, raw: &str) -> PathBuf {
    super::protected::canonicalize_deepest(&resolve(ctx, raw))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;
    use crate::hands::Ledger;

    fn ctx_for(dir: &std::path::Path) -> HandContext {
        HandContext {
            extra_dirs: Vec::new(),
            cwd: dir.to_path_buf(),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            spill: Arc::new(super::super::Spill::new()),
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
    async fn reads_numbered_lines_with_range() {
        let dir = std::env::temp_dir().join(format!("ka-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("f.txt"), "l1\nl2\nl3\nl4\nl5\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand
            .execute(&json!({"path": "f.txt", "offset": 2, "limit": 2}), &ctx)
            .await;
        assert!(!out.is_error);
        assert_eq!(
            out.content,
            "2\tl2\n3\tl3\n[...2 of 5 lines shown; lines 4-5 remain]\n"
        );
        assert!(
            ctx.ledger.lock().verify(&dir.join("f.txt")).is_ok(),
            "read must mint ledger"
        );
        let hashed = ReadHand
            .execute(
                &json!({"path": "f.txt", "offset": 2, "limit": 2, "hashes": true}),
                &ctx,
            )
            .await;
        assert!(!hashed.is_error);
        let h2 = line_hash("l2");
        let h3 = line_hash("l3");
        assert_eq!(
            hashed.content,
            format!("2:{h2}\tl2\n3:{h3}\tl3\n[...2 of 5 lines shown; lines 4-5 remain]\n")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_huge_file_returns_window() {
        let dir = std::env::temp_dir().join(format!("ka-read-huge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("huge.txt");
        // ~200k lines written incrementally — the reader must never
        // materialize the whole file, only the requested window
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&path).unwrap();
            for i in 1..=200_000u32 {
                writeln!(f, "line-{i}").unwrap();
            }
        }
        let ctx = ctx_for(&dir);
        let out = ReadHand
            .execute(
                &json!({"path": "huge.txt", "offset": 199_995, "limit": 3}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(
            out.content,
            "199995\tline-199995\n199996\tline-199996\n199997\tline-199997\n\
             [...3 of 200000 lines shown; lines 199998-200000 remain]\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn invalid_utf8_lines_decode_lossily() {
        // deliberate behavior change vs the old read_to_string (which
        // hard-failed the whole read): one bad byte must not lose the
        // good lines around it — lines decode per-line with U+FFFD
        let dir = std::env::temp_dir().join(format!("ka-read-utf8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mixed.bin");
        std::fs::write(&path, b"ok line\n\xff\xfe bad bytes\nend line\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "mixed.bin"}), &ctx).await;
        assert!(
            !out.is_error,
            "lossy decode must not error: {}",
            out.content
        );
        assert!(out.content.contains("ok line"), "{}", out.content);
        assert!(out.content.contains("end line"), "{}", out.content);
        assert!(
            out.content.contains('\u{FFFD}'),
            "replacement char marks the bad line: {}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn missing_file_is_error() {
        let ctx = ctx_for(std::path::Path::new("/tmp"));
        let out = ReadHand
            .execute(&json!({"path": "definitely-missing-ka"}), &ctx)
            .await;
        assert!(out.is_error);
    }

    #[tokio::test]
    async fn lists_directories() {
        let dir = std::env::temp_dir().join(format!("ka-read-dir-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.txt"), "x").unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "."}), &ctx).await;
        assert!(!out.is_error);
        assert!(out.content.contains("a.txt"));
        assert!(out.content.contains("sub/"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_returns_image_part_for_png() {
        let dir = std::env::temp_dir().join(format!("ka-read-img-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // 1x1 transparent PNG
        let png: &[u8] = &[
            0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52,
        ];
        std::fs::write(dir.join("pic.png"), png).unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand
            .execute(&serde_json::json!({"path": "pic.png"}), &ctx)
            .await;
        assert!(!out.is_error, "{:?}", out.content);
        assert_eq!(out.images.len(), 1);
        assert_eq!(out.images[0].media_type, "image/png");
        assert_eq!(out.images[0].data, b64_encode(png));
        assert!(out.content.contains("[image pic.png"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_image_respects_max_image_mb() {
        let dir = std::env::temp_dir().join(format!("ka-read-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let jpeg: &[u8] = &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
        std::fs::write(dir.join("big.jpg"), jpeg).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.max_image_mb = 0; // 0 = unlimited
        let out = ReadHand
            .execute(&serde_json::json!({"path": "big.jpg"}), &ctx)
            .await;
        assert!(!out.is_error);
        assert_eq!(out.images[0].media_type, "image/jpeg");

        // 1.1 MB file against a 1 MB cap
        let mut big: Vec<u8> = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
        big.resize(1100 * 1024, 0);
        std::fs::write(dir.join("big.jpg"), &big).unwrap();
        let mut ctx = ctx_for(&dir);
        ctx.max_image_mb = 1;
        let out = ReadHand
            .execute(&serde_json::json!({"path": "big.jpg"}), &ctx)
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("max_image_mb"), "{}", out.content);
        assert!(out.images.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn b64_encode_matches_known_vectors() {
        assert_eq!(b64_encode(b""), "");
        assert_eq!(b64_encode(b"f"), "Zg==");
        assert_eq!(b64_encode(b"fo"), "Zm8=");
        assert_eq!(b64_encode(b"foo"), "Zm9v");
        assert_eq!(b64_encode(b"foob"), "Zm9vYg==");
        assert_eq!(b64_encode(b"fooba"), "Zm9vYmE=");
        assert_eq!(b64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn sniff_rejects_text_files() {
        let dir = std::env::temp_dir().join(format!("ka-read-sniff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("plain.txt");
        std::fs::write(&p, "just text\n").unwrap();
        assert_eq!(sniff_image_type(&p), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ------------------------------------------- rich readers (lote 8)

    use crate::readers::fixtures as fx;

    #[tokio::test]
    async fn read_pdf_extracts_text_in_page_order_and_mints() {
        let dir = std::env::temp_dir().join(format!("ka-read-pdf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = fx::pdf(
            &[
                "BT (alpha page) Tj ET",
                "BT (beta page) Tj ET",
                "BT (gamma page) Tj ET",
            ],
            true,
        );
        std::fs::write(dir.join("doc.pdf"), &bytes).unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "doc.pdf"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        // page order: alpha < beta < gamma, pages separated by form feed
        let alpha = out.content.find("alpha page").unwrap();
        let beta = out.content.find("beta page").unwrap();
        let gamma = out.content.find("gamma page").unwrap();
        assert!(alpha < beta && beta < gamma, "{}", out.content);
        assert!(
            ctx.ledger.lock().is_tracked(&dir.join("doc.pdf")),
            "PDF reads mint into the ledger like file reads"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_pdf_spills_text_over_the_32kib_gate() {
        let dir = std::env::temp_dir().join(format!("ka-read-pdfbig-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // ~3000 lines ≈ 40 KB of extracted text — over the spill gate
        let mut body = String::from("BT\n");
        for i in 0..3000 {
            body.push_str(&format!("(filler line {i:05}) Tj T*\n"));
        }
        body.push_str("ET");
        let bytes = fx::pdf(&[&body], true);
        std::fs::write(dir.join("big.pdf"), &bytes).unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "big.pdf"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.spill.is_some(),
            "40 KB of text must spill: {:?}",
            out.spill
        );
        assert!(out.content.contains("spill://"), "{}", out.content);
        assert!(out.content.contains("KB"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_encrypted_pdf_is_a_clear_error() {
        let dir = std::env::temp_dir().join(format!("ka-read-pdfenc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = fx::encrypted_pdf(&["BT (locked) Tj ET"]);
        std::fs::write(dir.join("locked.pdf"), &bytes).unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "locked.pdf"}), &ctx).await;
        assert!(out.is_error);
        assert!(out.content.contains("encrypted"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_zip_lists_members_and_reads_entries_without_minting() {
        let dir = std::env::temp_dir().join(format!("ka-read-zip-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = fx::zip(&[
            ("src/", b"", false, false),
            (
                "src/main.rs",
                b"fn main() {\n    println!(\"hi\");\n}\n",
                true,
                false,
            ),
            ("README", b"stored\n", false, false),
        ]);
        std::fs::write(dir.join("app.jar"), &bytes).unwrap();
        let ctx = ctx_for(&dir);

        // no archive_entry: the member listing
        let out = ReadHand.execute(&json!({"path": "app.jar"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("(3 entries)"), "{}", out.content);
        assert!(out.content.contains("src/main.rs"), "{}", out.content);

        // archive_entry: the member's text
        let out = ReadHand
            .execute(
                &json!({"path": "app.jar", "archive_entry": "src/main.rs"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("println!"), "{}", out.content);

        // archives never mint into the ledger (not edit targets)
        assert!(
            !ctx.ledger.lock().is_tracked(&dir.join("app.jar")),
            "archive reads must not mint ledger stamps"
        );

        // a missing member names the listing escape hatch
        let out = ReadHand
            .execute(
                &json!({"path": "app.jar", "archive_entry": "nope.txt"}),
                &ctx,
            )
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("not found"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn read_tar_gz_reads_members_through_gzip() {
        let dir = std::env::temp_dir().join(format!("ka-read-tgz-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let inner = fx::tar(&[("pkg/crate.txt", b"tar gz member\n")]);
        std::fs::write(dir.join("bundle.tar.gz"), fx::gzip(&inner)).unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand
            .execute(
                &json!({"path": "bundle.tar.gz", "archive_entry": "pkg/crate.txt"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("tar gz member"), "{}", out.content);

        // listing works too
        let out = ReadHand
            .execute(&json!({"path": "bundle.tar.gz"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("pkg/crate.txt"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn archive_entry_on_a_non_archive_is_an_error() {
        let dir = std::env::temp_dir().join(format!("ka-read-noarch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plain.txt"), "not an archive\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand
            .execute(
                &json!({"path": "plain.txt", "archive_entry": "inside.txt"}),
                &ctx,
            )
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("not an archive"), "{}", out.content);
        // and the plain read of the same file still works + mints
        let out = ReadHand.execute(&json!({"path": "plain.txt"}), &ctx).await;
        assert!(!out.is_error);
        assert!(ctx.ledger.lock().is_tracked(&dir.join("plain.txt")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn structural_outline_and_symbol_read_with_ledger_mint() {
        let dir = std::env::temp_dir().join(format!("ka-read-struct-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("sample.rs");
        std::fs::write(
            &src,
            "pub struct Engine {\n    x: u32,\n}\n\nimpl Engine {\n    pub fn run(&self) -> u32 {\n        self.x + 1\n    }\n}\n",
        )
        .unwrap();
        let ctx = ctx_for(&dir);

        let outline = ReadHand
            .execute(&json!({"path": "sample.rs", "outline": true}), &ctx)
            .await;
        assert!(!outline.is_error, "{}", outline.content);
        assert!(
            outline.content.contains("Engine::run"),
            "{}",
            outline.content
        );
        assert!(outline.content.contains("struct"), "{}", outline.content);

        let sym = ReadHand
            .execute(
                &json!({"path": "sample.rs", "symbol": "Engine::run", "hashes": true}),
                &ctx,
            )
            .await;
        assert!(!sym.is_error, "{}", sym.content);
        assert!(sym.content.contains("self.x + 1"), "{}", sym.content);
        assert!(
            sym.content.contains(&format!(
                "6:{}",
                line_hash("    pub fn run(&self) -> u32 {")
            )),
            "{}",
            sym.content
        );
        assert!(
            ctx.ledger.lock().is_tracked(&src),
            "symbol read must mint file into ledger"
        );

        let atlas = working_set_atlas(&dir, std::slice::from_ref(&src), 8, 8);
        assert!(atlas.contains("sample.rs"), "{atlas}");
        assert!(atlas.contains("Engine::run"), "{atlas}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn binary_guard_refuses_and_does_not_mint_ledger() {
        let dir = std::env::temp_dir().join(format!("ka-read-binary-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("blob.bin");
        let mut bytes = vec![0x7F, b'E', b'L', b'F', 0, 1, 2, 3];
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes.resize(1024, 0);
        std::fs::write(&path, &bytes).unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "blob.bin"}), &ctx).await;
        assert!(out.is_error, "{}", out.content);
        assert!(out.content.contains("binary"), "{}", out.content);
        assert!(
            out.content.contains("ELF"),
            "magic summary: {}",
            out.content
        );
        assert!(
            !ctx.ledger.lock().is_tracked(&path),
            "refused binary must NOT be minted into the edit ledger"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn reads_jupyter_notebook_cells_and_omits_image_outputs() {
        let dir = std::env::temp_dir().join(format!("ka-read-ipynb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let notebook = serde_json::json!({
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": ["# Title\n", "some **markdown**"]},
                {"cell_type": "code", "execution_count": 1, "metadata": {},
                 "source": ["print('hello')\n", "x = 1"],
                 "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["hello\n"]},
                    {"output_type": "display_data", "metadata": {}, "data": {
                        "image/png": "iVBORw0KGgoAAAANSUhEUg==",
                        "text/plain": ["<Figure>"]
                    }}
                 ]}
            ],
            "metadata": {"kernelspec": {"language": "python"}},
            "nbformat": 4, "nbformat_minor": 5
        });
        std::fs::write(
            dir.join("demo.ipynb"),
            serde_json::to_string(&notebook).unwrap(),
        )
        .unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "demo.ipynb"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("# Title"), "{}", out.content);
        assert!(out.content.contains("some **markdown**"), "{}", out.content);
        assert!(out.content.contains("print('hello')"), "{}", out.content);
        assert!(out.content.contains("hello"), "{}", out.content);
        assert!(
            out.content.contains("[image output omitted"),
            "{}",
            out.content
        );
        assert!(ctx.ledger.lock().is_tracked(&dir.join("demo.ipynb")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn reads_csv_as_aligned_preview_with_row_count() {
        let dir = std::env::temp_dir().join(format!("ka-read-csv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("data.csv"), "name,age\nAlice,30\n\"Bob, Jr.\",4\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand.execute(&json!({"path": "data.csv"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("name"), "{}", out.content);
        assert!(out.content.contains("Alice"), "{}", out.content);
        assert!(out.content.contains("Bob, Jr."), "{}", out.content);
        assert!(out.content.contains("3 rows total"), "{}", out.content);
        assert!(out.content.contains("2 data rows"), "{}", out.content);
        assert!(
            out.content.contains("-+-"),
            "aligned separator: {}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn strips_utf8_bom_from_first_line_for_hash_anchors() {
        let dir = std::env::temp_dir().join(format!("ka-read-bom-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bom.txt");
        std::fs::write(&path, "\u{FEFF}first\nsecond\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = ReadHand
            .execute(&json!({"path": "bom.txt", "hashes": true}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let expected = format!("1:{}\tfirst\n", line_hash("first"));
        assert!(out.content.starts_with(&expected), "got: {}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
