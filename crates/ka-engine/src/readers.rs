//! Rich file readers behind the `read` hand: plain-text extraction
//! from PDF documents, Office Open XML documents and spreadsheets,
//! SQLite databases, ZIP-family containers plus tar (optionally
//! gzip-wrapped) archives — detected by magic bytes, not extensions.
//!
//! Scope of v1 (deliberate, documented for the model):
//! - **PDF**: text extraction only. Objects are found by scanning the
//!   classic `N G obj … endobj` form plus compressed `/ObjStm` object
//!   streams (xref is not needed); page order comes from the catalog →
//!   `/Pages` → `/Kids` tree, and page text from the `/Contents`
//!   streams' `Tj`/`TJ` operators with FlateDecode inflation and basic
//!   `ToUnicode` CMap hex mappings when present (otherwise UTF-16BE
//!   hex / UTF-8 / Latin-1 fallback). Encrypted PDFs are refused with a
//!   clear error; a file whose page tree cannot be resolved falls back
//!   to all text-like streams in object order, flagged in the output.
//! - **ZIP family** (`.zip`, `.jar`, `.apk`, `.whl`, … — anything with
//!   the `PK` magic): own local-header + central-directory parser.
//!   Store + deflate entries only (flate2 raw deflate); no zip64, no
//!   encrypted entries, no bzip2/lzma methods. Entry integrity is
//!   CRC32-checked.
//! - **tar**: USTAR/GNU header parsing with checksum validation,
//!   including GNU long-name (`L`) entries. `.tar.gz`/`.tgz` decompress
//!   through gzip (multi-member) first.
//! - **Jupyter notebooks**: `.ipynb` JSON is rendered as markdown + code
//!   cells with text/error outputs; base64 image/SVG outputs are replaced
//!   by `[image output omitted, N bytes]`.
//! - **CSV/TSV**: clean aligned table preview (header row + row count).
//! - **XLSX** (a ZIP with `xl/workbook.xml`): every sheet in workbook
//!   order as a markdown table — the first non-empty row is the header
//!   (column letters for a single-row sheet), shared and inline strings,
//!   numbers, booleans, errors and cached formula results
//!   (`=<formula>` when a formula has no cached value); sparse cells land
//!   in their own column and each sheet is capped at 500 rows × 50
//!   columns with an explicit truncation notice.
//! - **DOCX** (a ZIP with `word/document.xml`): headings (`#`…`######`,
//!   through style ids, `styles.xml` style names or outline levels), list
//!   items (`- `, indented by level), tabs, line breaks and footnote
//!   markers, tables as markdown tables, footnotes/endnotes at the end.
//! - **SQLite** (by the `SQLite format 3` magic): the header,
//!   `sqlite_schema` DDL, and per user table a row count plus up to 5
//!   sample rows — read by walking the table b-trees (varints, records,
//!   overflow chains) straight off the bytes: no SQL is executed, no
//!   process is spawned. Blobs show as `<blob N bytes>`; a truncated or
//!   corrupt file is a clear error, never a panic.
//! - The OOXML parts of one document share a 16 MiB decompression
//!   budget, so a zip bomb cannot inflate a read.
//! - **PPTX/EPUB** stay out of scope: they list as raw ZIP members.
//!
//! Archives and databases are never minted into the read ledger by the
//! hand (they are not edit targets); PDFs are regular files and are.

use std::collections::{HashMap, HashSet};
use std::io::Read as _;
use std::io::Seek as _;

/// Binary container/format detected by magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `%PDF-` header.
    Pdf,
    /// `PK` signatures (zip and its aliases: jar/apk/whl/…).
    Zip,
    /// gzip stream (`1f 8b`) — usually a `.tar.gz`/`.tgz`.
    Gzip,
    /// `ustar` magic at offset 257.
    Tar,
    /// `SQLite format 3\0` database header.
    Sqlite,
    /// Nothing rich: plain text/image handling applies.
    Other,
}

/// Classify a file by its leading magic bytes (feed at least the first
/// 262 bytes so the tar offset-257 check can see the magic).
pub fn classify(head: &[u8]) -> Kind {
    if head.starts_with(b"%PDF-") {
        Kind::Pdf
    } else if head.starts_with(b"PK\x03\x04")
        || head.starts_with(b"PK\x05\x06")
        || head.starts_with(b"PK\x07\x08")
    {
        Kind::Zip
    } else if head.starts_with(&[0x1f, 0x8b]) {
        Kind::Gzip
    } else if head.len() >= 262 && &head[257..262] == b"ustar" {
        Kind::Tar
    } else if head.starts_with(b"SQLite format 3\0") {
        Kind::Sqlite
    } else {
        Kind::Other
    }
}

// -------------------------------------------------------- notebook/table

fn source_text(v: Option<&serde_json::Value>) -> String {
    match v {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(items)) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Render a Jupyter `.ipynb` JSON document as readable markdown/code cells.
pub fn ipynb_text(json_text: &str) -> Result<String, String> {
    let v: serde_json::Value = serde_json::from_str(json_text)
        .map_err(|e| format!("not a valid Jupyter notebook JSON: {e}"))?;
    let cells = v
        .get("cells")
        .and_then(|c| c.as_array())
        .ok_or_else(|| "Jupyter notebook has no `cells` array".to_string())?;
    let lang = v
        .get("metadata")
        .and_then(|m| m.get("kernelspec"))
        .and_then(|k| k.get("language"))
        .and_then(|l| l.as_str())
        .unwrap_or("python");
    let mut out = format!("# Notebook ({} cells)\n\n", cells.len());
    for (idx, cell) in cells.iter().enumerate() {
        let kind = cell
            .get("cell_type")
            .and_then(|s| s.as_str())
            .unwrap_or("cell");
        out.push_str(&format!("## Cell {} [{}]\n", idx + 1, kind));
        let source = source_text(cell.get("source"));
        if kind == "code" {
            out.push_str(&format!("```{lang}\n"));
            out.push_str(&source);
            if !source.is_empty() && !source.ends_with('\n') {
                out.push('\n');
            }
            out.push_str("```\n");
            if let Some(outputs) = cell.get("outputs").and_then(|o| o.as_array()) {
                for output in outputs {
                    let otype = output
                        .get("output_type")
                        .and_then(|s| s.as_str())
                        .unwrap_or("");
                    match otype {
                        "stream" => {
                            let text = source_text(output.get("text"));
                            if !text.trim().is_empty() {
                                out.push_str("[output]\n");
                                out.push_str(&text);
                                if !text.ends_with('\n') {
                                    out.push('\n');
                                }
                            }
                        }
                        "error" => {
                            let ename = output
                                .get("ename")
                                .and_then(|s| s.as_str())
                                .unwrap_or("Error");
                            let evalue =
                                output.get("evalue").and_then(|s| s.as_str()).unwrap_or("");
                            out.push_str(&format!("[error] {ename}: {evalue}\n"));
                        }
                        "execute_result" | "display_data" => {
                            let Some(data) = output.get("data").and_then(|d| d.as_object()) else {
                                continue;
                            };
                            if let Some(tp) = data.get("text/plain") {
                                let text = source_text(Some(tp));
                                if !text.trim().is_empty() {
                                    out.push_str("[output]\n");
                                    out.push_str(&text);
                                    if !text.ends_with('\n') {
                                        out.push('\n');
                                    }
                                }
                            }
                            for key in [
                                "image/png",
                                "image/jpeg",
                                "image/gif",
                                "image/webp",
                                "image/svg+xml",
                            ] {
                                if let Some(val) = data.get(key) {
                                    let raw_len = val
                                        .as_str()
                                        .map(str::len)
                                        .unwrap_or_else(|| source_text(Some(val)).len());
                                    let bytes = if key == "image/svg+xml" {
                                        raw_len
                                    } else {
                                        raw_len.saturating_mul(3) / 4
                                    };
                                    out.push_str(&format!(
                                        "[image output omitted, {bytes} bytes]\n"
                                    ));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        } else {
            out.push_str(&source);
            if !source.is_empty() && !source.ends_with('\n') {
                out.push('\n');
            }
        }
        out.push('\n');
    }
    if cells.is_empty() {
        out.push_str("(notebook contains no cells)\n");
    }
    Ok(out)
}

fn parse_delimited(text: &str, delim: char) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
            continue;
        }
        if c == '"' && field.is_empty() {
            in_quotes = true;
        } else if c == delim {
            row.push(std::mem::take(&mut field));
        } else if c == '\n' || c == '\r' {
            if c == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            row.push(std::mem::take(&mut field));
            rows.push(std::mem::take(&mut row));
        } else {
            field.push(c);
        }
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        rows.push(row);
    }
    rows
}

/// Render a clean aligned CSV/TSV table preview: header row, separator,
/// bounded data rows, and a row/column count trailer.
pub fn table_preview(text: &str, delim: char) -> String {
    const MAX_ROWS: usize = 50;
    const MAX_COLS: usize = 20;
    const CELL_WIDTH: usize = 40;
    let rows = parse_delimited(text, delim);
    if rows.is_empty() {
        return "(empty table)\n".to_string();
    }
    let total_rows = rows.len();
    let data_rows = total_rows.saturating_sub(1);
    let header = &rows[0];
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0).min(MAX_COLS);
    if cols == 0 {
        return "(empty table)\n".to_string();
    }
    let clip = |s: &str| -> String {
        let trimmed = s.trim_end_matches('\r').replace('\n', " ");
        if trimmed.chars().count() > CELL_WIDTH {
            let cut: String = trimmed.chars().take(CELL_WIDTH - 1).collect();
            format!("{cut}…")
        } else {
            trimmed
        }
    };
    let cell =
        |r: &Vec<String>, c: usize| -> String { r.get(c).map(|s| clip(s)).unwrap_or_default() };
    let mut widths = vec![0usize; cols];
    for (r_idx, row) in rows.iter().take(MAX_ROWS + 1).enumerate() {
        let _ = r_idx;
        for (c, w) in widths.iter_mut().enumerate() {
            *w = (*w).max(cell(row, c).chars().count());
        }
    }
    for w in &mut widths {
        *w = (*w).max(1);
    }
    let render_row = |row: &Vec<String>| -> String {
        let mut parts = Vec::with_capacity(cols);
        for (c, width) in widths.iter().enumerate() {
            let text = cell(row, c);
            let pad = width.saturating_sub(text.chars().count());
            parts.push(format!("{text}{}", " ".repeat(pad)));
        }
        parts.join(" | ").trim_end().to_string()
    };
    let mut out = String::new();
    out.push_str(&render_row(header));
    out.push('\n');
    let sep: Vec<String> = widths.iter().map(|w| "-".repeat(*w)).collect();
    out.push_str(&sep.join("-+-"));
    out.push('\n');
    let shown = data_rows.min(MAX_ROWS);
    for row in rows.iter().skip(1).take(MAX_ROWS) {
        out.push_str(&render_row(row));
        out.push('\n');
    }
    if data_rows > shown {
        out.push_str(&format!("… {} more rows not shown\n", data_rows - shown));
    }
    out.push_str(&format!(
        "({total_rows} rows total: header + {data_rows} data rows, {cols} columns)\n"
    ));
    out
}

// ------------------------------------------------------------------ inflate

/// Inflate a whole stream through any flate2 reader with a hard
/// decompressed-size cap (zip-bomb / hostile-PDF guard).
fn inflate_limited<R: std::io::Read>(
    mut reader: R,
    cap: usize,
    what: &str,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut buf = [0u8; 32 * 1024];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() + n > cap {
                    return Err(format!(
                        "{what} decompresses over the {} KB extraction cap",
                        cap / 1024
                    ));
                }
                out.extend_from_slice(&buf[..n]);
            }
            Err(e) => return Err(format!("{what}: corrupt deflate stream ({e})")),
        }
    }
    Ok(out)
}

/// zlib-wrapped inflate (PDF FlateDecode streams).
pub(crate) fn zlib_inflate(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    inflate_limited(
        flate2::read::ZlibDecoder::new(data),
        cap,
        "FlateDecode stream",
    )
}

/// raw deflate inflate (ZIP method 8).
fn raw_inflate(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    inflate_limited(
        flate2::read::DeflateDecoder::new(data),
        cap,
        "deflate entry",
    )
}

/// gzip inflate (multi-member; `.tar.gz`/`.tgz`).
pub fn gunzip(data: &[u8], cap: usize) -> Result<Vec<u8>, String> {
    inflate_limited(flate2::read::MultiGzDecoder::new(data), cap, "gzip stream")
}

/// CRC-32 (IEEE 802.3) table, computed at compile time.
const fn crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = crc_table();

/// CRC-32 of `data` (ZIP entry integrity).
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = CRC_TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

// ------------------------------------------------------------------ helpers

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

fn rfind(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}

/// Human-readable byte size for listings.
fn human_size(n: u64) -> String {
    if n < 1024 {
        format!("{n} B")
    } else if n < 1024 * 1024 {
        format!("{:.1} KB", n as f64 / 1024.0)
    } else {
        format!("{:.1} MB", n as f64 / (1024.0 * 1024.0))
    }
}

/// Shared listing rendering for archive members: count header, dirs
/// with a trailing slash, files with their size.
fn render_listing(entries: &[(String, bool, u64)]) -> String {
    if entries.is_empty() {
        return "(empty archive)\n".to_string();
    }
    let mut out = format!("({} entries)\n", entries.len());
    for (name, is_dir, size) in entries {
        if *is_dir {
            let dir = if name.ends_with('/') {
                name.clone()
            } else {
                format!("{name}/")
            };
            out.push_str(&dir);
        } else {
            out.push_str(&format!("{name} ({})\n", human_size(*size)));
        }
    }
    out
}

// ------------------------------------------------------------------ PDF

/// Per-object decompression cap (a single hostile stream must not blow
/// the budget even if many follow).
const PDF_STREAM_CAP: usize = 8 * 1024 * 1024;
/// Total decompressed-content cap per PDF.
const PDF_TOTAL_CAP: usize = 16 * 1024 * 1024;
/// Page-tree walk limits.
const PDF_TREE_DEPTH: usize = 32;
const PDF_PAGE_CAP: usize = 4096;

/// One scanned `N G obj … endobj` unit.
struct PdfObj {
    num: u32,
    /// Lossy dict/text region before the `stream` keyword (or the whole
    /// body when there is no stream).
    dict: String,
    /// Stream payload, EOL-stripped after the `stream` keyword.
    stream: Option<Vec<u8>>,
    /// Whether the dict names FlateDecode as its filter.
    flated: bool,
}

/// Take trailing `num gen` off the text before an `obj` keyword.
fn parse_obj_header(before: &[u8]) -> Option<(u32, u32)> {
    let tail_len = before.len().min(80);
    let tail = String::from_utf8_lossy(&before[before.len() - tail_len..]);
    let mut toks = tail.split_whitespace().rev();
    let gen_num = toks.next()?.parse::<u32>().ok()?;
    let num = toks.next()?.parse::<u32>().ok()?;
    Some((num, gen_num))
}

/// Split an object body into its dict text and optional stream payload.
fn split_obj(body: &[u8]) -> (String, Option<Vec<u8>>) {
    let Some(rel) = find(body, b"stream") else {
        return (String::from_utf8_lossy(body).into_owned(), None);
    };
    let dict_region = &body[..rel];
    // the `stream` keyword must be preceded by whitespace; anything
    // else means the match is inside a string literal — this scanner
    // keeps it simple and accepts the risk (a content stream would
    // have to contain the exact sequence "stream" inside a dict-less
    // object body)
    let dict = String::from_utf8_lossy(dict_region).into_owned();
    let mut data_start = rel + b"stream".len();
    for eol in [&b"\r\n"[..], &b"\n"[..], &b"\r"[..]] {
        if body[data_start..].starts_with(eol) {
            data_start += eol.len();
            break;
        }
    }
    let end_rel = find(&body[data_start..], b"endstream");
    let data = match end_rel {
        Some(e) => &body[data_start..data_start + e],
        None => &body[data_start..],
    };
    (dict, Some(data.to_vec()))
}

/// Scan every classic `N G obj … endobj` unit in the file (single-pass O(N)).
fn scan_objects(bytes: &[u8]) -> Vec<PdfObj> {
    let mut objs = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = find(&bytes[pos..], b"obj") {
        let idx = pos + rel;
        // "obj" must end an object header: preceded by "num gen" + ws
        let header_ok = idx >= 4
            && bytes[idx - 1].is_ascii_whitespace()
            && parse_obj_header(&bytes[..idx]).is_some();
        let body_start = idx + b"obj".len();
        if header_ok {
            let Some(end_rel) = find(&bytes[body_start..], b"endobj") else {
                // No remaining `endobj` anywhere in the rest of the file.
                break;
            };
            if let Some((num, _gen)) = parse_obj_header(&bytes[..idx]) {
                let (dict, stream) = split_obj(&bytes[body_start..body_start + end_rel]);
                objs.push(PdfObj {
                    num,
                    flated: dict.contains("/FlateDecode"),
                    dict,
                    stream,
                });
            }
            pos = body_start + end_rel + b"endobj".len();
            continue;
        }
        pos = body_start;
    }
    objs
}

/// Parse one decompressed `/ObjStm` payload into embedded [`PdfObj`]s.
fn parse_object_stream(data: &[u8], dict: &str, out: &mut Vec<PdfObj>) {
    let n = dict_value(dict, "N")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let first = dict_value(dict, "First")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if n == 0 || first > data.len() {
        return;
    }
    let header = String::from_utf8_lossy(&data[..first]);
    let mut toks = header.split_whitespace();
    // `/N` is attacker-controlled and unbounded: never size an allocation
    // from it. Growth follows the header tokens, which are bounded by the
    // (capped) stream itself.
    let mut entries: Vec<(u32, usize)> = Vec::new();
    for _ in 0..n {
        let Some(num) = toks.next().and_then(|s| s.parse::<u32>().ok()) else {
            break;
        };
        let Some(off) = toks.next().and_then(|s| s.parse::<usize>().ok()) else {
            break;
        };
        entries.push((num, first.saturating_add(off)));
    }
    for (i, (num, start)) in entries.iter().enumerate() {
        let end = entries
            .get(i + 1)
            .map(|(_, off)| *off)
            .unwrap_or(data.len())
            .min(data.len());
        if *start >= end || *start >= data.len() {
            continue;
        }
        let body = &data[*start..end];
        let text = String::from_utf8_lossy(body).into_owned();
        out.push(PdfObj {
            num: *num,
            dict: text,
            stream: None,
            flated: false,
        });
    }
}

/// A basic ToUnicode CMap: code bytes → Unicode text.
#[derive(Default)]
struct PdfCmap {
    map: HashMap<Vec<u8>, String>,
    max_code: usize,
}

fn parse_hex_token(tok: &str) -> Option<Vec<u8>> {
    let hex = tok.strip_prefix('<')?.strip_suffix('>')?;
    let mut digits: Vec<u8> = hex.bytes().filter(u8::is_ascii_hexdigit).collect();
    if digits.len() % 2 == 1 {
        digits.push(b'0');
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for pair in digits.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)? as u8;
        let lo = (pair[1] as char).to_digit(16)? as u8;
        out.push(hi * 16 + lo);
    }
    Some(out)
}

fn cmap_tokens(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if bytes[i] == b'%' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'<' {
            if bytes.get(i + 1) == Some(&b'<') {
                i += 2;
                continue;
            }
            let start = i + 1;
            let mut j = start;
            while j < bytes.len() && bytes[j] != b'>' {
                j += 1;
            }
            let hex: String = s[start..j.min(s.len())]
                .chars()
                .filter(|c| c.is_ascii_hexdigit())
                .collect();
            toks.push(format!("<{hex}>"));
            i = (j + 1).min(bytes.len());
            continue;
        }
        if bytes[i] == b'[' || bytes[i] == b']' {
            toks.push((bytes[i] as char).to_string());
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'<' | b'>' | b'[' | b']')
        {
            i += 1;
        }
        toks.push(s[start..i].to_string());
    }
    toks
}

fn decode_cmap_dest(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes.len() % 2 == 0 {
        let body = if bytes.starts_with(&[0xFE, 0xFF]) {
            &bytes[2..]
        } else {
            bytes
        };
        let units: Vec<u16> = body
            .chunks_exact(2)
            .map(|p| u16::from_be_bytes([p[0], p[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    decode_pdf_string(bytes)
}

fn increment_be(bytes: &[u8], delta: u32) -> Vec<u8> {
    let mut out = bytes.to_vec();
    let mut carry = delta as u64;
    for i in (0..out.len()).rev() {
        let sum = u64::from(out[i]) + (carry & 0xFF);
        out[i] = sum as u8;
        carry = (carry >> 8) + (sum >> 8);
    }
    out
}

fn code_value(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0u32, |acc, &b| {
        acc.saturating_mul(256).saturating_add(u32::from(b))
    })
}

fn parse_cmap(text: &str, cmap: &mut PdfCmap) {
    let toks = cmap_tokens(text);
    let mut i = 0usize;
    while i < toks.len() {
        match toks[i].as_str() {
            "beginbfchar" => {
                i += 1;
                while i + 1 < toks.len() && toks[i] != "endbfchar" {
                    let Some(src) = parse_hex_token(&toks[i]) else {
                        i += 1;
                        continue;
                    };
                    let Some(dst) = parse_hex_token(&toks[i + 1]) else {
                        i += 1;
                        continue;
                    };
                    cmap.max_code = cmap.max_code.max(src.len());
                    cmap.map.insert(src, decode_cmap_dest(&dst));
                    i += 2;
                }
                i += 1;
            }
            "beginbfrange" => {
                i += 1;
                while i + 2 < toks.len() && toks[i] != "endbfrange" {
                    let Some(lo) = parse_hex_token(&toks[i]) else {
                        i += 1;
                        continue;
                    };
                    let Some(hi) = parse_hex_token(&toks[i + 1]) else {
                        i += 1;
                        continue;
                    };
                    cmap.max_code = cmap.max_code.max(lo.len());
                    if toks[i + 2] == "[" {
                        let mut j = i + 3;
                        let mut code = code_value(&lo);
                        while j < toks.len() && toks[j] != "]" {
                            if let Some(dst) = parse_hex_token(&toks[j]) {
                                cmap.map.insert(
                                    increment_be(&lo, code.saturating_sub(code_value(&lo))),
                                    decode_cmap_dest(&dst),
                                );
                            }
                            code = code.saturating_add(1);
                            j += 1;
                        }
                        i = j + 1;
                    } else if let Some(dst) = parse_hex_token(&toks[i + 2]) {
                        let lo_val = code_value(&lo);
                        let hi_val = code_value(&hi).min(lo_val.saturating_add(65_535));
                        for code in lo_val..=hi_val {
                            let src = increment_be(&lo, code - lo_val);
                            let dest = increment_be(&dst, code - lo_val);
                            cmap.map.insert(src, decode_cmap_dest(&dest));
                        }
                        i += 3;
                    } else {
                        i += 1;
                    }
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
}

fn collect_tounicode(objs: &[PdfObj], by_num: &HashMap<u32, usize>) -> PdfCmap {
    let mut referenced = std::collections::HashSet::new();
    for o in objs {
        if let Some(v) = dict_value(&o.dict, "ToUnicode") {
            for r in refs_from(&v) {
                referenced.insert(r);
            }
        }
    }
    let mut cmap = PdfCmap::default();
    let cap = PDF_STREAM_CAP.min(2 * 1024 * 1024);
    for o in objs {
        if o.stream.is_none() || !referenced.contains(&o.num) {
            continue;
        }
        if let Ok(decoded) = decode_stream_bytes(o, cap) {
            let text = String::from_utf8_lossy(&decoded);
            parse_cmap(&text, &mut cmap);
        }
    }
    if cmap.map.is_empty() {
        // Fallback: CMap streams not linked through a classic font dict.
        let _ = by_num;
        for o in objs {
            if o.stream.is_none() {
                continue;
            }
            let Ok(decoded) = decode_stream_bytes(o, cap) else {
                continue;
            };
            if find(&decoded, b"beginbfchar").is_some() || find(&decoded, b"beginbfrange").is_some()
            {
                let text = String::from_utf8_lossy(&decoded);
                parse_cmap(&text, &mut cmap);
                if !cmap.map.is_empty() {
                    break;
                }
            }
        }
    }
    cmap
}

fn decode_content_bytes(bytes: &[u8], cmap: Option<&PdfCmap>) -> String {
    let Some(cmap) = cmap.filter(|c| !c.map.is_empty()) else {
        return decode_pdf_string(bytes);
    };
    let mut out = String::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut matched: Option<(usize, &str)> = None;
        for len in (1..=cmap.max_code.clamp(1, 4)).rev() {
            if i + len <= bytes.len() {
                if let Some(dst) = cmap.map.get(&bytes[i..i + len]) {
                    matched = Some((len, dst.as_str()));
                    break;
                }
            }
        }
        if let Some((len, dst)) = matched {
            out.push_str(dst);
            i += len;
        } else {
            out.push_str(&decode_pdf_string(&bytes[i..i + 1]));
            i += 1;
        }
    }
    out
}

/// The value token(s) after `/{key}` in a PDF dict (ref, array, or
/// name); adjacent-name form `/Key/Value` is handled too.
fn dict_value(dict: &str, key: &str) -> Option<String> {
    let needle = format!("/{key}");
    let mut from = 0usize;
    while let Some(rel) = dict[from..].find(&needle) {
        let after = from + rel + needle.len();
        let boundary = dict[after..].chars().next();
        let ok = matches!(
            boundary,
            None | Some(' ')
                | Some('\n')
                | Some('\r')
                | Some('\t')
                | Some('[')
                | Some('/')
                | Some('<')
                | Some('(')
        );
        if !ok {
            from = after;
            continue; // longer key sharing the prefix (e.g. /Pages vs /PageLayout)
        }
        if boundary == Some('/') {
            // adjacent-name value: /Type/Catalog
            let rest = &dict[after + 1..];
            let end = rest
                .find(|c: char| c.is_whitespace() || c == '/' || c == '>' || c == '[')
                .unwrap_or(rest.len());
            return Some(rest[..end].to_string());
        }
        let rest = dict[after..].trim_start();
        if rest.starts_with('[') {
            let end = rest.find(']')?;
            return Some(rest[..=end].to_string());
        }
        // a value is a name (`/Catalog`), a number, or an indirect ref
        // (`2 0 R` — three whitespace-separated tokens)
        let tok_end = rest
            .find(|c: char| c.is_whitespace() || c == '/' || c == '>' || c == '[')
            .unwrap_or(rest.len());
        let first = &rest[..tok_end];
        if first.parse::<u32>().is_ok() {
            let rest2 = rest[tok_end..].trim_start();
            let t2_end = rest2
                .find(|c: char| c.is_whitespace())
                .unwrap_or(rest2.len());
            let second = &rest2[..t2_end];
            if second.parse::<u32>().is_ok() {
                let rest3 = rest2[t2_end..].trim_start();
                if rest3.starts_with('R') {
                    return Some(format!("{first} {second} R"));
                }
            }
        }
        return Some(first.to_string());
    }
    None
}

/// Every `N 0 R` reference inside a dict value (`4 0 R` or
/// `[4 0 R 5 0 R]`).
fn refs_from(value: &str) -> Vec<u32> {
    let mut refs = Vec::new();
    let trimmed = value.trim_start_matches('[').trim_end_matches(']');
    let toks: Vec<&str> = trimmed.split_whitespace().collect();
    let mut i = 0usize;
    while i + 2 < toks.len() {
        if toks[i].parse::<u32>().is_ok()
            && toks[i + 1].parse::<u32>().is_ok()
            && toks[i + 2] == "R"
        {
            if let Ok(n) = toks[i].parse::<u32>() {
                refs.push(n);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    refs
}

/// Decode a PDF string: UTF-16BE hex when BOM-marked, UTF-8 when it
/// is, Latin-1 (PDFDocEncoding approximation) otherwise.
fn decode_pdf_string(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|p| u16::from_be_bytes([p[0], p[1]]))
            .collect();
        return String::from_utf16_lossy(&units);
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => bytes.iter().map(|&b| b as char).collect(),
    }
}

/// Parse a literal `(` string starting after the open paren; returns
/// the decoded bytes and the index just past the closing paren.
fn parse_literal_string(data: &[u8], start: usize) -> (Vec<u8>, usize) {
    let mut out = Vec::new();
    let mut i = start;
    let mut depth = 1usize;
    while i < data.len() {
        match data[i] {
            b'\\' => {
                i += 1;
                if i >= data.len() {
                    break;
                }
                match data[i] {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'(' => out.push(b'('),
                    b')' => out.push(b')'),
                    b'\\' => out.push(b'\\'),
                    b'\n' => {}
                    b'0'..=b'7' => {
                        // up to three octal digits
                        let mut v: u32 = 0;
                        let mut n = 0;
                        while n < 3 && i < data.len() && (b'0'..=b'7').contains(&data[i]) {
                            v = v * 8 + u32::from(data[i] - b'0');
                            i += 1;
                            n += 1;
                        }
                        i -= 1; // the loop below advances past this byte
                        out.push((v & 0xFF) as u8);
                    }
                    other => out.push(other),
                }
                i += 1;
            }
            b'(' => {
                depth += 1;
                out.push(b'(');
                i += 1;
            }
            b')' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    break;
                }
                out.push(b')');
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    (out, i)
}

/// Parse a `<…>` hex string starting after the `<`; returns the decoded
/// bytes and the index just past `>`.
fn parse_hex_string(data: &[u8], start: usize) -> (Vec<u8>, usize) {
    let mut hex: Vec<u8> = Vec::new();
    let mut i = start;
    while i < data.len() && data[i] != b'>' {
        if data[i].is_ascii_hexdigit() {
            hex.push(data[i]);
        }
        i += 1;
    }
    if hex.len() % 2 == 1 {
        hex.push(b'0'); // odd digit count: pad on the right
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for pair in hex.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (pair[1] as char).to_digit(16).unwrap_or(0) as u8;
        out.push(hi * 16 + lo);
    }
    (out, (i + 1).min(data.len()))
}

/// Token delimiters inside a content stream.
fn is_delim(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\n'
            | b'\r'
            | b'\t'
            | 0x00
            | 0x0C
            | b'('
            | b')'
            | b'<'
            | b'>'
            | b'['
            | b']'
            | b'/'
            | b'{'
            | b'}'
    )
}

/// Extract the visible text of one decoded content stream. Line breaks
/// follow the text-positioning operators (`T*`, `Td`/`TD` with a
/// non-zero y move, `ET`); `Tj`/`'`/`"`/`TJ` append their strings.
fn content_stream_text(data: &[u8], cmap: Option<&PdfCmap>) -> String {
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut pending: Vec<String> = Vec::new();
    let mut last_number = 0.0f32;
    let mut token = String::new();

    let flush_line = |lines: &mut Vec<String>, cur: &mut String| {
        lines.push(std::mem::take(cur));
    };
    let flush_token = |token: &mut String,
                       pending: &mut Vec<String>,
                       cur: &mut String,
                       lines: &mut Vec<String>,
                       last_number: &mut f32| {
        let tok = std::mem::take(token);
        if tok.is_empty() {
            return;
        }
        if let Ok(n) = tok.parse::<f32>() {
            *last_number = n;
            return;
        }
        match tok.as_str() {
            "Tj" | "TJ" => {
                for s in pending.drain(..) {
                    cur.push_str(&s);
                }
            }
            "'" | "\"" => {
                flush_line(lines, cur);
                for s in pending.drain(..) {
                    cur.push_str(&s);
                }
            }
            "T*" | "ET" => flush_line(lines, cur),
            "Td" | "TD" => {
                if *last_number != 0.0 {
                    flush_line(lines, cur);
                }
            }
            "BT" => pending.clear(),
            _ => {}
        }
    };

    let mut i = 0usize;
    while i < data.len() {
        let b = data[i];
        match b {
            b'(' => {
                let (bytes, next) = parse_literal_string(data, i + 1);
                pending.push(decode_content_bytes(&bytes, cmap));
                i = next;
            }
            b'<' if data.get(i + 1) == Some(&b'<') => {
                // dict in a content stream (BDC properties): skip it
                let end = find(&data[i..], b">>")
                    .map(|r| i + r + 2)
                    .unwrap_or(data.len());
                i = end;
            }
            b'<' => {
                let (bytes, next) = parse_hex_string(data, i + 1);
                pending.push(decode_content_bytes(&bytes, cmap));
                i = next;
            }
            b'[' => {
                // TJ array: its strings join the pending set (kerning
                // numbers just update the number tracker)
                i += 1;
                while i < data.len() && data[i] != b']' {
                    match data[i] {
                        b'(' => {
                            let (bytes, next) = parse_literal_string(data, i + 1);
                            pending.push(decode_content_bytes(&bytes, cmap));
                            i = next;
                        }
                        b'<' => {
                            let (bytes, next) = parse_hex_string(data, i + 1);
                            pending.push(decode_content_bytes(&bytes, cmap));
                            i = next;
                        }
                        _ => {
                            if data[i].is_ascii_whitespace() {
                                flush_token(
                                    &mut token,
                                    &mut pending,
                                    &mut cur,
                                    &mut lines,
                                    &mut last_number,
                                );
                            } else if !is_delim(data[i]) {
                                token.push(data[i] as char);
                            }
                            i += 1;
                        }
                    }
                }
                i += 1;
            }
            _ if b.is_ascii_whitespace() => {
                flush_token(
                    &mut token,
                    &mut pending,
                    &mut cur,
                    &mut lines,
                    &mut last_number,
                );
                i += 1;
            }
            _ if is_delim(b) => {
                flush_token(
                    &mut token,
                    &mut pending,
                    &mut cur,
                    &mut lines,
                    &mut last_number,
                );
                i += 1;
            }
            _ => {
                token.push(b as char);
                i += 1;
            }
        }
    }
    flush_token(
        &mut token,
        &mut pending,
        &mut cur,
        &mut lines,
        &mut last_number,
    );
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
        .into_iter()
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Sentinel for "the PDF decompresses over the extraction cap": callers
/// must surface it, never treat it as a broken stream.
const PDF_OVER_CAP: &str = "the PDF decompresses over the extraction cap";

/// Decode one content stream (inflating it when the object says
/// FlateDecode) bounded by `budget`, returning the raw decoded bytes.
fn decode_stream_bytes(obj: &PdfObj, budget: usize) -> Result<Vec<u8>, String> {
    let Some(data) = &obj.stream else {
        return Ok(Vec::new());
    };
    let cap = PDF_STREAM_CAP.min(budget);
    if obj.flated {
        zlib_inflate(data, cap)
    } else {
        if data.len() > cap {
            return Err(PDF_OVER_CAP.to_string());
        }
        Ok(data.clone())
    }
}

/// Text of every page, resolved through the page tree when possible
/// (catalog → /Pages → /Kids recursion), else every text-like stream
/// in object order. Pages join with form feeds (PDF's own page
/// separator).
pub fn pdf_text(bytes: &[u8]) -> Result<String, String> {
    if !bytes.starts_with(b"%PDF-") {
        return Err("not a PDF (missing %PDF- header)".to_string());
    }
    if is_encrypted(bytes) {
        return Err("the PDF is encrypted — ka reads only unencrypted PDFs".to_string());
    }
    let mut objs = scan_objects(bytes);
    let mut embedded = Vec::new();
    for o in &objs {
        if o.dict.contains("/ObjStm") {
            if let Ok(decoded) = decode_stream_bytes(o, PDF_STREAM_CAP) {
                parse_object_stream(&decoded, &o.dict, &mut embedded);
            }
        }
    }
    objs.extend(embedded);
    if objs
        .iter()
        .any(|o| o.dict.contains("/Standard") && o.dict.contains("/Filter"))
    {
        return Err("the PDF is encrypted — ka reads only unencrypted PDFs".to_string());
    }
    let mut by_num: HashMap<u32, usize> = HashMap::with_capacity(objs.len());
    for (i, o) in objs.iter().enumerate() {
        by_num.entry(o.num).or_insert(i);
    }
    let cmap = collect_tounicode(&objs, &by_num);
    let mut budget = PDF_TOTAL_CAP;

    let page_objs = page_order(&objs, &by_num);
    let mut pages: Vec<String> = Vec::new();
    match page_objs {
        Some(nums) => {
            for num in nums {
                let Some(&idx) = by_num.get(&num) else {
                    continue;
                };
                let page = &objs[idx];
                // a page's text lives in its /Contents stream(s)
                let refs = dict_value(&page.dict, "Contents")
                    .as_deref()
                    .map(refs_from)
                    .unwrap_or_default();
                for r in refs {
                    let Some(&cidx) = by_num.get(&r) else {
                        continue;
                    };
                    let decoded = decode_stream_bytes(&objs[cidx], budget)?;
                    if decoded.len() > budget {
                        return Err(PDF_OVER_CAP.to_string());
                    }
                    budget -= decoded.len();
                    let text = content_stream_text(&decoded, Some(&cmap));
                    if !text.is_empty() {
                        pages.push(text);
                    }
                }
            }
        }
        None => {
            // page tree unresolvable (xref-stream-only writers, hybrid
            // files): pull every text-like stream in object order
            for o in &objs {
                if o.stream.is_none() || o.dict.contains("/Image") || o.dict.contains("/FontFile") {
                    continue;
                }
                let decoded = match decode_stream_bytes(o, budget) {
                    Ok(d) => d,
                    // an exhausted extraction budget is NOT a broken stream:
                    // surface it instead of silently truncating the text
                    Err(e) if e == PDF_OVER_CAP => return Err(e),
                    Err(_) => continue, // a broken non-text stream must not sink the read
                };
                if decoded.len() > budget {
                    return Err(PDF_OVER_CAP.to_string());
                }
                budget -= decoded.len();
                if find(&decoded, b"Tj").is_some() || find(&decoded, b"TJ").is_some() {
                    let text = content_stream_text(&decoded, Some(&cmap));
                    if !text.is_empty() {
                        pages.push(text);
                    }
                }
            }
            if !pages.is_empty() {
                pages.insert(
                    0,
                    "[ka: page tree not found in this PDF — streams follow in object order]"
                        .to_string(),
                );
            }
        }
    }
    if pages.is_empty() {
        return Err(
            "no extractable text found — the PDF may be scanned images or use an \
             unsupported encoder"
                .to_string(),
        );
    }
    Ok(pages.join("\n\u{c}\n"))
}

/// Whether the file declares encryption: the trailer dict carries
/// `/Encrypt`, or an object defines the standard security handler.
fn is_encrypted(bytes: &[u8]) -> bool {
    if let Some(rel) = rfind(bytes, b"trailer") {
        let window = &bytes[rel..(rel + 1024).min(bytes.len())];
        if find(window, b"/Encrypt").is_some() {
            return true;
        }
    }
    // encryption dictionary object (only meaningful with /Filter
    // /Standard, so the two keys together are the signal)
    let mut pos = 0usize;
    while let Some(rel) = find(&bytes[pos..], b"/Encrypt") {
        let at = pos + rel;
        let after = &bytes[at..(at + 200).min(bytes.len())];
        if find(after, b"/Standard").is_some() {
            return true;
        }
        pos = at + b"/Encrypt".len();
    }
    false
}

/// Object numbers of the pages in document order, walking the
/// catalog's page tree. `None` when no catalog/page tree exists.
fn page_order(objs: &[PdfObj], by_num: &HashMap<u32, usize>) -> Option<Vec<u32>> {
    let catalog = objs.iter().find(|o| o.dict.contains("/Catalog"))?;
    let pages_val = dict_value(&catalog.dict, "Pages")?;
    let root = refs_from(&pages_val).first().copied()?;
    let mut out = Vec::new();
    let mut visited = std::collections::HashSet::new();
    walk_page_node(objs, by_num, root, 0, &mut out, &mut visited);
    if out.is_empty() { None } else { Some(out) }
}

/// Recursive `/Kids` walk: branch nodes recurse, leaf nodes (objects
/// with `/Type /Page` or `/Contents`) are page entries.
fn walk_page_node(
    objs: &[PdfObj],
    by_num: &HashMap<u32, usize>,
    num: u32,
    depth: usize,
    out: &mut Vec<u32>,
    visited: &mut std::collections::HashSet<u32>,
) {
    if depth > PDF_TREE_DEPTH || out.len() >= PDF_PAGE_CAP || !visited.insert(num) {
        return;
    }
    let Some(&idx) = by_num.get(&num) else {
        return;
    };
    let obj = &objs[idx];
    if let Some(kids_val) = dict_value(&obj.dict, "Kids") {
        for kid in refs_from(&kids_val) {
            walk_page_node(objs, by_num, kid, depth + 1, out, visited);
            if out.len() >= PDF_PAGE_CAP {
                return;
            }
        }
        return;
    }
    if obj.dict.contains("/Type/Page")
        || obj.dict.contains("/Type /Page")
        || dict_value(&obj.dict, "Contents").is_some()
    {
        out.push(num);
    }
}

// ------------------------------------------------------------------ ZIP

/// A ZIP (or jar/apk/whl/…) container, parsed from its central
/// directory. Open with a seekable file — multi-GB archives never get
/// materialized for a listing; member reads pull only their own bytes.
pub struct ZipDir {
    entries: Vec<ZipEntry>,
}

/// One central-directory record.
#[derive(Debug, Clone)]
pub struct ZipEntry {
    pub name: String,
    pub is_dir: bool,
    /// 0 = stored, 8 = deflate.
    pub method: u16,
    pub crc: u32,
    pub compressed: u64,
    pub size: u64,
    /// Offset of the entry's local header.
    pub header_offset: u64,
    /// General-purpose bit 0: the entry is password-encrypted.
    pub encrypted: bool,
}

const ZIP_ENTRY_CAP: usize = 8192;
const MAX_ZIP_CD_BYTES: u64 = 16 * 1024 * 1024;

impl ZipDir {
    /// Parse the end-of-central-directory record and central directory.
    pub fn open(file: &mut std::fs::File) -> Result<ZipDir, String> {
        let len = file.metadata().map_err(|e| format!("zip: {e}"))?.len();
        if len < 22 {
            return Err("not a zip container (no end-of-central-directory)".to_string());
        }
        // EOCD lives in the last 22 + comment (≤ 64 KB) bytes
        let tail_len = len.min(22 + 65_535);
        file.seek(std::io::SeekFrom::Start(len - tail_len))
            .map_err(|e| format!("zip: {e}"))?;
        let mut tail = vec![0u8; tail_len as usize];
        file.read_exact(&mut tail)
            .map_err(|e| format!("zip: {e}"))?;
        let eocd = rfind(&tail, &[0x50, 0x4B, 0x05, 0x06])
            .ok_or_else(|| "not a zip container (no end-of-central-directory)".to_string())?;
        if eocd + 22 > tail.len() {
            return Err("zip is corrupt (truncated end-of-central-directory)".to_string());
        }
        let rd16 = |at: usize| u16::from_le_bytes([tail[at], tail[at + 1]]);
        let rd32 =
            |at: usize| u32::from_le_bytes([tail[at], tail[at + 1], tail[at + 2], tail[at + 3]]);
        if rd16(eocd + 10) == 0xFFFF || rd32(eocd + 16) == 0xFFFF_FFFF {
            return Err("zip64 archives are not supported".to_string());
        }
        let cd_size = u64::from(rd32(eocd + 12));
        let cd_offset = u64::from(rd32(eocd + 16));
        if cd_size > MAX_ZIP_CD_BYTES {
            return Err(format!(
                "zip central directory is over the {} MB cap",
                MAX_ZIP_CD_BYTES / (1024 * 1024)
            ));
        }
        if cd_offset.checked_add(cd_size).is_none_or(|end| end > len) {
            return Err("zip is corrupt (central directory out of bounds)".to_string());
        }
        file.seek(std::io::SeekFrom::Start(cd_offset))
            .map_err(|e| format!("zip: {e}"))?;
        let mut cd = vec![0u8; cd_size as usize];
        file.read_exact(&mut cd).map_err(|e| format!("zip: {e}"))?;

        let mut entries = Vec::new();
        let mut pos = 0usize;
        while pos + 46 <= cd.len()
            && cd[pos..pos + 4] == [0x50, 0x4B, 0x01, 0x02]
            && entries.len() < ZIP_ENTRY_CAP
        {
            let rd16c = |at: usize| u16::from_le_bytes([cd[at], cd[at + 1]]);
            let rd32c =
                |at: usize| u32::from_le_bytes([cd[at], cd[at + 1], cd[at + 2], cd[at + 3]]);
            let flags = rd16c(pos + 8);
            let method = rd16c(pos + 10);
            let crc = rd32c(pos + 16);
            let compressed = u64::from(rd32c(pos + 20));
            let size = u64::from(rd32c(pos + 24));
            let name_len = rd16c(pos + 28) as usize;
            let extra_len = rd16c(pos + 30) as usize;
            let comment_len = rd16c(pos + 32) as usize;
            let header_offset = u64::from(rd32c(pos + 42));
            let name_end = (pos + 46 + name_len).min(cd.len());
            let name = String::from_utf8_lossy(&cd[pos + 46..name_end]).into_owned();
            entries.push(ZipEntry {
                is_dir: name.ends_with('/'),
                encrypted: flags & 1 != 0,
                name,
                method,
                crc,
                compressed,
                size,
                header_offset,
            });
            pos += 46 + name_len + extra_len + comment_len;
        }
        Ok(ZipDir { entries })
    }

    pub fn entries(&self) -> &[ZipEntry] {
        &self.entries
    }

    /// `(N entries)` listing in central-directory order.
    pub fn listing(&self) -> String {
        let rows: Vec<(String, bool, u64)> = self
            .entries
            .iter()
            .map(|e| (e.name.clone(), e.is_dir, e.size))
            .collect();
        render_listing(&rows)
    }

    /// Look up an entry by exact name.
    pub fn find(&self, name: &str) -> Option<&ZipEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Read and decode one member: method check (store/deflate only),
    /// local-header offset resolution (local name/extra lengths may
    /// differ from the central record), inflate, size + CRC verify.
    pub fn read(
        &self,
        file: &mut std::fs::File,
        name: &str,
        cap: usize,
    ) -> Result<Vec<u8>, String> {
        let entry = self.find(name).ok_or_else(|| {
            format!(
                "entry '{name}' not found in the archive — read it without \
                 archive_entry for the member listing"
            )
        })?;
        if entry.is_dir {
            return Err(format!("archive entry '{name}' is a directory"));
        }
        if entry.encrypted {
            return Err(format!(
                "archive entry '{name}' is password-encrypted — ka reads only \
                 unencrypted archives"
            ));
        }
        if entry.method != 0 && entry.method != 8 {
            return Err(format!(
                "archive entry '{name}': compression method {} not supported \
                 (store/deflate only)",
                entry.method
            ));
        }
        // local header: signature + fixed fields; the local name and
        // extra lengths are authoritative for the data offset
        file.seek(std::io::SeekFrom::Start(entry.header_offset))
            .map_err(|e| format!("zip: {e}"))?;
        let mut local = [0u8; 30];
        file.read_exact(&mut local)
            .map_err(|e| format!("zip: {e}"))?;
        if local[0..4] != [0x50, 0x4B, 0x03, 0x04] {
            return Err(format!(
                "zip is corrupt (bad local header for entry '{name}')"
            ));
        }
        let local_name_len = u16::from_le_bytes([local[26], local[27]]) as u64;
        let local_extra_len = u16::from_le_bytes([local[28], local[29]]) as u64;
        let data_offset = entry.header_offset + 30 + local_name_len + local_extra_len;
        if entry.compressed > cap as u64 {
            return Err(format!(
                "archive entry '{name}' is over the {} KB extraction cap",
                cap / 1024
            ));
        }
        file.seek(std::io::SeekFrom::Start(data_offset))
            .map_err(|e| format!("zip: {e}"))?;
        let mut packed = vec![0u8; entry.compressed as usize];
        file.read_exact(&mut packed)
            .map_err(|e| format!("zip entry '{name}': {e}"))?;
        let data = match entry.method {
            8 => raw_inflate(&packed, cap).map_err(|e| format!("entry '{name}': {e}"))?,
            _ => packed,
        };
        if data.len() as u64 != entry.size {
            return Err(format!(
                "zip entry '{name}' is corrupt (size mismatch: got {}, header says {})",
                data.len(),
                entry.size
            ));
        }
        if crc32(&data) != entry.crc {
            return Err(format!("zip entry '{name}' is corrupt (crc mismatch)"));
        }
        Ok(data)
    }
}

// ------------------------------------------------------------------ tar

/// One tar member: its name plus where its data sits in the (already
/// in-memory) archive bytes.
#[derive(Debug, Clone)]
pub struct TarEntry {
    pub name: String,
    pub offset: u64,
    pub size: u64,
    pub is_dir: bool,
}

const TAR_ENTRY_CAP: usize = 16_384;

/// Parse USTAR/GNU tar blocks with checksum validation. Data must be
/// the full (already gunzipped, when needed) archive.
pub fn tar_entries(data: &[u8]) -> Result<Vec<TarEntry>, String> {
    let mut out = Vec::new();
    let mut long_name: Option<String> = None;
    let mut pos = 0usize;
    while pos + 512 <= data.len() && out.len() < TAR_ENTRY_CAP {
        let hdr = &data[pos..pos + 512];
        if hdr.iter().all(|&b| b == 0) {
            break; // end-of-archive block(s)
        }
        let stored_sum = tar_octal(hdr, 148, 8)
            .map_err(|_| format!("tar is corrupt (bad checksum field at offset {pos})"))?;
        let computed: u32 = hdr
            .iter()
            .enumerate()
            .map(|(i, &b)| u32::from(if (148..156).contains(&i) { b' ' } else { b }))
            .sum();
        if stored_sum != computed {
            return Err(format!(
                "tar is corrupt (checksum mismatch at offset {pos})"
            ));
        }
        let size = tar_size(hdr, 124, 12)
            .map_err(|_| format!("tar is corrupt (bad size field at offset {pos})"))?;
        let typeflag = hdr[156];
        let data_at = pos + 512;
        let round = size
            .div_ceil(512)
            .checked_mul(512)
            .ok_or_else(|| format!("tar is corrupt (size overflow at offset {pos})"))?;
        let round_usize = usize::try_from(round)
            .map_err(|_| format!("tar is corrupt (size overflow at offset {pos})"))?;
        let next = data_at
            .checked_add(round_usize)
            .ok_or_else(|| format!("tar is corrupt (offset overflow at offset {pos})"))?;

        let header_name = tar_cstr(hdr, 0, 100);
        match typeflag {
            b'0' | 0 => {
                let name = long_name.take().unwrap_or_else(|| {
                    let mut n = header_name;
                    let prefix = tar_cstr(hdr, 345, 155);
                    if !prefix.is_empty() {
                        n = format!("{prefix}/{n}");
                    }
                    n
                });
                out.push(TarEntry {
                    name,
                    offset: data_at as u64,
                    size,
                    is_dir: false,
                });
            }
            b'5' => {
                long_name = None;
                out.push(TarEntry {
                    name: header_name,
                    offset: data_at as u64,
                    size: 0,
                    is_dir: true,
                });
            }
            b'L' => {
                // GNU long name: the payload IS the next entry's name
                let size_usize = usize::try_from(size)
                    .map_err(|_| format!("tar is corrupt (long-name overflow at offset {pos})"))?;
                let end = data_at
                    .checked_add(size_usize)
                    .map(|e| e.min(data.len()))
                    .unwrap_or(data.len());
                if data_at <= end {
                    long_name = Some(
                        tar_cstr(&data[data_at..end], 0, end - data_at)
                            .trim()
                            .to_string(),
                    );
                }
            }
            // dirs-of-other-kinds (symlinks, pax headers, devices…) are
            // skipped, not listed
            _ => {
                long_name = None;
            }
        }
        if next <= pos {
            break; // defensive: a zero/huge size must not loop forever
        }
        pos = next;
    }
    Ok(out)
}

/// NUL-terminated string field.
fn tar_cstr(hdr: &[u8], at: usize, len: usize) -> String {
    let field = &hdr[at..(at + len).min(hdr.len())];
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).into_owned()
}

/// Octal field (spaces/NUL padded). GNU base-256 (high bit of first
/// byte) is decoded as a big-endian binary number when present.
fn tar_size(hdr: &[u8], at: usize, len: usize) -> Result<u64, String> {
    if len == 0 {
        return Ok(0);
    }
    let first = hdr[at];
    if first & 0x80 != 0 {
        // base-256: (first & 0x7f) then plain big-endian bytes
        let mut v = u64::from(first & 0x7F);
        for &b in &hdr[at + 1..at + len] {
            let shifted = v
                .checked_mul(256)
                .ok_or_else(|| "tar size field overflows".to_string())?;
            v = shifted
                .checked_add(u64::from(b))
                .ok_or_else(|| "tar size field overflows".to_string())?;
        }
        return Ok(v);
    }
    tar_octal(hdr, at, len).map(u64::from)
}

fn tar_octal(hdr: &[u8], at: usize, len: usize) -> Result<u32, String> {
    let field = &hdr[at..(at + len).min(hdr.len())];
    let s = String::from_utf8_lossy(field);
    let digits = s.trim().trim_end_matches('\0');
    if digits.is_empty() {
        return Ok(0);
    }
    u32::from_str_radix(digits, 8).map_err(|_| "not an octal field".to_string())
}

/// Member listing for an in-memory archive.
pub fn tar_listing(entries: &[TarEntry]) -> String {
    let rows: Vec<(String, bool, u64)> = entries
        .iter()
        .map(|e| (e.name.clone(), e.is_dir, e.size))
        .collect();
    render_listing(&rows)
}

/// A member's bytes out of in-memory tar data (bounds-checked).
pub fn tar_entry_data<'a>(
    data: &'a [u8],
    entry: &TarEntry,
    cap: usize,
) -> Result<&'a [u8], String> {
    if entry.size as usize > cap {
        return Err(format!(
            "archive entry '{}' is over the {} KB extraction cap",
            entry.name,
            cap / 1024
        ));
    }
    let start = entry.offset as usize;
    let end = start
        .checked_add(entry.size as usize)
        .ok_or_else(|| format!("archive entry '{}' has a corrupt size", entry.name))?;
    data.get(start..end)
        .ok_or_else(|| format!("archive entry '{}' is corrupt (out of bounds)", entry.name))
}

// ------------------------------------------------------------------- XML

/// One element of an OOXML part: a borrowed view, never a tree. Names
/// keep their prefix as written (`w:p`, `x:c`); matching is by local
/// name, since every producer may pick its own prefix.
#[derive(Debug, Clone, Copy)]
struct XmlElem<'a> {
    name: &'a str,
    /// Raw text between the name and the closing `>` of the start tag.
    attrs: &'a [u8],
    /// Content between the start tag and its matching end tag (empty
    /// for a self-closing tag).
    inner: &'a [u8],
}

impl<'a> XmlElem<'a> {
    /// Local name: the part after the namespace prefix (`w:p` → `p`).
    fn local(&self) -> &'a str {
        self.name
            .rsplit_once(':')
            .map_or(self.name, |(_, local)| local)
    }

    /// Value of the attribute whose local name is `name` (`val` also
    /// matches `w:val`), raw — entity references are not decoded.
    fn attr(&self, name: &str) -> Option<&'a str> {
        xml_attr(self.attrs, name)
    }

    /// [`Self::attr`] with entity references decoded.
    fn attr_text(&self, name: &str) -> Option<String> {
        let mut out = String::new();
        push_unescaped(&mut out, self.attr(name)?);
        Some(out)
    }
}

/// Whether the markup at `pos` is a comment, CDATA section, processing
/// instruction or declaration — anything but an element tag.
fn is_non_element(data: &[u8], pos: usize) -> bool {
    data[pos..].starts_with(b"<!--")
        || data[pos..].starts_with(b"<![CDATA[")
        || data[pos..].starts_with(b"<?")
        || data[pos..].starts_with(b"<!")
}

/// Skip the non-element markup at `pos`; the end of `data` when it is
/// unterminated.
fn skip_non_element(data: &[u8], pos: usize) -> usize {
    let (marker, close) = if data[pos..].starts_with(b"<!--") {
        (4, &b"-->"[..])
    } else if data[pos..].starts_with(b"<![CDATA[") {
        (9, &b"]]>"[..])
    } else {
        (0, &b">"[..])
    };
    find(&data[pos + marker..], close).map_or(data.len(), |r| pos + marker + r + close.len())
}

/// Parse the start tag at `pos`: `(name, attribute text, self-closing,
/// position just past the tag)`; `None` when the tag is unterminated.
fn parse_start_tag(data: &[u8], pos: usize) -> Option<(&str, &[u8], bool, usize)> {
    let mut i = pos + 1;
    while i < data.len() && !matches!(data[i], b' ' | b'\t' | b'\n' | b'\r' | b'/' | b'>') {
        i += 1;
    }
    let name = std::str::from_utf8(&data[pos + 1..i]).ok()?;
    let attrs_start = i;
    let mut quote = 0u8;
    while i < data.len() {
        let b = data[i];
        if quote != 0 {
            if b == quote {
                quote = 0;
            }
        } else if b == b'"' || b == b'\'' {
            quote = b;
        } else if b == b'>' {
            break;
        }
        i += 1;
    }
    if data.get(i) != Some(&b'>') {
        return None;
    }
    let self_closing = i > attrs_start && data[i - 1] == b'/';
    let attrs_end = if self_closing { i - 1 } else { i };
    Some((name, &data[attrs_start..attrs_end], self_closing, i + 1))
}

/// Index of the `<` of the end tag closing the element whose content
/// starts at `from` (nested same-name elements are counted).
fn matching_end(data: &[u8], from: usize, name: &str) -> Result<usize, String> {
    let mut depth = 1usize;
    let mut i = from;
    while i < data.len() {
        if data[i] != b'<' {
            i += 1;
            continue;
        }
        if is_non_element(data, i) {
            i = skip_non_element(data, i);
            continue;
        }
        if data[i..].starts_with(b"</") {
            let after = &data[i + 2..];
            if after.starts_with(name.as_bytes())
                && matches!(after.get(name.len()), Some(b'>') | Some(b' ') | Some(b'/'))
            {
                depth -= 1;
                if depth == 0 {
                    return Ok(i);
                }
            }
            i = find(&data[i..], b">").map_or(data.len(), |r| i + r + 1);
            continue;
        }
        let Some((child, _, self_closing, next)) = parse_start_tag(data, i) else {
            return Err("malformed XML (unterminated tag)".to_string());
        };
        if child == name && !self_closing {
            depth += 1;
        }
        i = next;
    }
    Err(format!("malformed XML (unclosed <{name}>)"))
}

/// The next direct child element at or after `pos` inside `data`; text,
/// comments, CDATA and declarations in between are skipped.
fn next_child(data: &[u8], pos: usize) -> Result<Option<(XmlElem<'_>, usize)>, String> {
    let mut i = pos;
    while i < data.len() {
        if data[i] != b'<' {
            i += 1;
            continue;
        }
        if is_non_element(data, i) {
            i = skip_non_element(data, i);
            continue;
        }
        if data[i..].starts_with(b"</") {
            // a stray end tag at this level (malformed): step over it
            i = find(&data[i..], b">").map_or(data.len(), |r| i + r + 1);
            continue;
        }
        let Some((name, attrs, self_closing, after)) = parse_start_tag(data, i) else {
            return Err("malformed XML (unterminated tag)".to_string());
        };
        if self_closing {
            return Ok(Some((
                XmlElem {
                    name,
                    attrs,
                    inner: &data[after..after],
                },
                after,
            )));
        }
        let close = matching_end(data, after, name)?;
        let end = close + name.len() + 3; // "</" + name + ">"
        return Ok(Some((
            XmlElem {
                name,
                attrs,
                inner: &data[after..close],
            },
            end,
        )));
    }
    Ok(None)
}

/// Visit every direct child element of `inner` in document order; `f`
/// returns `false` to stop early.
fn for_each_child<'a>(
    inner: &'a [u8],
    mut f: impl FnMut(XmlElem<'a>) -> Result<bool, String>,
) -> Result<(), String> {
    let mut pos = 0;
    while let Some((elem, next)) = next_child(inner, pos)? {
        pos = next;
        if !f(elem)? {
            break;
        }
    }
    Ok(())
}

/// The first direct child with the local name `local`.
fn direct_child<'a>(inner: &'a [u8], local: &str) -> Result<Option<XmlElem<'a>>, String> {
    let mut found: Option<XmlElem<'a>> = None;
    for_each_child(inner, |e| {
        if e.local() == local {
            found = Some(e);
            return Ok(false);
        }
        Ok(true)
    })?;
    Ok(found)
}

/// Deepest element nesting [`first_child`] descends through.
const XML_MAX_DEPTH: usize = 256;

/// The first element with the local name `local` in document order:
/// the direct child itself or a descendant of an earlier child. The
/// walk is iterative and depth-bounded, so malformed deep nesting is an
/// error instead of a stack overflow.
fn first_child<'a>(inner: &'a [u8], local: &str) -> Result<Option<XmlElem<'a>>, String> {
    let mut stack: Vec<(&'a [u8], usize)> = vec![(inner, 0)];
    while let Some(frame) = stack.last_mut() {
        let data: &'a [u8] = frame.0;
        let Some((elem, next)) = next_child(data, frame.1)? else {
            stack.pop();
            continue;
        };
        frame.1 = next;
        if elem.local() == local {
            return Ok(Some(elem));
        }
        if !elem.inner.is_empty() {
            if stack.len() >= XML_MAX_DEPTH {
                return Err(format!(
                    "malformed XML (elements nested deeper than {XML_MAX_DEPTH})"
                ));
            }
            stack.push((elem.inner, 0));
        }
    }
    Ok(None)
}

/// Value of the attribute with local name `name` in a start tag's
/// attribute text (`r:id` → `id`), single- or double-quoted, raw.
fn xml_attr<'a>(attrs: &'a [u8], name: &str) -> Option<&'a str> {
    let mut i = 0;
    while i < attrs.len() {
        if matches!(attrs.get(i), Some(b'/') | Some(b'>')) {
            i += 1;
            continue;
        }
        let start = i;
        while i < attrs.len()
            && !matches!(attrs[i], b'=' | b'/' | b'>' | b' ' | b'\t' | b'\n' | b'\r')
        {
            i += 1;
        }
        let attr_name = std::str::from_utf8(&attrs[start..i]).unwrap_or("");
        while i < attrs.len() && attrs[i].is_ascii_whitespace() {
            i += 1;
        }
        if attrs.get(i) != Some(&b'=') {
            continue; // no value: the next token starts here
        }
        i += 1;
        while i < attrs.len() && attrs[i].is_ascii_whitespace() {
            i += 1;
        }
        let Some(&quote) = attrs.get(i) else {
            break;
        };
        if quote != b'"' && quote != b'\'' {
            continue; // unquoted value: read as the next token
        }
        i += 1;
        let value_start = i;
        while i < attrs.len() && attrs[i] != quote {
            i += 1;
        }
        let value = std::str::from_utf8(&attrs[value_start..i]).unwrap_or("");
        i += 1;
        let local = attr_name.rsplit_once(':').map_or(attr_name, |(_, l)| l);
        if local == name {
            return Some(value);
        }
    }
    None
}

/// The character a numeric XML reference denotes: surrogates and the
/// control characters XML forbids are not characters.
fn xml_char(code: u32) -> Option<char> {
    char::from_u32(code).filter(|c| matches!(c, '\t' | '\n' | '\r') || !c.is_control())
}

/// Append `bytes` as decoded text: invalid UTF-8 decodes lossily.
fn push_xml_text(out: &mut String, bytes: &[u8]) {
    match std::str::from_utf8(bytes) {
        Ok(s) => push_unescaped(out, s),
        Err(_) => push_unescaped(out, &String::from_utf8_lossy(bytes)),
    }
}

/// Append `s` with entity references decoded (`&amp;` `&lt;` `&gt;`
/// `&quot;` `&apos;` `&#N;` `&#xH;`); an unknown or unterminated name
/// stays literal, a numeric reference to no valid character becomes
/// U+FFFD.
fn push_unescaped(out: &mut String, s: &str) {
    let Some(first) = s.find('&') else {
        out.push_str(s);
        return;
    };
    out.push_str(&s[..first]);
    let bytes = s.as_bytes();
    let mut start = first;
    let mut i = first;
    while i < bytes.len() {
        if bytes[i] != b'&' {
            i += 1;
            continue;
        }
        out.push_str(&s[start..i]);
        let window = &bytes[i + 1..(i + 11).min(bytes.len())];
        let Some(semi) = window.iter().position(|&b| b == b';') else {
            start = i; // no terminator in reach: literal from here on
            break;
        };
        let entity = std::str::from_utf8(&window[..semi]).ok().unwrap_or("");
        // a numeric reference to no valid character is a replacement
        // character; an unknown name stays literal
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => Some(
                u32::from_str_radix(&entity[2..], 16)
                    .ok()
                    .and_then(xml_char)
                    .unwrap_or('\u{FFFD}'),
            ),
            _ if entity.starts_with('#') => Some(
                entity[1..]
                    .parse::<u32>()
                    .ok()
                    .and_then(xml_char)
                    .unwrap_or('\u{FFFD}'),
            ),
            _ => None,
        };
        match decoded {
            Some(c) => {
                out.push(c);
                i += semi + 2;
            }
            None => {
                out.push('&');
                i += 1;
            }
        }
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Character content of a leaf element (`<t>`): text runs decoded,
/// CDATA verbatim, nested markup skipped.
fn leaf_text(inner: &[u8], out: &mut String) {
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == b'<' {
            if inner[i..].starts_with(b"<![CDATA[") {
                let start = i + 9;
                let end = find(&inner[start..], b"]]>").map_or(inner.len(), |r| start + r);
                push_xml_text(out, &inner[start..end]);
                i = (end + 3).min(inner.len());
            } else {
                i = skip_non_element(inner, i);
            }
            continue;
        }
        let start = i;
        while i < inner.len() && inner[i] != b'<' {
            i += 1;
        }
        push_xml_text(out, &inner[start..i]);
    }
}

/// Table-cell text for the markdown previews: line breaks and tabs
/// become spaces, pipes are escaped, control characters drop, long
/// text is clipped with an ellipsis.
fn md_cell(text: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_chars * 4));
    for (shown, c) in text.chars().enumerate() {
        if shown == max_chars {
            out.push('…');
            break;
        }
        match c {
            '|' => out.push_str("\\|"),
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// `u32` parse that tolerates surrounding whitespace.
fn parse_u32(s: &str) -> Option<u32> {
    s.trim().parse().ok()
}

/// Order with embedded digit runs compared as numbers, so `sheet2.xml`
/// sorts before `sheet10.xml`.
fn digit_aware_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let (mut a, mut b) = (a.as_bytes(), b.as_bytes());
    loop {
        match (a.first(), b.first()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => {
                let (na, ra) = leading_digits(a);
                let (nb, rb) = leading_digits(b);
                match na.cmp(&nb) {
                    Ordering::Equal => {
                        a = ra;
                        b = rb;
                    }
                    other => return other,
                }
            }
            (Some(x), Some(y)) => match x.cmp(y) {
                Ordering::Equal => {
                    a = &a[1..];
                    b = &b[1..];
                }
                other => return other,
            },
        }
    }
}

fn leading_digits(bytes: &[u8]) -> (u64, &[u8]) {
    let n = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    let value = bytes[..n].iter().fold(0u64, |acc, b| {
        acc.saturating_mul(10).saturating_add(u64::from(b - b'0'))
    });
    (value, &bytes[n..])
}

// ------------------------------------------------------------------ XLSX

/// Decompressed bytes of all OOXML parts of one document, in total.
const MAX_OOXML_TOTAL_BYTES: usize = 16 * 1024 * 1024;
/// Decompressed bytes of any single OOXML part.
const OOXML_PART_CAP: usize = 8 * 1024 * 1024;
/// Per-sheet preview bounds.
const XLSX_MAX_ROWS: usize = 500;
const XLSX_MAX_COLS: usize = 50;
const XLSX_CELL_CHARS: usize = 500;

/// Read and decode one OOXML part under the document-wide
/// decompression budget; `Ok(None)` when the part is absent.
fn ooxml_part(
    dir: &ZipDir,
    file: &mut std::fs::File,
    name: &str,
    budget: &mut usize,
) -> Result<Option<Vec<u8>>, String> {
    if dir.find(name).is_none() {
        return Ok(None);
    }
    let total_mb = MAX_OOXML_TOTAL_BYTES / (1024 * 1024);
    let shared = || {
        format!(
            "OOXML part '{name}' decompresses past the {total_mb} MB budget shared by the document's parts"
        )
    };
    let cap = OOXML_PART_CAP.min(*budget);
    if cap == 0 {
        return Err(shared());
    }
    let data = dir.read(file, name, cap).map_err(|e| {
        if !e.contains("extraction cap") {
            format!("OOXML part {e}")
        } else if *budget >= OOXML_PART_CAP {
            format!(
                "OOXML part '{name}' is over the {} MB part cap",
                OOXML_PART_CAP / (1024 * 1024)
            )
        } else {
            shared()
        }
    })?;
    *budget -= data.len();
    Ok(Some(data))
}

/// A shared or inline string item: the `<t>` of a plain item, or the
/// `<t>` of every rich-text run (`<r>`); phonetic runs are not cell text.
fn push_rich_text(inner: &[u8], out: &mut String) -> Result<(), String> {
    for_each_child(inner, |e| match e.local() {
        "t" => {
            leaf_text(e.inner, out);
            Ok(true)
        }
        "r" => push_rich_text(e.inner, out).map(|()| true),
        _ => Ok(true), // rPr, rPh, phoneticPr
    })
}

/// `xl/sharedStrings.xml` → the string table, in document order.
fn parse_shared_strings(xml: &[u8]) -> Result<Vec<String>, String> {
    let mut shared = Vec::new();
    if let Some(sst) = first_child(xml, "sst")? {
        for_each_child(sst.inner, |si| {
            if si.local() == "si" {
                let mut text = String::new();
                push_rich_text(si.inner, &mut text)?;
                shared.push(text);
            }
            Ok(true)
        })?;
    }
    Ok(shared)
}

/// One `<sheet>` of `xl/workbook.xml`: its name and relationship id.
struct SheetRef {
    name: String,
    id: Option<String>,
}

fn parse_workbook(xml: &[u8]) -> Result<Vec<SheetRef>, String> {
    let mut sheets = Vec::new();
    let list = match first_child(xml, "workbook")? {
        Some(root) => direct_child(root.inner, "sheets")?,
        None => None,
    };
    if let Some(list) = list {
        for_each_child(list.inner, |e| {
            if e.local() == "sheet" {
                sheets.push(SheetRef {
                    name: e.attr_text("name").unwrap_or_default(),
                    id: e.attr("id").map(str::to_string),
                });
            }
            Ok(true)
        })?;
    }
    Ok(sheets)
}

/// `Id` → `Target` of a `.rels` part; external targets are skipped.
fn parse_rels(xml: &[u8]) -> Result<HashMap<String, String>, String> {
    let mut rels = HashMap::new();
    if let Some(root) = first_child(xml, "Relationships")? {
        for_each_child(root.inner, |e| {
            if e.local() == "Relationship"
                && e.attr("TargetMode") != Some("External")
                && let (Some(id), Some(target)) = (e.attr("Id"), e.attr("Target"))
            {
                rels.insert(id.to_string(), target.to_string());
            }
            Ok(true)
        })?;
    }
    Ok(rels)
}

/// Resolve a relationship target against the directory of its source
/// part (`xl/` for the workbook): package-absolute (`/xl/…`) or
/// relative, with `.`/`..` segments folded.
fn resolve_part(base_dir: &str, target: &str) -> String {
    let joined = if target.starts_with('/') {
        target.trim_start_matches('/').to_string()
    } else {
        format!("{base_dir}{target}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for segment in joined.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

/// Why a workbook's sheets are listed by worksheet part name rather
/// than by their own names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SheetNameFallback {
    NoWorkbook,
    NoRels,
}

struct SheetList {
    sheets: Vec<(String, Option<String>)>,
    fallback: Option<SheetNameFallback>,
}

/// Sheets in workbook order with the archive path of each worksheet;
/// `None` when a sheet has no worksheet part (a chartsheet, or a
/// relationship that resolves to nothing). Without a usable workbook
/// part the worksheets themselves are listed in name order.
fn sheet_parts(
    dir: &ZipDir,
    workbook: Option<&[u8]>,
    rels: Option<&[u8]>,
) -> Result<SheetList, String> {
    let mut sheets: Vec<(String, Option<String>)> = Vec::new();
    let rels = rels.map(parse_rels).transpose()?.unwrap_or_default();
    if let Some(xml) = workbook {
        for sheet in parse_workbook(xml)? {
            let path = sheet
                .id
                .as_ref()
                .and_then(|id| rels.get(id))
                .map(|target| resolve_part("xl/", target))
                .filter(|path| dir.find(path).is_some());
            sheets.push((sheet.name, path));
        }
    }
    if !sheets.iter().all(|(_, path)| path.is_none()) {
        return Ok(SheetList {
            sheets,
            fallback: None,
        });
    }
    let mut paths: Vec<&str> = dir
        .entries()
        .iter()
        .map(|e| e.name.as_str())
        .filter(|n| n.starts_with("xl/worksheets/") && n.ends_with(".xml"))
        .collect();
    paths.sort_by(|a, b| digit_aware_cmp(a, b));
    Ok(SheetList {
        sheets: paths
            .into_iter()
            .map(|p| {
                let stem = p.rsplit('/').next().unwrap_or(p);
                (
                    stem.trim_end_matches(".xml").to_string(),
                    Some(p.to_string()),
                )
            })
            .collect(),
        fallback: Some(if workbook.is_some() {
            SheetNameFallback::NoRels
        } else {
            SheetNameFallback::NoWorkbook
        }),
    })
}

/// A cell's content. Numbers, error codes, dates and string results
/// are kept as written (`Raw`); shared strings resolve at render time.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CellValue {
    Text(String),
    Bool(bool),
    Raw(String),
    Shared(u32),
}

/// A worksheet: only the rows inside the preview cap keep their cells,
/// but every non-empty row counts and the column extent covers them all.
#[derive(Debug, Default)]
struct Sheet {
    rows: Vec<Vec<(u32, CellValue)>>,
    total_rows: usize,
    cols: u32,
}

/// `B3` → (column 1, row 2): the letters are a base-26 column number
/// and the number a 1-based row.
fn parse_cell_ref(r: &str) -> Option<(u32, u32)> {
    let bytes = r.as_bytes();
    let mut col: u64 = 0;
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
        col = col
            .saturating_mul(26)
            .saturating_add(u64::from(bytes[i].to_ascii_uppercase() - b'A') + 1);
        i += 1;
    }
    let row = r[i..].trim().parse::<u32>().ok()?;
    (col >= 1 && row >= 1).then(|| ((col - 1).min(u64::from(u32::MAX)) as u32, row - 1))
}

/// `0` → `A`, `25` → `Z`, `26` → `AA`.
fn column_letters(mut index: u32) -> String {
    let mut out = Vec::new();
    loop {
        out.push(b'A' + (index % 26) as u8);
        if index < 26 {
            break;
        }
        index = index / 26 - 1;
    }
    out.reverse();
    String::from_utf8(out).unwrap_or_default()
}

/// The value of one `<c>`: `None` for an empty cell. A cell whose `<v>`
/// is empty but that carries a formula renders `=<formula>`.
fn cell_value(c: &XmlElem, shared: &[String]) -> Result<Option<CellValue>, String> {
    let (mut value, mut formula, mut inline) = (String::new(), String::new(), String::new());
    let mut has_formula = false;
    for_each_child(c.inner, |e| {
        match e.local() {
            "v" => leaf_text(e.inner, &mut value),
            "f" => {
                leaf_text(e.inner, &mut formula);
                has_formula = true;
            }
            "is" => push_rich_text(e.inner, &mut inline)?,
            _ => {}
        }
        Ok(true)
    })?;
    let value = (!value.is_empty()).then_some(value);
    let formula = (has_formula && !formula.is_empty()).then_some(formula);
    let as_formula = || formula.as_ref().map(|f| CellValue::Raw(format!("={f}")));
    Ok(match c.attr("t").unwrap_or("") {
        "s" => match value.as_deref().and_then(parse_u32) {
            Some(i) if shared.get(i as usize).is_some_and(|s| !s.is_empty()) => {
                Some(CellValue::Shared(i))
            }
            _ => None,
        },
        "inlineStr" => (!inline.is_empty())
            .then_some(CellValue::Text(inline))
            .or_else(as_formula),
        "b" => value
            .as_deref()
            .map(|v| CellValue::Bool(v.trim() == "1"))
            .or_else(as_formula),
        _ => value.map(CellValue::Raw).or_else(as_formula),
    })
}

/// One worksheet part → its cells. Cells and rows without an `r`
/// attribute follow the previous one, as the format specifies.
fn parse_sheet(xml: &[u8], shared: &[String]) -> Result<Sheet, String> {
    let mut sheet = Sheet::default();
    let data = match first_child(xml, "worksheet")? {
        Some(root) => direct_child(root.inner, "sheetData")?,
        None => None,
    };
    let Some(data) = data else {
        return Ok(sheet);
    };
    let mut next_row = 0u32;
    for_each_child(data.inner, |row| {
        if row.local() != "row" {
            return Ok(true);
        }
        let row_no = row
            .attr("r")
            .and_then(parse_u32)
            .map_or(next_row, |r| r.saturating_sub(1));
        next_row = row_no.saturating_add(1);
        // rows past the preview cap only count (and widen the column
        // extent); their cell values are never materialized
        let keep = sheet.rows.len() < XLSX_MAX_ROWS;
        let mut cells = Vec::new();
        let mut any_cell = false;
        let mut next_col = 0u32;
        for_each_child(row.inner, |c| {
            if c.local() != "c" {
                return Ok(true);
            }
            let col = c
                .attr("r")
                .and_then(parse_cell_ref)
                .map_or(next_col, |(col, _)| col);
            next_col = col.saturating_add(1);
            if keep {
                if let Some(value) = cell_value(&c, shared)? {
                    sheet.cols = sheet.cols.max(col.saturating_add(1));
                    cells.push((col, value));
                }
            } else {
                sheet.cols = sheet.cols.max(col.saturating_add(1));
                any_cell = true;
            }
            Ok(true)
        })?;
        if !cells.is_empty() {
            sheet.total_rows += 1;
            sheet.rows.push(cells);
        } else if any_cell {
            sheet.total_rows += 1;
        }
        Ok(true)
    })?;
    Ok(sheet)
}

/// A rendered cell of the sheet table.
fn sheet_cell(cells: &[(u32, CellValue)], col: u32, shared: &[String]) -> String {
    let Some((_, value)) = cells.iter().find(|(c, _)| *c == col) else {
        return String::new();
    };
    match value {
        CellValue::Text(s) | CellValue::Raw(s) => md_cell(s, XLSX_CELL_CHARS),
        CellValue::Bool(b) => (if *b { "TRUE" } else { "FALSE" }).to_string(),
        CellValue::Shared(i) => md_cell(
            shared.get(*i as usize).map_or("", String::as_str),
            XLSX_CELL_CHARS,
        ),
    }
}

fn render_sheet(out: &mut String, name: &str, sheet: &Sheet, shared: &[String]) {
    out.push_str(&format!(
        "## Sheet: {name} ({} rows × {} cols)\n",
        sheet.total_rows, sheet.cols
    ));
    if sheet.rows.is_empty() {
        out.push_str("(empty sheet)\n\n");
        return;
    }
    let cols = (sheet.cols as usize).clamp(1, XLSX_MAX_COLS);
    let table: Vec<Vec<String>> = sheet
        .rows
        .iter()
        .map(|cells| {
            (0..cols as u32)
                .map(|col| sheet_cell(cells, col, shared))
                .collect()
        })
        .collect();
    // a lone row is data, not a header: letter its columns instead
    let letters: Vec<String> = (0..cols as u32).map(column_letters).collect();
    let lone = sheet.total_rows == 1;
    let header: &[String] = if lone { &letters } else { &table[0] };
    let body: &[Vec<String>] = if lone { &table[..] } else { &table[1..] };
    let line = |cells: &[String]| format!("| {} |\n", cells.join(" | "));
    out.push_str(&line(header));
    out.push_str(&format!("|{}\n", " --- |".repeat(cols)));
    for row in body {
        out.push_str(&line(row));
    }
    if sheet.total_rows > sheet.rows.len() {
        out.push_str(&format!(
            "... (truncated, {} more rows)\n",
            sheet.total_rows - sheet.rows.len()
        ));
    }
    if sheet.cols as usize > XLSX_MAX_COLS {
        out.push_str(&format!(
            "... (truncated, {} more columns)\n",
            sheet.cols as usize - XLSX_MAX_COLS
        ));
    }
    out.push('\n');
}

/// Text of an `.xlsx` workbook: `# Workbook (N sheets)` and one
/// markdown table per sheet, in workbook order (falling back to the
/// worksheet parts in name order when the workbook part is unusable).
pub fn xlsx_text(dir: &ZipDir, file: &mut std::fs::File) -> Result<String, String> {
    let mut budget = MAX_OOXML_TOTAL_BYTES;
    let mut shared = Vec::new();
    if let Some(xml) = ooxml_part(dir, file, "xl/sharedStrings.xml", &mut budget)? {
        shared = parse_shared_strings(&xml)?;
    }
    let workbook = ooxml_part(dir, file, "xl/workbook.xml", &mut budget)?;
    let rels = ooxml_part(dir, file, "xl/_rels/workbook.xml.rels", &mut budget)?;
    let SheetList { sheets, fallback } = sheet_parts(dir, workbook.as_deref(), rels.as_deref())?;
    let note = match fallback {
        None => String::new(),
        Some(SheetNameFallback::NoWorkbook) => {
            "; worksheet parts listed by name — no workbook part".to_string()
        }
        Some(SheetNameFallback::NoRels) => {
            "; worksheet parts listed by name — sheet relationships unresolved".to_string()
        }
    };
    let mut out = format!("# Workbook ({} sheets{note})\n\n", sheets.len());
    for (name, path) in &sheets {
        let Some(path) = path else {
            out.push_str(&format!(
                "## Sheet: {name} (worksheet part not found in the archive)\n\n"
            ));
            continue;
        };
        let Some(xml) = ooxml_part(dir, file, path, &mut budget)? else {
            continue;
        };
        render_sheet(&mut out, name, &parse_sheet(&xml, &shared)?, &shared);
    }
    if sheets.is_empty() {
        out.push_str("(no worksheets in this workbook)\n");
    }
    Ok(out)
}

// ------------------------------------------------------------------ DOCX

/// Text of one paragraph: `<w:t>` runs decoded, `<w:tab/>` a tab,
/// `<w:br/>`/`<w:cr/>` a line break, footnote markers as `[^id]`, the
/// paragraphs of a text box (DrawingML) broken onto their own lines.
/// Field codes, deleted text and property elements contribute nothing.
fn collect_run_text(inner: &[u8], out: &mut String) -> Result<(), String> {
    for_each_child(inner, |e| {
        match e.local() {
            "t" => leaf_text(e.inner, out),
            "tab" | "ptab" => out.push('\t'),
            "br" | "cr" => out.push('\n'),
            "noBreakHyphen" => out.push('\u{2011}'),
            "softHyphen" => out.push('\u{ad}'),
            "footnoteReference" | "endnoteReference" => {
                out.push_str(&format!("[^{}]", e.attr("id").unwrap_or("?")));
            }
            "p" => {
                out.push('\n');
                collect_run_text(e.inner, out)?;
            }
            "AlternateContent" => {
                // Choice and Fallback carry the same drawing twice
                for_each_child(e.inner, |choice| {
                    collect_run_text(choice.inner, out)?;
                    Ok(false)
                })?;
            }
            "pPr" | "rPr" | "tblPr" | "tblGrid" | "trPr" | "tcPr" | "sectPr" | "sym"
            | "instrText" | "delText" | "delInstrText" => {}
            _ => collect_run_text(e.inner, out)?,
        }
        Ok(true)
    })
}

/// Built-in heading style ids (`Heading1`…`Heading6`, `Title` — any
/// casing or spacing) and the canonical style names (`heading 1`) →
/// markdown level.
fn heading_level(style: &str) -> Option<u8> {
    let id: String = style
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    Some(match id.as_str() {
        "title" => 1,
        "heading1" => 1,
        "heading2" => 2,
        "heading3" => 3,
        "heading4" => 4,
        "heading5" => 5,
        "heading6" => 6,
        _ => return None,
    })
}

/// `styleId` → heading level for every paragraph style whose canonical
/// `w:name` is `heading N` or `Title` — locale-independent (a German
/// Word writes `styleId="Überschrift1"` with `w:name="heading 1"`).
fn parse_heading_styles(xml: &[u8], headings: &mut HashMap<String, u8>) -> Result<(), String> {
    let Some(root) = first_child(xml, "styles")? else {
        return Ok(());
    };
    for_each_child(root.inner, |e| {
        if e.local() == "style"
            && let Some(id) = e.attr("styleId")
            && let Some(level) = direct_child(e.inner, "name")?
                .and_then(|n| n.attr("val"))
                .and_then(heading_level)
        {
            headings.insert(id.to_string(), level);
        }
        Ok(true)
    })
}

/// Append text for the rendered document, dropping control characters
/// other than tab and newline.
fn push_clean(out: &mut String, text: &str) {
    out.extend(
        text.chars()
            .filter(|c| matches!(c, '\t' | '\n') || !c.is_control()),
    );
}

/// Ensure a blank line separates a new block from whatever came before
/// it (list items end with a single newline; other blocks with two).
fn ensure_block_break(out: &mut String) {
    if !out.is_empty() && !out.ends_with("\n\n") {
        out.push('\n');
    }
}

/// One body-level paragraph: a heading line, a list item (`- `, indented
/// by its numbering level) or a plain paragraph; empty paragraphs are
/// spacing and render nothing.
fn paragraph_line(
    p: &XmlElem,
    headings: &HashMap<String, u8>,
    out: &mut String,
) -> Result<(), String> {
    let mut level = 0u8;
    let mut indent: Option<usize> = None;
    if let Some(ppr) = direct_child(p.inner, "pPr")? {
        if let Some(style) = direct_child(ppr.inner, "pStyle")? {
            level = style
                .attr("val")
                .and_then(|id| heading_level(id).or_else(|| headings.get(id).copied()))
                .unwrap_or(0);
        }
        if level == 0 {
            if let Some(ol) = direct_child(ppr.inner, "outlineLvl")? {
                level = ol
                    .attr("val")
                    .and_then(parse_u32)
                    .filter(|v| *v < 6)
                    .map_or(0, |v| v as u8 + 1);
            }
        }
        if level == 0 {
            if let Some(npr) = direct_child(ppr.inner, "numPr")? {
                indent = Some(
                    direct_child(npr.inner, "ilvl")?
                        .and_then(|e| e.attr("val"))
                        .and_then(parse_u32)
                        .unwrap_or(0)
                        .min(8) as usize,
                );
            }
        }
    }
    let mut text = String::new();
    collect_run_text(p.inner, &mut text)?;
    let text = text.trim();
    if text.is_empty() {
        return Ok(());
    }
    let list = level == 0 && indent.is_some();
    if !list {
        ensure_block_break(out);
    }
    if level > 0 {
        out.push_str(&"#".repeat(level as usize));
        out.push(' ');
    } else if let Some(n) = indent {
        out.push_str(&"  ".repeat(n));
        out.push_str("- ");
    }
    push_clean(out, text);
    if list {
        out.push('\n');
    } else {
        out.push_str("\n\n");
    }
    Ok(())
}

/// The paragraphs of a table cell in document order (those of nested
/// tables included).
fn collect_paragraphs(inner: &[u8], parts: &mut Vec<String>) -> Result<(), String> {
    for_each_child(inner, |e| match e.local() {
        "p" => {
            let mut text = String::new();
            collect_run_text(e.inner, &mut text)?;
            let text = text.trim().replace('\n', " ");
            if !text.is_empty() {
                parts.push(text);
            }
            Ok(true)
        }
        "tr" | "tc" | "tbl" | "sdt" | "sdtContent" | "customXml" | "ins" => {
            collect_paragraphs(e.inner, parts).map(|()| true)
        }
        _ => Ok(true),
    })
}

/// A `<w:tbl>` as a markdown table: the first row is the header, a
/// cell's paragraphs join with spaces, a `gridSpan` pads the spanned
/// columns.
fn render_table(inner: &[u8], out: &mut String) -> Result<(), String> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    for_each_child(inner, |tr| {
        if tr.local() != "tr" {
            return Ok(true);
        }
        let mut cells = Vec::new();
        for_each_child(tr.inner, |tc| {
            if tc.local() != "tc" {
                return Ok(true);
            }
            let mut parts = Vec::new();
            collect_paragraphs(tc.inner, &mut parts)?;
            cells.push(md_cell(&parts.join(" "), DOCX_CELL_CHARS));
            let span = match direct_child(tc.inner, "tcPr")? {
                Some(pr) => direct_child(pr.inner, "gridSpan")?,
                None => None,
            }
            .and_then(|g| g.attr("val"))
            .and_then(parse_u32)
            .unwrap_or(1)
            .clamp(1, 64) as usize;
            cells.extend(std::iter::repeat_n(String::new(), span - 1));
            Ok(true)
        })?;
        rows.push(cells);
        Ok(true)
    })?;
    let cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    for (i, row) in rows.iter().enumerate() {
        let mut line = String::from("|");
        for col in 0..cols {
            line.push(' ');
            line.push_str(row.get(col).map_or("", String::as_str));
            line.push_str(" |");
        }
        line.push('\n');
        out.push_str(&line);
        if i == 0 {
            out.push_str(&format!("|{}\n", " --- |".repeat(cols)));
        }
    }
    if cols > 0 {
        out.push('\n');
    }
    Ok(())
}

/// The body's block-level content: paragraphs, tables, and the content
/// of block-level containers (content controls, tracked insertions).
fn render_blocks(
    inner: &[u8],
    headings: &HashMap<String, u8>,
    out: &mut String,
) -> Result<(), String> {
    for_each_child(inner, |e| {
        let rendered = match e.local() {
            "p" => paragraph_line(&e, headings, out),
            "tbl" => {
                ensure_block_break(out);
                render_table(e.inner, out)
            }
            "sdt" => match direct_child(e.inner, "sdtContent")? {
                Some(content) => render_blocks(content.inner, headings, out),
                None => Ok(()),
            },
            "AlternateContent" => match direct_child(e.inner, "Choice")? {
                Some(choice) => render_blocks(choice.inner, headings, out),
                None => Ok(()),
            },
            "sectPr" | "bookmarkStart" | "bookmarkEnd" | "proofErr" | "del" | "moveFrom" => Ok(()),
            _ => render_blocks(e.inner, headings, out),
        };
        rendered.map(|()| true)
    })
}

/// `word/footnotes.xml` / `word/endnotes.xml`: every note that is not
/// a separator, as a markdown footnote definition under its heading.
fn render_notes(xml: &[u8], note: &str, title: &str, out: &mut String) -> Result<(), String> {
    let mut section = String::new();
    if let Some(root) = first_child(xml, &format!("{note}s"))? {
        for_each_child(root.inner, |e| {
            if e.local() == note
                && !matches!(
                    e.attr("type"),
                    Some("separator") | Some("continuationSeparator") | Some("continuationNotice")
                )
            {
                let mut parts = Vec::new();
                collect_paragraphs(e.inner, &mut parts)?;
                let text = parts.join(" ");
                if !text.is_empty() {
                    section.push_str(&format!("[^{}]: {text}\n", e.attr("id").unwrap_or("?")));
                }
            }
            Ok(true)
        })?;
    }
    if !section.is_empty() {
        ensure_block_break(out);
        out.push_str(&format!("## {title}\n\n{section}\n"));
    }
    Ok(())
}

/// Text of a `.docx` document: body paragraphs, headings, lists and
/// tables in order, then its footnotes and endnotes (when present).
pub fn docx_text(dir: &ZipDir, file: &mut std::fs::File) -> Result<String, String> {
    let mut budget = MAX_OOXML_TOTAL_BYTES;
    let Some(document) = ooxml_part(dir, file, "word/document.xml", &mut budget)? else {
        return Err("not a Word document (no word/document.xml part)".to_string());
    };
    let mut headings = HashMap::new();
    if let Some(styles) = ooxml_part(dir, file, "word/styles.xml", &mut budget)? {
        parse_heading_styles(&styles, &mut headings)?;
    }
    let mut out = String::new();
    let body = match first_child(&document, "document")? {
        Some(root) => direct_child(root.inner, "body")?,
        None => None,
    };
    if let Some(body) = body {
        render_blocks(body.inner, &headings, &mut out)?;
    }
    if let Some(notes) = ooxml_part(dir, file, "word/footnotes.xml", &mut budget)? {
        render_notes(&notes, "footnote", "Footnotes", &mut out)?;
    }
    if let Some(notes) = ooxml_part(dir, file, "word/endnotes.xml", &mut budget)? {
        render_notes(&notes, "endnote", "Endnotes", &mut out)?;
    }
    while out.ends_with('\n') {
        out.pop();
    }
    out.push('\n');
    Ok(out)
}

/// Characters of one table cell kept in the docx table preview.
const DOCX_CELL_CHARS: usize = 1_000;

// ---------------------------------------------------------------- SQLite
//
// A read-only walk of the SQLite 3 file format: the header, b-tree
// pages, cells, records and overflow chains are decoded straight off
// the bytes — nothing is executed and no helper process is spawned.
// Every index into the (untrusted) file is checked; a truncated or
// corrupt database is an error, never a panic.

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";
/// Rows counted in one table before its count reads `N+`.
const SQLITE_ROW_CAP: usize = 1_000;
/// Sample rows rendered per table.
const SQLITE_SAMPLE_ROWS: usize = 5;
/// User tables previewed per database.
const SQLITE_TABLE_CAP: usize = 50;
/// `sqlite_schema` rows read before the schema listing is cut off.
const SQLITE_SCHEMA_CAP: usize = 2_000;
/// Pages read per database (every b-tree or overflow page costs one).
const SQLITE_PAGE_BUDGET: u32 = 32_768;
/// Payload bytes of one sampled row assembled before it is cut.
const SQLITE_SAMPLE_BYTES: usize = 64 * 1024;
/// Characters of one TEXT value shown in a sample row.
const SQLITE_TEXT_CHARS: usize = 200;
/// Deepest b-tree walked (SQLite's own layout stays far below).
const SQLITE_MAX_DEPTH: usize = 32;
/// Sentinel for "the page budget ran out while walking a b-tree": a
/// table walk turns it into a `N+` count, the schema walk surfaces it.
const SQLITE_OVER_BUDGET: &str = "sqlite: the page-read budget ran out";

/// The 100-byte header, validated.
#[derive(Debug, Clone, Copy)]
struct SqliteHeader {
    page_size: usize,
    /// Page bytes available to b-trees (page size minus reserved bytes).
    usable: usize,
    page_count: u32,
    /// Write version 2: the database is in WAL mode, so recent commits
    /// may live in the `-wal` sidecar rather than this file.
    wal: bool,
    freelist: u32,
    /// 1 = UTF-8, 2 = UTF-16le, 3 = UTF-16be (0 in an empty database).
    encoding: u32,
    user_version: i32,
    application_id: u32,
}

fn parse_sqlite_header(head: &[u8], file_len: u64) -> Result<SqliteHeader, String> {
    if head.len() < 100 {
        return Err(format!(
            "sqlite: file is truncated (the 100-byte header has only {} bytes)",
            head.len()
        ));
    }
    let be16 = |at: usize| u16::from_be_bytes([head[at], head[at + 1]]);
    let be32 = |at: usize| u32::from_be_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    let page_size = match be16(16) {
        1 => 65_536,
        raw => usize::from(raw),
    };
    if !(512..=65_536).contains(&page_size) || !page_size.is_power_of_two() {
        return Err(format!(
            "sqlite: invalid page size {page_size} (must be a power of two from 512 to 65536)"
        ));
    }
    let usable = page_size - usize::from(head[20]);
    if usable < 480 {
        return Err(
            "sqlite: invalid header (reserved bytes leave fewer than 480 usable bytes per page)"
                .to_string(),
        );
    }
    let schema_format = be32(44);
    if schema_format > 4 {
        return Err(format!("sqlite: unsupported schema format {schema_format}"));
    }
    let encoding = be32(56);
    if encoding > 3 {
        return Err(format!("sqlite: invalid text encoding {encoding}"));
    }
    // The in-header page count counts only when it is non-zero and the
    // change counter matches the version-valid-for stamp; otherwise the
    // file size decides (a legacy file, or one written by a crash).
    let page_count = match (be32(28), be32(24) == be32(92)) {
        (count, true) if count != 0 => count,
        _ => u32::try_from(file_len / page_size as u64).unwrap_or(u32::MAX),
    };
    Ok(SqliteHeader {
        page_size,
        usable,
        page_count,
        wal: head[18] == 2,
        freelist: be32(36),
        encoding,
        user_version: be32(60) as i32,
        application_id: be32(68),
    })
}

/// Big-endian `u32` at the start of `bytes` ("corrupt" when short).
fn be_u32(bytes: &[u8]) -> Result<u32, String> {
    let at = bytes
        .get(..4)
        .ok_or_else(|| "sqlite: corrupt (value runs past the page)".to_string())?;
    Ok(u32::from_be_bytes([at[0], at[1], at[2], at[3]]))
}

/// SQLite varint at `pos`: 1–8 bytes of 7 bits each (high bit = more)
/// or 9 bytes where the last contributes 8. Returns `(value, length)`.
fn read_varint(bytes: &[u8], pos: usize) -> Result<(u64, usize), String> {
    let short = || "sqlite: corrupt (varint runs past its bytes)".to_string();
    let mut value: u64 = 0;
    for i in 0..8 {
        let b = *bytes.get(pos + i).ok_or_else(short)?;
        value = (value << 7) | u64::from(b & 0x7F);
        if b & 0x80 == 0 {
            return Ok((value, i + 1));
        }
    }
    let b = *bytes.get(pos + 8).ok_or_else(short)?;
    Ok(((value << 8) | u64::from(b), 9))
}

/// Big-endian two's-complement integer of 1–8 bytes.
fn be_int(bytes: &[u8]) -> i64 {
    let mut value: i64 = if bytes[0] & 0x80 != 0 { -1 } else { 0 };
    for &b in bytes {
        value = (value << 8) | i64::from(b);
    }
    value
}

/// TEXT in the database's encoding, decoded lossily.
fn decode_sqlite_text(bytes: &[u8], encoding: u32) -> String {
    let (le, be) = (encoding == 2, encoding == 3);
    if le || be {
        let units: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|p| {
                let pair = [p[0], p[1]];
                if be {
                    u16::from_be_bytes(pair)
                } else {
                    u16::from_le_bytes(pair)
                }
            })
            .collect();
        return String::from_utf16_lossy(&units);
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// One column value of a record; blobs keep only their size.
#[derive(Debug, Clone, PartialEq)]
enum SqlValue {
    Null,
    Int(i64),
    Real(f64),
    Text(String),
    Blob(usize),
    /// A value cut by the sample-payload cap.
    Cut,
}

/// Body length of a serial type; `None` for the reserved types 10/11.
fn serial_len(serial: u64) -> Option<usize> {
    Some(match serial {
        0 | 8 | 9 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        5 => 6,
        6 | 7 => 8,
        10 | 11 => return None,
        n => usize::try_from((n - 12) / 2).ok()?,
    })
}

/// Decode a record payload (header of serial types, then the values).
/// When `truncated` marks a payload cut by the sample cap, a value that
/// runs past the cut ends the record as [`SqlValue::Cut`]; otherwise
/// that is corruption.
fn decode_record(
    payload: &[u8],
    encoding: u32,
    truncated: bool,
    out: &mut Vec<SqlValue>,
) -> Result<(), String> {
    let (header_len, n) = read_varint(payload, 0)?;
    let header_len = usize::try_from(header_len)
        .ok()
        .filter(|h| *h >= n && *h <= payload.len())
        .ok_or_else(|| "sqlite: corrupt record (header longer than its payload)".to_string())?;
    let mut hp = n;
    let mut body = header_len;
    while hp < header_len {
        let (serial, m) = read_varint(payload, hp)?;
        if hp + m > header_len {
            return Err("sqlite: corrupt record (serial type runs past the header)".to_string());
        }
        hp += m;
        let len = serial_len(serial)
            .ok_or_else(|| format!("sqlite: corrupt record (reserved serial type {serial})"))?;
        let Some(bytes) = payload.get(body..body + len) else {
            if truncated {
                out.push(SqlValue::Cut);
                return Ok(());
            }
            return Err("sqlite: corrupt record (a value runs past its payload)".to_string());
        };
        body += len;
        out.push(match serial {
            0 => SqlValue::Null,
            1..=6 => SqlValue::Int(be_int(bytes)),
            7 => {
                let mut bits = [0u8; 8];
                bits.copy_from_slice(bytes);
                SqlValue::Real(f64::from_bits(u64::from_be_bytes(bits)))
            }
            8 => SqlValue::Int(0),
            9 => SqlValue::Int(1),
            n if n % 2 == 0 => SqlValue::Blob(len),
            _ => SqlValue::Text(decode_sqlite_text(bytes, encoding)),
        });
    }
    Ok(())
}

/// A page's b-tree header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageKind {
    /// `0x05`: table interior — cells hold a child page and a rowid.
    TableInterior,
    /// `0x0d`: table leaf — cells hold a rowid and a record.
    TableLeaf,
    /// `0x02`: index interior — cells hold a child page and a record.
    IndexInterior,
    /// `0x0a`: index leaf — cells hold a record.
    IndexLeaf,
}

struct BtreeHeader {
    kind: PageKind,
    cells: usize,
    /// Offset of the cell pointer array within the page.
    ptrs_at: usize,
    /// Right-most child (interior pages only).
    right: u32,
}

fn btree_header(page: &[u8], page_no: u32, usable: usize) -> Result<BtreeHeader, String> {
    // page 1 carries the database header first
    let base = if page_no == 1 { 100 } else { 0 };
    let raw = page
        .get(base..base + 12)
        .ok_or_else(|| format!("sqlite: corrupt (page {page_no} has no complete header)"))?;
    let (kind, len) = match raw[0] {
        2 => (PageKind::IndexInterior, 12),
        5 => (PageKind::TableInterior, 12),
        10 => (PageKind::IndexLeaf, 8),
        13 => (PageKind::TableLeaf, 8),
        other => {
            return Err(format!(
                "sqlite: corrupt (page {page_no} has unknown b-tree type {other:#04x})"
            ));
        }
    };
    let cells = u16::from_be_bytes([raw[3], raw[4]]) as usize;
    let ptrs_at = base + len;
    if ptrs_at + cells * 2 > usable {
        return Err(format!(
            "sqlite: corrupt (page {page_no} declares {cells} cells, more than fit on a page)"
        ));
    }
    let right = if len == 12 {
        u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]])
    } else {
        0
    };
    Ok(BtreeHeader {
        kind,
        cells,
        ptrs_at,
        right,
    })
}

/// Offset of cell `i` within its page.
fn cell_offset(page: &[u8], bt: &BtreeHeader, i: usize, usable: usize) -> Result<usize, String> {
    let at = bt.ptrs_at + i * 2;
    let off = u16::from_be_bytes([page[at], page[at + 1]]) as usize;
    if off < bt.ptrs_at || off >= usable {
        return Err(format!(
            "sqlite: corrupt (cell {i} points outside its page)"
        ));
    }
    Ok(off)
}

/// A cell's payload: the bytes on the page plus the first overflow
/// page, if any.
#[derive(Debug, Clone, Copy)]
struct Payload<'a> {
    rowid: i64,
    total: usize,
    local: &'a [u8],
    overflow: u32,
}

/// How many payload bytes stay on the page: all of them under
/// `max_local`, otherwise the minimum plus a whole number of overflow
/// pages' worth when that fits, else the minimum.
fn local_payload(total: usize, usable: usize, max_local: usize, min_local: usize) -> usize {
    if total <= max_local {
        return total;
    }
    let k = min_local + (total - min_local) % (usable - 4);
    if k <= max_local { k } else { min_local }
}

const PAST_PAGE: &str = "sqlite: corrupt (payload runs past the page)";

/// Split a cell's payload (`total` bytes starting at `start`) into the
/// bytes stored on the page and the first overflow page (0 = none).
fn split_payload(
    page: &[u8],
    start: usize,
    total: usize,
    usable: usize,
    max_local: usize,
) -> Result<(&[u8], u32), String> {
    let min_local = (usable - 12) * 32 / 255 - 23;
    let local = local_payload(total, usable, max_local, min_local);
    let end = start + local;
    let on_page = page.get(start..end).ok_or_else(|| PAST_PAGE.to_string())?;
    let overflow = if local < total {
        be_u32(page.get(end..).ok_or_else(|| PAST_PAGE.to_string())?)?
    } else {
        0
    };
    Ok((on_page, overflow))
}

/// A table-leaf cell: payload size, rowid, then the record.
fn table_leaf_cell(page: &[u8], off: usize, usable: usize) -> Result<Payload<'_>, String> {
    let (total, n) = read_varint(page, off)?;
    let (rowid, m) = read_varint(page, off + n)?;
    let total = usize::try_from(total)
        .map_err(|_| format!("sqlite: corrupt (payload size {total} overflows)"))?;
    let (local, overflow) = split_payload(page, off + n + m, total, usable, usable - 35)?;
    Ok(Payload {
        rowid: rowid as i64,
        total,
        local,
        overflow,
    })
}

/// An index cell (leaf, or interior with a leading child page number):
/// the record is the entry itself.
fn index_cell(
    page: &[u8],
    off: usize,
    usable: usize,
    interior: bool,
) -> Result<(u32, Payload<'_>), String> {
    let past = || "sqlite: corrupt (cell runs past the page)".to_string();
    let child = if interior {
        be_u32(page.get(off..).ok_or_else(past)?)?
    } else {
        0
    };
    let at = off + if interior { 4 } else { 0 };
    let (total, n) = read_varint(page, at)?;
    let total = usize::try_from(total)
        .map_err(|_| format!("sqlite: corrupt (payload size {total} overflows)"))?;
    let max_local = (usable - 12) * 64 / 255 - 23;
    let (local, overflow) = split_payload(page, at + n, total, usable, max_local)?;
    Ok((
        child,
        Payload {
            rowid: 0,
            total,
            local,
            overflow,
        },
    ))
}

/// Receives the rows of one b-tree in key order.
trait RowVisitor {
    /// Whether payloads are assembled (sampling); a counting-only walk
    /// never follows an overflow chain.
    fn wants_payload(&self) -> bool;
    fn row(&mut self, rowid: i64, payload: &[u8], truncated: bool) -> Result<(), String>;
    /// The walk stops (and unwinds) once this is set.
    fn done(&self) -> bool;
}

/// An open database: pages are read one at a time, within a budget.
struct SqliteReader<'a, R: std::io::Read + std::io::Seek> {
    file: &'a mut R,
    hdr: SqliteHeader,
    file_len: u64,
    pages_left: u32,
}

impl<R: std::io::Read + std::io::Seek> SqliteReader<'_, R> {
    fn page(&mut self, page_no: u32) -> Result<Vec<u8>, String> {
        if self.pages_left == 0 {
            return Err(SQLITE_OVER_BUDGET.to_string());
        }
        if page_no == 0 || page_no > self.hdr.page_count {
            return Err(format!(
                "sqlite: corrupt (page {page_no} is outside the {}-page file)",
                self.hdr.page_count
            ));
        }
        let start = u64::from(page_no - 1) * self.hdr.page_size as u64;
        if start + self.hdr.page_size as u64 > self.file_len {
            return Err(format!(
                "sqlite: file is truncated (page {page_no} extends past the end of the file)"
            ));
        }
        self.file
            .seek(std::io::SeekFrom::Start(start))
            .map_err(|e| format!("sqlite: {e}"))?;
        let mut page = vec![0u8; self.hdr.page_size];
        self.file
            .read_exact(&mut page)
            .map_err(|_| format!("sqlite: file is truncated (page {page_no} is incomplete)"))?;
        self.pages_left -= 1;
        Ok(page)
    }

    /// The whole payload of a cell, cut at `SQLITE_SAMPLE_BYTES`;
    /// the flag says whether it was cut.
    fn assemble(
        &mut self,
        cell: &Payload<'_>,
        visited: &mut HashSet<u32>,
    ) -> Result<(Vec<u8>, bool), String> {
        let mut out = cell.local[..cell.local.len().min(SQLITE_SAMPLE_BYTES)].to_vec();
        if cell.overflow == 0 || out.len() >= SQLITE_SAMPLE_BYTES {
            let truncated = out.len() < cell.total;
            return Ok((out, truncated));
        }
        let mut next = cell.overflow;
        let mut got = out.len();
        while next != 0 {
            if !visited.insert(next) {
                return Err(format!(
                    "sqlite: corrupt (overflow page {next} appears twice — the chain loops)"
                ));
            }
            let page = self.page(next)?;
            let content = self.hdr.usable - 4;
            let take = content.min(cell.total - got).min(SQLITE_SAMPLE_BYTES - got);
            out.extend_from_slice(&page[4..4 + take]);
            got += take;
            if got >= SQLITE_SAMPLE_BYTES {
                let truncated = got < cell.total;
                return Ok((out, truncated));
            }
            next = be_u32(&page)?;
        }
        Ok((out, got < cell.total))
    }

    /// Walk the b-tree rooted at `root` in key order.
    fn walk(&mut self, root: u32, visitor: &mut dyn RowVisitor) -> Result<(), String> {
        let mut visited = HashSet::new();
        self.visit(root, 0, visitor, &mut visited)
    }

    fn visit(
        &mut self,
        page_no: u32,
        depth: usize,
        v: &mut dyn RowVisitor,
        visited: &mut HashSet<u32>,
    ) -> Result<(), String> {
        if depth > SQLITE_MAX_DEPTH {
            return Err(format!(
                "sqlite: corrupt (b-tree deeper than {SQLITE_MAX_DEPTH} levels)"
            ));
        }
        if !visited.insert(page_no) {
            return Err(format!(
                "sqlite: corrupt (page {page_no} appears twice in one b-tree — a cycle)"
            ));
        }
        let page = self.page(page_no)?;
        let usable = self.hdr.usable;
        let bt = btree_header(&page, page_no, usable)?;
        match bt.kind {
            PageKind::TableLeaf => {
                for i in 0..bt.cells {
                    let cell = table_leaf_cell(&page, cell_offset(&page, &bt, i, usable)?, usable)?;
                    self.deliver(&cell, v, visited)?;
                    if v.done() {
                        return Ok(());
                    }
                }
            }
            PageKind::TableInterior => {
                // the rowid keys are not rows: only the children carry data
                for i in 0..bt.cells {
                    let off = cell_offset(&page, &bt, i, usable)?;
                    self.visit(be_u32(&page[off..])?, depth + 1, v, visited)?;
                    if v.done() {
                        return Ok(());
                    }
                }
                self.visit(bt.right, depth + 1, v, visited)?;
            }
            PageKind::IndexLeaf | PageKind::IndexInterior => {
                // in key order: child, entry, child, entry, …, right-most
                let interior = bt.kind == PageKind::IndexInterior;
                for i in 0..bt.cells {
                    let off = cell_offset(&page, &bt, i, usable)?;
                    let (child, cell) = index_cell(&page, off, usable, interior)?;
                    if child != 0 {
                        self.visit(child, depth + 1, v, visited)?;
                        if v.done() {
                            return Ok(());
                        }
                    }
                    self.deliver(&cell, v, visited)?;
                    if v.done() {
                        return Ok(());
                    }
                }
                if interior {
                    self.visit(bt.right, depth + 1, v, visited)?;
                }
            }
        }
        Ok(())
    }

    /// Hand one cell to the visitor: its payload assembled when wanted.
    fn deliver(
        &mut self,
        cell: &Payload<'_>,
        v: &mut dyn RowVisitor,
        visited: &mut HashSet<u32>,
    ) -> Result<(), String> {
        let (payload, truncated) = if v.wants_payload() {
            self.assemble(cell, visited)?
        } else {
            (Vec::new(), false)
        };
        v.row(cell.rowid, &payload, truncated)
    }
}

/// One row of `sqlite_schema`.
struct SchemaRow {
    kind: String,
    name: String,
    tbl_name: String,
    rootpage: i64,
    sql: Option<String>,
}

fn schema_row(values: &[SqlValue]) -> Option<SchemaRow> {
    let text = |i: usize| match values.get(i) {
        Some(SqlValue::Text(s)) => Some(s.as_str()),
        _ => None,
    };
    let rootpage = match values.get(3) {
        Some(SqlValue::Int(i)) => *i,
        Some(SqlValue::Real(r)) => *r as i64,
        _ => 0,
    };
    Some(SchemaRow {
        kind: text(0)?.to_string(),
        name: text(1)?.to_string(),
        tbl_name: text(2).unwrap_or("").to_string(),
        rootpage,
        sql: text(4).map(str::to_string),
    })
}

/// Reads every row of `sqlite_schema`.
#[derive(Default)]
struct SchemaVisitor {
    encoding: u32,
    rows: Vec<SchemaRow>,
    done: bool,
}

impl RowVisitor for SchemaVisitor {
    fn wants_payload(&self) -> bool {
        !self.done
    }
    fn row(&mut self, _rowid: i64, payload: &[u8], truncated: bool) -> Result<(), String> {
        if self.done {
            return Ok(());
        }
        let mut values = Vec::new();
        decode_record(payload, self.encoding, truncated, &mut values)?;
        if let Some(row) = schema_row(&values) {
            self.rows.push(row);
        }
        self.done = self.rows.len() >= SQLITE_SCHEMA_CAP;
        Ok(())
    }
    fn done(&self) -> bool {
        self.done
    }
}

/// Counts a table's rows and keeps its first sample rows.
struct TableVisitor {
    encoding: u32,
    rows: usize,
    samples: Vec<(i64, Vec<SqlValue>)>,
    done: bool,
}

impl TableVisitor {
    fn new(encoding: u32) -> Self {
        Self {
            encoding,
            rows: 0,
            samples: Vec::new(),
            done: false,
        }
    }
}

impl RowVisitor for TableVisitor {
    fn wants_payload(&self) -> bool {
        self.samples.len() < SQLITE_SAMPLE_ROWS
    }
    fn row(&mut self, rowid: i64, payload: &[u8], truncated: bool) -> Result<(), String> {
        self.rows += 1;
        if self.wants_payload() {
            let mut values = Vec::new();
            decode_record(payload, self.encoding, truncated, &mut values)?;
            self.samples.push((rowid, values));
        }
        self.done = self.rows >= SQLITE_ROW_CAP;
        Ok(())
    }
    fn done(&self) -> bool {
        self.done
    }
}

// ------------------------------------------------------------ SQL shape

/// What a `CREATE TABLE` statement says about its rows.
#[derive(Debug, Default, PartialEq, Eq)]
struct TableShape {
    columns: Vec<String>,
    /// The `INTEGER PRIMARY KEY` column: an alias for the rowid, which
    /// the record stores as NULL.
    rowid_alias: Option<usize>,
    /// Rows live in an index b-tree, keyed primary-key first.
    without_rowid: bool,
    pk: Vec<usize>,
}

/// Skip whitespace and SQL comments (`-- …`, `/* … */`).
fn sql_skip_ws(sql: &[u8], mut i: usize) -> usize {
    loop {
        while i < sql.len() && sql[i].is_ascii_whitespace() {
            i += 1;
        }
        if sql[i..].starts_with(b"--") {
            i = find(&sql[i..], b"\n").map_or(sql.len(), |r| i + r + 1);
        } else if sql[i..].starts_with(b"/*") {
            i = find(&sql[i..], b"*/").map_or(sql.len(), |r| i + r + 2);
        } else {
            return i;
        }
    }
}

/// Position just past the quoted token at `i` (`"…"`, `'…'`, `` `…` ``,
/// `[…]`; a doubled quote escapes).
fn sql_quoted_end(sql: &[u8], i: usize) -> usize {
    let (close, doubled): (u8, bool) = match sql.get(i) {
        Some(b'[') => (b']', false),
        Some(q @ (b'"' | b'\'' | b'`')) => (*q, true),
        _ => return i + 1,
    };
    let mut j = i + 1;
    while j < sql.len() {
        if sql[j] == close {
            if doubled && sql.get(j + 1) == Some(&close) {
                j += 2;
                continue;
            }
            return j + 1;
        }
        j += 1;
    }
    sql.len()
}

/// A quoted identifier's name, or the token as written when bare.
fn sql_unquote(token: &str) -> String {
    let b = token.as_bytes();
    let quoted = b.len() >= 2
        && (matches!(b[0], b'"' | b'\'' | b'`') && b[b.len() - 1] == b[0]
            || b[0] == b'[' && b[b.len() - 1] == b']');
    if !quoted {
        return token.to_string();
    }
    let inner = &token[1..token.len() - 1];
    if b[0] == b'[' {
        inner.to_string()
    } else {
        let quote = (b[0] as char).to_string();
        inner.replace(&format!("{quote}{quote}"), &quote)
    }
}

/// Token spans of a SQL fragment: bare words, quoted tokens and single
/// punctuation characters (`(`, `)`, `,`).
fn sql_tokens(sql: &[u8]) -> Vec<(usize, usize)> {
    let mut tokens = Vec::new();
    let mut i = 0;
    loop {
        i = sql_skip_ws(sql, i);
        let Some(&b) = sql.get(i) else {
            break;
        };
        let start = i;
        match b {
            b'(' | b')' | b',' => i += 1,
            b'"' | b'\'' | b'`' | b'[' => i = sql_quoted_end(sql, i),
            _ => {
                i += 1;
                while i < sql.len()
                    && !sql[i].is_ascii_whitespace()
                    && !matches!(sql[i], b'(' | b')' | b',' | b'"' | b'\'' | b'`' | b'[')
                {
                    i += 1;
                }
            }
        }
        tokens.push((start, i));
    }
    tokens
}

/// Index of the `)` closing the `(` at `open` (quotes skipped); the
/// end of `sql` when unbalanced.
fn sql_matching_paren(sql: &[u8], open: usize) -> usize {
    let mut depth = 1usize;
    let mut i = open + 1;
    while i < sql.len() {
        let skip_to = match sql[i] {
            b'(' => {
                depth += 1;
                None
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
                None
            }
            b'"' | b'\'' | b'`' | b'[' => Some(sql_quoted_end(sql, i)),
            _ if sql[i..].starts_with(b"--") => find(&sql[i..], b"\n").map(|r| i + r + 1),
            _ if sql[i..].starts_with(b"/*") => find(&sql[i..], b"*/").map(|r| i + r + 2),
            _ => None,
        };
        i = skip_to.unwrap_or(i + 1);
    }
    sql.len()
}

/// Split a column definition list at its top-level commas.
fn sql_split_commas(list: &[u8]) -> Vec<&[u8]> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < list.len() {
        let skip_to = match list[i] {
            b'(' => {
                depth += 1;
                None
            }
            b')' => {
                depth = depth.saturating_sub(1);
                None
            }
            b',' if depth == 0 => {
                parts.push(&list[start..i]);
                start = i + 1;
                None
            }
            b'"' | b'\'' | b'`' | b'[' => Some(sql_quoted_end(list, i)),
            _ => None,
        };
        i = skip_to.unwrap_or(i + 1);
    }
    parts.push(&list[start..]);
    parts
}

/// Column names, the rowid alias and the primary key of a table, read
/// from its `CREATE TABLE` statement (an unparseable statement yields
/// the default: no names).
fn table_shape(sql: &str) -> TableShape {
    let sql = sql.as_bytes();
    let mut shape = TableShape::default();
    // the column list opens at the first unquoted `(` after the name
    let mut open = None;
    let mut i = 0usize;
    while i < sql.len() {
        i = sql_skip_ws(sql, i);
        match sql.get(i) {
            None => break,
            Some(b'(') => {
                open = Some(i);
                break;
            }
            Some(b'"' | b'\'' | b'`' | b'[') => i = sql_quoted_end(sql, i),
            Some(_) => i += 1,
        }
    }
    let Some(list_start) = open else {
        return shape;
    };
    let list_end = sql_matching_paren(sql, list_start);
    let tokens_of = |fragment: &[u8]| -> Vec<String> {
        sql_tokens(fragment)
            .iter()
            .map(|(s, e)| {
                let token = String::from_utf8_lossy(&fragment[*s..*e]).into_owned();
                match token.as_str() {
                    "(" | ")" | "," => token,
                    _ => token.to_ascii_uppercase(),
                }
            })
            .collect()
    };
    let mut types: Vec<String> = Vec::new();
    let mut pk_names: Vec<String> = Vec::new();
    for def in sql_split_commas(&sql[list_start + 1..list_end]) {
        let tokens = sql_tokens(def);
        let raw = |k: usize| {
            tokens
                .get(k)
                .map(|(s, e)| String::from_utf8_lossy(&def[*s..*e]).into_owned())
                .unwrap_or_default()
        };
        let words = tokens_of(def);
        let Some(first) = words.first() else {
            continue;
        };
        if ["CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN"].contains(&first.as_str()) {
            // a table constraint: only PRIMARY KEY (…) shapes the rows
            let at = if first == "CONSTRAINT" { 2 } else { 0 };
            if words.get(at).map(String::as_str) == Some("PRIMARY")
                && words.get(at + 1).map(String::as_str) == Some("KEY")
            {
                // (col [COLLATE name] [ASC|DESC], …)
                let mut k = at + 2;
                while k < words.len() && words[k] != ")" {
                    match words[k].as_str() {
                        "(" | "," | "ASC" | "DESC" | "AUTOINCREMENT" => k += 1,
                        "COLLATE" => k += 2,
                        _ => {
                            pk_names.push(sql_unquote(&raw(k)));
                            k += 1;
                        }
                    }
                }
            }
            continue;
        }
        let index = shape.columns.len();
        shape.columns.push(sql_unquote(&raw(0)));
        types.push(words.get(1).cloned().unwrap_or_default());
        if let Some(pk) = words
            .windows(2)
            .position(|w| w[0] == "PRIMARY" && w[1] == "KEY")
        {
            shape.pk.push(index);
            let desc = words.get(pk + 2).map(String::as_str) == Some("DESC");
            if words.get(1).map(String::as_str) == Some("INTEGER") && !desc {
                shape.rowid_alias = Some(index);
            }
        }
    }
    if shape.pk.is_empty() {
        for name in &pk_names {
            if let Some(index) = shape.columns.iter().position(|c| c == name) {
                shape.pk.push(index);
            }
        }
        if let [index] = shape.pk.as_slice()
            && types.get(*index).map(String::as_str) == Some("INTEGER")
        {
            shape.rowid_alias = Some(*index);
        }
    }
    shape.without_rowid = sql.get(list_end.saturating_add(1)..).is_some_and(|tail| {
        tokens_of(tail).starts_with(&["WITHOUT".to_string(), "ROWID".to_string()])
    });
    shape
}

/// The table columns in record order — `WITHOUT ROWID` rows store the
/// primary-key columns first, then the rest as declared.
fn record_order(shape: &TableShape, cols: usize) -> Vec<usize> {
    if !shape.without_rowid || shape.pk.is_empty() {
        return (0..cols).collect();
    }
    let non_pk: Vec<usize> = (0..cols).filter(|c| !shape.pk.contains(c)).collect();
    let mut order: Vec<usize> = shape.pk.to_vec();
    order.extend(non_pk);
    order
}

fn render_value(value: &SqlValue) -> String {
    match value {
        SqlValue::Null => "NULL".to_string(),
        SqlValue::Int(i) => i.to_string(),
        SqlValue::Real(f) => f.to_string(),
        SqlValue::Text(s) => md_cell(s, SQLITE_TEXT_CHARS),
        SqlValue::Blob(n) => format!("<blob {n} bytes>"),
        SqlValue::Cut => "…".to_string(),
    }
}

/// One sample row as table cells, a column per declared column (rows
/// written before an `ALTER TABLE ADD COLUMN` pad with NULL).
fn render_row(values: &[SqlValue], rowid: i64, shape: &TableShape) -> Vec<String> {
    let cols = shape.columns.len().max(values.len()).max(1);
    let order = record_order(shape, cols);
    let alias = shape.rowid_alias.filter(|_| !shape.without_rowid);
    (0..cols)
        .map(|col| match values.get(order[col]) {
            Some(SqlValue::Null) | None if alias == Some(col) => rowid.to_string(),
            Some(value) => render_value(value),
            None => "NULL".to_string(),
        })
        .collect()
}

/// Text of a SQLite 3 database: `# SQLite 3 Database` with a metadata
/// line, `## Schema` (every table, view, index and trigger with its
/// DDL) and `## Tables` (each user table: row count and up to 5 sample
/// rows). Read-only: the file is parsed, never executed.
pub fn sqlite_text(file: &mut std::fs::File) -> Result<String, String> {
    sqlite_text_from(file, SQLITE_PAGE_BUDGET)
}

/// [`sqlite_text`] over any seekable byte source, with the page budget
/// the walk may read.
fn sqlite_text_from<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    page_budget: u32,
) -> Result<String, String> {
    let mut head = [0u8; 100];
    file.seek(std::io::SeekFrom::Start(0))
        .map_err(|e| format!("sqlite: {e}"))?;
    file.read_exact(&mut head).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            "sqlite: file is truncated (the 100-byte header is incomplete)".to_string()
        } else {
            format!("sqlite: {e}")
        }
    })?;
    if !head.starts_with(SQLITE_MAGIC) {
        return Err("not a SQLite 3 database (missing the `SQLite format 3` header)".to_string());
    }
    let file_len = file
        .seek(std::io::SeekFrom::End(0))
        .map_err(|e| format!("sqlite: {e}"))?;
    let hdr = parse_sqlite_header(&head, file_len)?;
    let mut rd = SqliteReader {
        file,
        hdr,
        file_len,
        pages_left: page_budget,
    };
    let mut schema = SchemaVisitor {
        encoding: hdr.encoding,
        ..Default::default()
    };
    rd.walk(1, &mut schema)?;
    let encoding = match hdr.encoding {
        2 => "UTF-16le",
        3 => "UTF-16be",
        _ => "UTF-8",
    };
    let mut extra = String::new();
    if hdr.freelist > 0 {
        extra.push_str(&format!(" · {} free pages", hdr.freelist));
    }
    if hdr.wal {
        extra.push_str(" · WAL journal mode (recent commits may live in the -wal sidecar)");
    }
    let (mut tables, mut views, mut indexes, mut triggers) = (0, 0, 0, 0);
    for row in &schema.rows {
        if row.name.starts_with("sqlite_") {
            continue;
        }
        match row.kind.as_str() {
            "table" => tables += 1,
            "view" => views += 1,
            "index" => indexes += 1,
            "trigger" => triggers += 1,
            _ => {}
        }
    }
    let mut out = String::from("# SQLite 3 Database\n");
    out.push_str(&format!(
        "page size {} · {} pages ({}) · {encoding} · user_version {} · application_id {}{extra}\n\
         {tables} tables, {indexes} indexes, {views} views, {triggers} triggers\n\n",
        hdr.page_size,
        hdr.page_count,
        human_size(file_len),
        hdr.user_version,
        hdr.application_id
    ));
    out.push_str("## Schema\n");
    if schema.rows.is_empty() {
        out.push_str("(the database defines no objects)\n");
    }
    for row in &schema.rows {
        let on = if row.kind == "table" || row.name == row.tbl_name {
            String::new()
        } else {
            format!(" on `{}`", row.tbl_name)
        };
        match &row.sql {
            Some(sql) => out.push_str(&format!("- {} `{}`{on} — {sql};\n", row.kind, row.name)),
            None => out.push_str(&format!("- {} `{}`{on} (automatic)\n", row.kind, row.name)),
        }
    }
    if schema.done && !schema.rows.is_empty() {
        out.push_str(&format!(
            "… ({SQLITE_SCHEMA_CAP} schema objects shown; the rest are not listed)\n"
        ));
    }
    out.push_str("\n## Tables\n");
    let user_tables: Vec<&SchemaRow> = schema
        .rows
        .iter()
        .filter(|r| r.kind == "table" && !r.name.starts_with("sqlite_"))
        .collect();
    if user_tables.is_empty() {
        out.push_str("(no user tables)\n");
    }
    for (n, table) in user_tables.iter().enumerate() {
        if n == SQLITE_TABLE_CAP {
            out.push_str(&format!(
                "… ({} more tables not shown)\n",
                user_tables.len() - n
            ));
            break;
        }
        let shape = table_shape(table.sql.as_deref().unwrap_or(""));
        if table.rootpage <= 0 {
            out.push_str(&format!(
                "### `{}` (virtual table — its rows live in shadow tables)\n",
                table.name
            ));
            continue;
        }
        let mut visitor = TableVisitor::new(rd.hdr.encoding);
        let root = u32::try_from(table.rootpage).unwrap_or(u32::MAX);
        let budget_cut = match rd.walk(root, &mut visitor) {
            Ok(()) => false,
            Err(e) if e == SQLITE_OVER_BUDGET => true,
            Err(e) => return Err(format!("{e} — while reading table `{}`", table.name)),
        };
        let count = if visitor.rows >= SQLITE_ROW_CAP || budget_cut {
            format!("{}+", visitor.rows)
        } else {
            visitor.rows.to_string()
        };
        let layout = if shape.without_rowid {
            ", WITHOUT ROWID"
        } else {
            ""
        };
        out.push_str(&format!("### `{}` ({count} rows{layout})\n", table.name));
        if visitor.samples.is_empty() {
            out.push_str("(no rows)\n");
            continue;
        }
        let widest = visitor
            .samples
            .iter()
            .map(|(_, v)| v.len())
            .max()
            .unwrap_or(0);
        let cols = shape.columns.len().max(widest).max(1);
        let names: Vec<String> = (0..cols)
            .map(|c| {
                shape
                    .columns
                    .get(c)
                    .cloned()
                    .unwrap_or_else(|| format!("col{}", c + 1))
            })
            .collect();
        out.push_str(&format!("| {} |\n", names.join(" | ")));
        out.push_str(&format!("|{}\n", " --- |".repeat(cols)));
        for (rowid, values) in &visitor.samples {
            out.push_str(&format!(
                "| {} |\n",
                render_row(values, *rowid, &shape).join(" | ")
            ));
        }
        if visitor.rows > visitor.samples.len() {
            out.push_str(&format!(
                "({} of {count} rows shown)\n",
                visitor.samples.len()
            ));
        }
    }
    Ok(out)
}

#[cfg(any(test, feature = "test-util"))]
pub mod fixtures {
    //! Test-only fixture builders (minimal writers for the formats this
    //! module reads).
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::crc32;

    /// zlib-compress (PDF FlateDecode level).
    pub fn zlib(data: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(data).expect("zlib fixture");
        enc.finish().expect("zlib fixture")
    }

    /// raw deflate (ZIP method 8).
    pub fn deflate(data: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(data).expect("deflate fixture");
        enc.finish().expect("deflate fixture")
    }

    /// gzip-wrap (multi-member capable reader reads these).
    pub fn gzip(data: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(data).expect("gzip fixture");
        enc.finish().expect("gzip fixture")
    }

    /// A classic-xref PDF: catalog → pages → kids, each page one
    /// content stream. `page_bodies` are content-stream operator texts;
    /// `flated` compresses page 1's stream.
    pub fn pdf(page_bodies: &[&str], flated: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"%PDF-1.4\n");
        let mut offsets: Vec<usize> = Vec::new();
        let catalog = "<< /Type /Catalog /Pages 2 0 R >>";
        let kids: Vec<String> = (0..page_bodies.len())
            .map(|i| format!("{} 0 R", 4 + i * 2))
            .collect();
        let pages = format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.join(" "),
            page_bodies.len()
        );
        for (num, body) in [(1u32, catalog.to_string()), (2, pages)] {
            offsets.push(out.len());
            out.extend_from_slice(format!("{num} 0 obj\n{body}\nendobj\n").as_bytes());
        }
        for (i, text) in page_bodies.iter().enumerate() {
            let content_num = 3 + i as u32 * 2;
            let page_num = 4 + i as u32 * 2;
            let payload = if flated && i == 0 {
                zlib(text.as_bytes())
            } else {
                text.as_bytes().to_vec()
            };
            let dict = if flated && i == 0 {
                "<< /Length %N /Filter /FlateDecode >>".replace("%N", &payload.len().to_string())
            } else {
                "<< /Length %N >>".replace("%N", &payload.len().to_string())
            };
            offsets.push(out.len());
            out.extend_from_slice(format!("{content_num} 0 obj\n{dict}\nstream\n").as_bytes());
            out.extend_from_slice(&payload);
            out.extend_from_slice(b"\nendstream\nendobj\n");
            offsets.push(out.len());
            out.extend_from_slice(
                format!("{page_num} 0 obj\n<< /Type /Page /Parent 2 0 R /Contents {content_num} 0 R >>\nendobj\n")
                    .as_bytes(),
            );
        }
        out.extend_from_slice(b"trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n");
        out
    }

    /// Same as [`pdf`] but with an `/Encrypt` trailer entry.
    pub fn encrypted_pdf(page_bodies: &[&str]) -> Vec<u8> {
        let out = pdf(page_bodies, false);
        // splice an /Encrypt into the trailer dict
        let marker = b"/Size 9";
        if let Some(at) = out.windows(marker.len()).rposition(|w| w == marker) {
            let mut patched = Vec::new();
            patched.extend_from_slice(&out[..at]);
            patched.extend_from_slice(b"/Encrypt 8 0 R ");
            patched.extend_from_slice(&out[at..]);
            // and define the security-handler object
            patched.extend_from_slice(
                b"8 0 obj\n<< /Filter /Standard /V 1 /R 2 /O (x) /U (y) /P -1 >>\nendobj\n",
            );
            return patched;
        }
        out
    }

    /// One ZIP local-header block; returns (header+data bytes, crc,
    /// compressed size, uncompressed size).
    #[allow(clippy::too_many_arguments)]
    fn zip_local(
        out: &mut Vec<u8>,
        name: &str,
        data: &[u8],
        deflate_it: bool,
        encrypted_flag: bool,
    ) -> (u32, u64, u64) {
        let payload = if deflate_it {
            deflate(data)
        } else {
            data.to_vec()
        };
        let method: u16 = if deflate_it { 8 } else { 0 };
        let crc = crc32(data);
        let flags: u16 = if encrypted_flag { 1 } else { 0 };
        let offset = out.len() as u64;
        out.extend_from_slice(&[0x50, 0x4B, 0x03, 0x04]);
        out.extend_from_slice(&20u16.to_le_bytes()); // version
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0u16.to_le_bytes()); // date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&payload);
        (crc, offset, payload.len() as u64)
    }

    /// A complete ZIP container. `entries: (name, data, deflate?,
    /// encrypted?)`.
    pub fn zip(entries: &[(&str, &[u8], bool, bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        struct Central {
            name: String,
            crc: u32,
            csize: u64,
            usize_: u64,
            method: u16,
            flags: u16,
            offset: u64,
        }
        let mut centrals: Vec<Central> = Vec::new();
        for (name, data, deflate_it, encrypted) in entries {
            let (crc, offset, csize) = zip_local(&mut out, name, data, *deflate_it, *encrypted);
            centrals.push(Central {
                name: (*name).to_string(),
                crc,
                csize,
                usize_: data.len() as u64,
                method: if *deflate_it { 8 } else { 0 },
                flags: if *encrypted { 1 } else { 0 },
                offset,
            });
        }
        let cd_start = out.len() as u32;
        for c in &centrals {
            out.extend_from_slice(&[0x50, 0x4B, 0x01, 0x02]);
            out.extend_from_slice(&20u16.to_le_bytes()); // version made
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&c.flags.to_le_bytes());
            out.extend_from_slice(&c.method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&0u16.to_le_bytes()); // date
            out.extend_from_slice(&c.crc.to_le_bytes());
            out.extend_from_slice(&(c.csize as u32).to_le_bytes());
            out.extend_from_slice(&(c.usize_ as u32).to_le_bytes());
            out.extend_from_slice(&(c.name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra
            out.extend_from_slice(&0u16.to_le_bytes()); // comment
            out.extend_from_slice(&0u16.to_le_bytes()); // disk
            out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            out.extend_from_slice(&(c.offset as u32).to_le_bytes());
            out.extend_from_slice(c.name.as_bytes());
        }
        let cd_size = out.len() as u32 - cd_start;
        out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes()); // disk
        out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
        out.extend_from_slice(&(centrals.len() as u16).to_le_bytes());
        out.extend_from_slice(&(centrals.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_start.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // comment len
        out
    }

    /// One USTAR header block with a valid checksum.
    fn tar_header(name: &str, size: u64, typeflag: u8) -> Vec<u8> {
        let mut hdr = vec![0u8; 512];
        let name_bytes = name.as_bytes();
        let take = name_bytes.len().min(100);
        hdr[..take].copy_from_slice(&name_bytes[..take]);
        hdr[100..108].copy_from_slice(b"0000644\0"); // mode
        hdr[108..116].copy_from_slice(b"0000000\0"); // uid
        hdr[116..124].copy_from_slice(b"0000000\0"); // gid
        let size_field = format!("{:011o}\0", size);
        hdr[124..136].copy_from_slice(size_field.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0"); // mtime
        hdr[148..156].copy_from_slice(b"        "); // checksum placeholder
        hdr[156] = typeflag;
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u32 = hdr
            .iter()
            .enumerate()
            .map(|(i, &b)| u32::from(if (148..156).contains(&i) { b' ' } else { b }))
            .sum();
        let ck = format!("{:06o}\0 ", sum);
        hdr[148..156].copy_from_slice(ck.as_bytes());
        hdr
    }

    /// A complete tar archive. `entries: (name, data)`; names ending
    /// in `/` become directory entries.
    pub fn tar(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, data) in entries {
            let typeflag = if name.ends_with('/') { b'5' } else { b'0' };
            let size = if typeflag == b'5' {
                0
            } else {
                data.len() as u64
            };
            let (hdr_name, prefix) = if name.len() > 100 {
                // ustar prefix/split for long names
                let split = name.len() - 100;
                let (p, n) = name.split_at(split);
                let n = n.strip_prefix('/').unwrap_or(n);
                (n.to_string(), p.to_string())
            } else {
                ((*name).to_string(), String::new())
            };
            let mut hdr = tar_header(&hdr_name, size, typeflag);
            if !prefix.is_empty() {
                let pb = prefix.as_bytes();
                let take = pb.len().min(155);
                hdr[345..345 + take].copy_from_slice(&pb[..take]);
                // checksum changes — recompute
                let sum: u32 = hdr
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| u32::from(if (148..156).contains(&i) { b' ' } else { b }))
                    .sum();
                let ck = format!("{:06o}\0 ", sum);
                hdr[148..156].copy_from_slice(ck.as_bytes());
            }
            out.extend_from_slice(&hdr);
            if typeflag == b'0' {
                out.extend_from_slice(data);
                let pad = (512 - data.len() % 512) % 512;
                out.extend(std::iter::repeat_n(0u8, pad));
            }
        }
        out.extend(std::iter::repeat_n(0u8, 1024)); // end blocks
        out
    }

    /// A GNU long-name file entry followed by a short one.
    pub fn tar_with_longname(long_name: &str, data: &[u8], short: (&str, &[u8])) -> Vec<u8> {
        let mut out = Vec::new();
        let mut payload = long_name.as_bytes().to_vec();
        payload.push(0);
        let pad = (512 - payload.len() % 512) % 512;
        payload.extend(std::iter::repeat_n(0u8, pad));
        out.extend_from_slice(&tar_header("././@LongLink", payload.len() as u64, b'L'));
        out.extend_from_slice(&payload);
        out.extend_from_slice(&tar_header(
            &long_name[..100.min(long_name.len())],
            data.len() as u64,
            b'0',
        ));
        out.extend_from_slice(data);
        let dpad = (512 - data.len() % 512) % 512;
        out.extend(std::iter::repeat_n(0u8, dpad));
        out.extend_from_slice(&tar_header(short.0, short.1.len() as u64, b'0'));
        out.extend_from_slice(short.1);
        let dpad = (512 - short.1.len() % 512) % 512;
        out.extend(std::iter::repeat_n(0u8, dpad));
        out.extend(std::iter::repeat_n(0u8, 1024));
        out
    }

    // ------------------------------------------------- OOXML and SQLite

    /// An OOXML part: the XML declaration every Office part opens with.
    pub fn xml(body: &str) -> Vec<u8> {
        format!("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n{body}")
            .into_bytes()
    }

    /// A ZIP of `(part name, XML body)` pairs, every part deflated the
    /// way Office writes them.
    pub fn ooxml(parts: &[(&str, &str)]) -> Vec<u8> {
        let bodies: Vec<Vec<u8>> = parts.iter().map(|(_, body)| xml(body)).collect();
        let entries: Vec<(&str, &[u8], bool, bool)> = parts
            .iter()
            .zip(&bodies)
            .map(|((name, _), body)| (*name, body.as_slice(), true, false))
            .collect();
        zip(&entries)
    }

    /// `xl/sharedStrings.xml` from raw `<si>` inner XML.
    pub fn sst(items: &[&str]) -> String {
        let items: String = items.iter().map(|i| format!("<si>{i}</si>")).collect();
        format!(
            "<sst xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" \
             count=\"{n}\" uniqueCount=\"{n}\">{items}</sst>",
            n = items.matches("<si>").count()
        )
    }

    /// `xl/workbook.xml` from `(sheet name, relationship id)` pairs.
    pub fn workbook(sheets: &[(&str, &str)]) -> String {
        let sheets: String = sheets
            .iter()
            .enumerate()
            .map(|(i, (name, id))| {
                format!(
                    "<sheet name=\"{name}\" sheetId=\"{}\" r:id=\"{id}\"/>",
                    i + 1
                )
            })
            .collect();
        format!(
            "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" \
             xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\
             <sheets>{sheets}</sheets></workbook>"
        )
    }

    /// `xl/_rels/workbook.xml.rels` from `(id, target)` pairs.
    pub fn workbook_rels(rels: &[(&str, &str)]) -> String {
        let rels: String = rels
            .iter()
            .map(|(id, target)| {
                format!(
                    "<Relationship Id=\"{id}\" Type=\"http://schemas.openxmlformats.org/\
                     officeDocument/2006/relationships/worksheet\" Target=\"{target}\"/>"
                )
            })
            .collect();
        format!(
            "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\
             {rels}</Relationships>"
        )
    }

    /// A worksheet part from raw `<row>…</row>` XML.
    pub fn worksheet(rows: &str) -> String {
        format!(
            "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
             <sheetData>{rows}</sheetData></worksheet>"
        )
    }

    /// `word/document.xml` from raw body XML (`w:` is bound).
    pub fn document(body: &str) -> String {
        format!(
            "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">\
             <w:body>{body}<w:sectPr/></w:body></w:document>"
        )
    }

    /// A `<w:p>` holding one `<w:t>` run.
    pub fn para(text: &str) -> String {
        format!("<w:p><w:r><w:t xml:space=\"preserve\">{text}</w:t></w:r></w:p>")
    }

    /// A column value of a [`sqlite_db`] row.
    #[derive(Debug, Clone, PartialEq)]
    pub enum Val {
        Null,
        Int(i64),
        Real(f64),
        Text(String),
        Blob(Vec<u8>),
    }

    impl Val {
        pub fn text(s: &str) -> Self {
            Val::Text(s.to_string())
        }

        pub fn blob(n: usize) -> Self {
            Val::Blob(vec![0xAB; n])
        }
    }

    /// One object of a [`sqlite_db`] database: a table with its rows, or
    /// a view/index/trigger (rootpage 0, no rows).
    #[derive(Debug, Clone)]
    pub struct SqlObject {
        pub kind: &'static str,
        pub name: String,
        pub tbl_name: String,
        pub sql: String,
        pub rows: Vec<Vec<Val>>,
        /// Rows live in an index b-tree, keyed primary-key first.
        pub without_rowid: bool,
        /// Rows per leaf page; several leaves get an interior root.
        pub rows_per_page: usize,
    }

    impl SqlObject {
        pub fn table(name: &str, sql: &str, rows: Vec<Vec<Val>>) -> Self {
            Self {
                kind: "table",
                name: name.to_string(),
                tbl_name: name.to_string(),
                sql: sql.to_string(),
                rows,
                without_rowid: false,
                rows_per_page: 4,
            }
        }

        /// A view or trigger (rootpage 0, no rows).
        pub fn other(kind: &'static str, name: &str, tbl_name: &str, sql: &str) -> Self {
            Self {
                kind,
                name: name.to_string(),
                tbl_name: tbl_name.to_string(),
                sql: sql.to_string(),
                rows: Vec::new(),
                without_rowid: false,
                rows_per_page: 4,
            }
        }

        /// An index b-tree: `entries` are its records in key order (an
        /// empty `sql` is NULL: an automatic index).
        pub fn index(name: &str, tbl_name: &str, sql: &str, entries: Vec<Vec<Val>>) -> Self {
            let mut index = Self::other("index", name, tbl_name, sql);
            index.rows = entries;
            index
        }

        pub fn without_rowid(mut self) -> Self {
            self.without_rowid = true;
            self
        }

        pub fn rows_per_page(mut self, n: usize) -> Self {
            self.rows_per_page = n;
            self
        }
    }

    /// Knobs of [`sqlite_db_with`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct SqliteOpts {
        pub page_size: usize,
        /// Leaves under the `sqlite_schema` root (above 1, page 1 becomes
        /// an interior page over them).
        pub schema_leaves: usize,
        /// 1 = UTF-8, 2 = UTF-16le, 3 = UTF-16be.
        pub encoding: u32,
        pub user_version: i32,
        pub application_id: u32,
    }

    impl Default for SqliteOpts {
        fn default() -> Self {
            Self {
                page_size: 512,
                schema_leaves: 1,
                encoding: 1,
                user_version: 0,
                application_id: 0,
            }
        }
    }

    /// A valid SQLite 3 database file (512-byte pages, UTF-8, one
    /// schema leaf).
    pub fn sqlite_db(objects: &[SqlObject]) -> Vec<u8> {
        sqlite_db_with(objects, &SqliteOpts::default())
    }

    /// A valid SQLite 3 database file: page 1 carries the header and
    /// `sqlite_schema` (an interior root above `schema_leaves` or more
    /// leaves, as the row sizes demand); every table gets one leaf page
    /// per `rows_per_page` rows, an interior root above several leaves,
    /// and overflow pages for rows too long for a page. An independent
    /// encoder of everything the reader decodes.
    pub fn sqlite_db_with(objects: &[SqlObject], opts: &SqliteOpts) -> Vec<u8> {
        let ps = opts.page_size;
        let data: Vec<Vec<(i64, Vec<u8>)>> = objects
            .iter()
            .map(|o| {
                o.rows
                    .iter()
                    .enumerate()
                    .map(|(k, row)| {
                        let rowid = if o.without_rowid || o.kind == "index" {
                            0
                        } else {
                            k as i64 + 1
                        };
                        (rowid, record(row, opts.encoding))
                    })
                    .collect()
            })
            .collect();
        // The schema's page count shifts every other page number, and a
        // rootpage's width feeds back into the schema's own size: settle
        // the layout by iteration (it converges in a pass or two).
        let mut leaves = opts.schema_leaves.max(1);
        let (layouts, schema, next_page) = loop {
            // page 1 is the schema root (a leaf when it stands alone);
            // the leaves of a split schema take the pages after it
            let mut next_page = 1 + leaves as u32 + u32::from(leaves > 1);
            let layouts = layout_tables(objects, &data, ps, &mut next_page);
            let schema = schema_records(objects, &rootpages(objects, &layouts), opts.encoding);
            let chunks = pack_chunks(&schema, objects.len().div_ceil(leaves).max(1), ps - 100, ps);
            if chunks.len() <= leaves {
                break (layouts, schema, next_page);
            }
            leaves = chunks.len();
        };
        let mut file = vec![0u8; (next_page - 1) as usize * ps];
        write_header(&mut file, next_page - 1, opts);

        let chunks = pack_chunks(&schema, objects.len().div_ceil(leaves).max(1), ps - 100, ps);
        if chunks.len() > 1 {
            let cells: Vec<Vec<u8>> = chunks
                .iter()
                .take(chunks.len() - 1)
                .enumerate()
                .map(|(i, chunk)| interior_cell(2 + i as u32, chunk.last().unwrap().0))
                .collect();
            write_page(&mut file, ps, 1, 100, 5, &cells, chunks.len() as u32 + 1);
        }
        for (i, chunk) in chunks.iter().enumerate() {
            let page_no = if chunks.len() == 1 { 1 } else { 2 + i as u32 };
            let cells = payload_cells(&mut file, ps, chunk, &[], false);
            write_page(
                &mut file,
                ps,
                page_no,
                if page_no == 1 { 100 } else { 0 },
                13,
                &cells,
                0,
            );
        }

        for ((o, layout), records) in objects.iter().zip(&layouts).zip(&data) {
            if layout.leaves.is_empty() {
                continue;
            }
            // WITHOUT ROWID tables and indexes keep their records in an
            // index b-tree, one leaf here
            let index = o.without_rowid || o.kind == "index";
            let cells = payload_cells(&mut file, ps, records, &layout.overflow, index);
            if index {
                write_page(&mut file, ps, layout.leaves[0], 0, 10, &cells, 0);
                continue;
            }
            let per_page = o.rows_per_page.max(1);
            for (i, leaf) in layout.leaves.iter().enumerate() {
                let chunk = &cells[i * per_page..((i + 1) * per_page).min(cells.len())];
                write_page(&mut file, ps, *leaf, 0, 13, chunk, 0);
            }
            if let Some(root) = layout.interior {
                let cells: Vec<Vec<u8>> = layout
                    .leaves
                    .iter()
                    .zip(records.chunks(per_page))
                    .take(layout.leaves.len() - 1)
                    .map(|(leaf, chunk)| interior_cell(*leaf, chunk.last().unwrap().0))
                    .collect();
                write_page(
                    &mut file,
                    ps,
                    root,
                    0,
                    5,
                    &cells,
                    *layout.leaves.last().unwrap(),
                );
            }
        }
        file
    }

    #[derive(Debug, Default)]
    struct TablePages {
        leaves: Vec<u32>,
        interior: Option<u32>,
        overflow: Vec<u32>,
    }

    /// Page numbers for every table: overflow pages, then leaf pages
    /// (`rows_per_page` rows each), then the interior root above several
    /// leaves — all taken from `next_page` in turn.
    fn layout_tables(
        objects: &[SqlObject],
        data: &[Vec<(i64, Vec<u8>)>],
        ps: usize,
        next_page: &mut u32,
    ) -> Vec<TablePages> {
        objects
            .iter()
            .zip(data)
            .map(|(o, records)| {
                if !matches!(o.kind, "table" | "index") || records.is_empty() {
                    return TablePages::default();
                }
                let index = o.without_rowid || o.kind == "index";
                let max_local = if index { index_max_local(ps) } else { ps - 35 };
                let overflow = (0..records
                    .iter()
                    .map(|(_, r)| overflow_pages(r.len(), ps, max_local))
                    .sum::<usize>())
                    .map(|_| take_page(next_page))
                    .collect();
                let rows_per_leaf = if index {
                    usize::MAX
                } else {
                    o.rows_per_page.max(1)
                };
                let leaves: Vec<u32> = (0..records.len().div_ceil(rows_per_leaf).max(1))
                    .map(|_| take_page(next_page))
                    .collect();
                let interior = (leaves.len() > 1).then(|| take_page(next_page));
                TablePages {
                    leaves,
                    interior,
                    overflow,
                }
            })
            .collect()
    }

    /// The root page of every object (0 for views and triggers).
    fn rootpages(objects: &[SqlObject], layouts: &[TablePages]) -> Vec<i64> {
        objects
            .iter()
            .zip(layouts)
            .map(|(o, pages)| {
                if matches!(o.kind, "table" | "index") {
                    pages
                        .interior
                        .or_else(|| pages.leaves.first().copied())
                        .unwrap_or(0) as i64
                } else {
                    0
                }
            })
            .collect()
    }

    /// `sqlite_schema` rows: `(type, name, tbl_name, rootpage, sql)`.
    fn schema_records(objects: &[SqlObject], roots: &[i64], encoding: u32) -> Vec<(i64, Vec<u8>)> {
        objects
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let sql = if o.sql.is_empty() {
                    Val::Null
                } else {
                    Val::text(&o.sql)
                };
                (
                    i as i64 + 1,
                    record(
                        &[
                            Val::text(o.kind),
                            Val::text(&o.name),
                            Val::text(&o.tbl_name),
                            Val::Int(roots[i]),
                            sql,
                        ],
                        encoding,
                    ),
                )
            })
            .collect()
    }

    /// Split records into leaf-sized chunks of at most `per_chunk` rows;
    /// the first chunk has `first_capacity` bytes (page 1 carries the
    /// database header), the others `capacity`.
    fn pack_chunks(
        records: &[(i64, Vec<u8>)],
        per_chunk: usize,
        first_capacity: usize,
        capacity: usize,
    ) -> Vec<&[(i64, Vec<u8>)]> {
        let cell_len = |r: &(i64, Vec<u8>)| {
            svarint(r.1.len() as u64).len() + svarint(r.0 as u64).len() + r.1.len() + 2
        };
        let mut chunks = Vec::new();
        let (mut start, mut used, mut room) = (0, 8, first_capacity);
        for (i, r) in records.iter().enumerate() {
            let len = cell_len(r);
            if i > start && (i - start >= per_chunk || used + len > room) {
                chunks.push(&records[start..i]);
                start = i;
                used = 8;
                room = capacity;
            }
            assert!(
                used + len <= room,
                "fixture schema row too large for a page"
            );
            used += len;
        }
        chunks.push(&records[start..]);
        chunks
    }

    fn take_page(next: &mut u32) -> u32 {
        let page = *next;
        *next += 1;
        page
    }

    fn min_local(ps: usize) -> usize {
        (ps - 12) * 32 / 255 - 23
    }

    fn index_max_local(ps: usize) -> usize {
        (ps - 12) * 64 / 255 - 23
    }

    fn local_size(total: usize, ps: usize, max_local: usize) -> usize {
        if total <= max_local {
            return total;
        }
        let m = min_local(ps);
        let k = m + (total - m) % (ps - 4);
        if k <= max_local { k } else { m }
    }

    fn overflow_pages(total: usize, ps: usize, max_local: usize) -> usize {
        (total - local_size(total, ps, max_local)).div_ceil(ps - 4)
    }

    fn fits(i: i64, bytes: usize) -> bool {
        let bits = 8 * bytes - 1;
        i >= -(1i64 << bits) && i < (1i64 << bits)
    }

    /// SQLite varint encoding (the reader's decoder's counterpart).
    pub fn svarint(mut v: u64) -> Vec<u8> {
        if v >> 56 != 0 {
            let mut out: Vec<u8> = (0..8)
                .map(|i| ((v >> (8 + 7 * (7 - i))) & 0x7F) as u8 | 0x80)
                .collect();
            out.push((v & 0xFF) as u8);
            return out;
        }
        let mut digits = vec![(v & 0x7F) as u8];
        v >>= 7;
        while v != 0 {
            digits.push(((v & 0x7F) as u8) | 0x80);
            v >>= 7;
        }
        digits.reverse();
        digits
    }

    /// A record: the header of serial types, then the values.
    pub fn record(vals: &[Val], encoding: u32) -> Vec<u8> {
        let (mut types, mut body) = (Vec::new(), Vec::new());
        for v in vals {
            match v {
                Val::Null => types.push(0),
                Val::Int(0) => types.push(8),
                Val::Int(1) => types.push(9),
                Val::Int(i) => {
                    let all = i.to_be_bytes();
                    let len = [1, 2, 3, 4, 6]
                        .into_iter()
                        .find(|n| fits(*i, *n))
                        .unwrap_or(8);
                    // SQLite serial types: 1/2/3/4/6-byte ints are 1..5,
                    // an 8-byte int is 6
                    let serial = match len {
                        1 => 1,
                        2 => 2,
                        3 => 3,
                        4 => 4,
                        6 => 5,
                        _ => 6,
                    };
                    types.push(serial);
                    body.extend_from_slice(&all[8 - len..]);
                }
                Val::Real(f) => {
                    types.push(7);
                    body.extend_from_slice(&f.to_bits().to_be_bytes());
                }
                Val::Text(s) => {
                    let bytes: Vec<u8> = match encoding {
                        2 => s.encode_utf16().flat_map(u16::to_le_bytes).collect(),
                        3 => s.encode_utf16().flat_map(u16::to_be_bytes).collect(),
                        _ => s.as_bytes().to_vec(),
                    };
                    types.push(13 + 2 * bytes.len() as u64);
                    body.extend_from_slice(&bytes);
                }
                Val::Blob(b) => {
                    types.push(12 + 2 * b.len() as u64);
                    body.extend_from_slice(b);
                }
            }
        }
        let type_bytes: Vec<u8> = types.iter().flat_map(|t| svarint(*t)).collect();
        let mut header_len = type_bytes.len() + 1;
        while header_len != type_bytes.len() + svarint(header_len as u64).len() {
            header_len += 1;
        }
        let mut out = svarint(header_len as u64);
        out.extend(type_bytes);
        out.extend(body);
        out
    }

    fn write_header(file: &mut [u8], page_count: u32, opts: &SqliteOpts) {
        file[..16].copy_from_slice(b"SQLite format 3\0");
        let size = if opts.page_size == 65_536 {
            1
        } else {
            opts.page_size as u16
        };
        file[16..18].copy_from_slice(&size.to_be_bytes());
        file[18] = 1; // write version
        file[19] = 1; // read version
        file[21] = 64;
        file[22] = 32;
        file[23] = 32;
        file[24..28].copy_from_slice(&1u32.to_be_bytes()); // change counter
        file[28..32].copy_from_slice(&page_count.to_be_bytes());
        file[40..44].copy_from_slice(&7u32.to_be_bytes()); // schema cookie
        file[44..48].copy_from_slice(&4u32.to_be_bytes()); // schema format
        file[56..60].copy_from_slice(&opts.encoding.to_be_bytes());
        file[60..64].copy_from_slice(&opts.user_version.to_be_bytes());
        file[68..72].copy_from_slice(&opts.application_id.to_be_bytes());
        file[92..96].copy_from_slice(&1u32.to_be_bytes()); // version-valid-for
        file[96..100].copy_from_slice(&3_037_002u32.to_be_bytes());
    }

    /// Write a b-tree page: header at `base` (100 on page 1), the cell
    /// pointer array, and the cells packed from the end of the page.
    #[allow(clippy::too_many_arguments)]
    fn write_page(
        file: &mut [u8],
        ps: usize,
        page_no: u32,
        base: usize,
        kind: u8,
        cells: &[Vec<u8>],
        right: u32,
    ) {
        let page = &mut file[(page_no as usize - 1) * ps..page_no as usize * ps];
        let mut content_end = ps;
        let mut ptrs = Vec::with_capacity(cells.len());
        for cell in cells {
            content_end -= cell.len();
            page[content_end..content_end + cell.len()].copy_from_slice(cell);
            ptrs.push(content_end as u16);
        }
        let header_len = if right != 0 { 12 } else { 8 };
        assert!(
            content_end >= base + header_len + 2 * cells.len(),
            "fixture page overflows"
        );
        page[base] = kind;
        page[base + 3..base + 5].copy_from_slice(&(cells.len() as u16).to_be_bytes());
        let content_start = if content_end == 65_536 {
            0
        } else {
            content_end as u16
        };
        page[base + 5..base + 7].copy_from_slice(&content_start.to_be_bytes());
        if right != 0 {
            page[base + 8..base + 12].copy_from_slice(&right.to_be_bytes());
        }
        for (i, ptr) in ptrs.iter().enumerate() {
            let at = base + header_len + 2 * i;
            page[at..at + 2].copy_from_slice(&ptr.to_be_bytes());
        }
    }

    fn interior_cell(child: u32, key: i64) -> Vec<u8> {
        let mut cell = child.to_be_bytes().to_vec();
        cell.extend(svarint(key as u64));
        cell
    }

    /// Cells for `(rowid, record)` payloads — `varint P, [varint rowid,]
    /// local bytes, [first overflow page]` — spilling long payloads onto
    /// the table's overflow pages (a chain of `ps - 4` byte links).
    fn payload_cells(
        file: &mut [u8],
        ps: usize,
        records: &[(i64, Vec<u8>)],
        overflow: &[u32],
        index: bool,
    ) -> Vec<Vec<u8>> {
        let max_local = if index { index_max_local(ps) } else { ps - 35 };
        let mut next_overflow = overflow.iter().copied();
        let mut cells = Vec::with_capacity(records.len());
        for (rowid, payload) in records {
            let mut cell = svarint(payload.len() as u64);
            if !index {
                cell.extend(svarint(*rowid as u64));
            }
            let local = local_size(payload.len(), ps, max_local);
            cell.extend_from_slice(&payload[..local]);
            if local < payload.len() {
                let chunks: Vec<&[u8]> = payload[local..].chunks(ps - 4).collect();
                let chain: Vec<u32> = chunks
                    .iter()
                    .map(|_| next_overflow.next().expect("overflow pages"))
                    .collect();
                for (i, chunk) in chunks.iter().enumerate() {
                    let page = &mut file[(chain[i] as usize - 1) * ps..chain[i] as usize * ps];
                    let next = chain.get(i + 1).copied().unwrap_or(0);
                    page[..4].copy_from_slice(&next.to_be_bytes());
                    page[4..4 + chunk.len()].copy_from_slice(chunk);
                }
                cell.extend_from_slice(&chain[0].to_be_bytes());
            }
            cells.push(cell);
        }
        cells
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::fixtures::*;
    use super::*;

    // ------------------------------------------------------ detection

    #[test]
    fn classify_detects_formats_by_magic() {
        assert_eq!(classify(b"%PDF-1.7 junk"), Kind::Pdf);
        assert_eq!(classify(b"PK\x03\x04rest"), Kind::Zip);
        assert_eq!(classify(b"PK\x05\x06empty-zip"), Kind::Zip);
        assert_eq!(classify(&[0x1f, 0x8b, 0x08, 0x00]), Kind::Gzip);
        let mut tar_head = vec![0u8; 262];
        tar_head[257..262].copy_from_slice(b"ustar");
        assert_eq!(classify(&tar_head), Kind::Tar);
        assert_eq!(classify(b"plain text file, nothing rich"), Kind::Other);
        assert_eq!(classify(b""), Kind::Other);
    }

    #[test]
    fn crc32_matches_the_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    // ------------------------------------------------------------ PDF

    #[test]
    fn pdf_pages_extract_in_order_through_compressed_and_plain_streams() {
        let bytes = pdf(
            &[
                "BT /F1 12 Tf 72 720 Td (First page) Tj 0 -14 Td (line two) Tj ET",
                "BT /F1 12 Tf 72 720 Td (Second \\(page\\)) Tj T* (last line) Tj ET",
            ],
            true,
        );
        let text = pdf_text(&bytes).unwrap();
        // page order preserved, pages split by form feed
        let pages: Vec<&str> = text.split('\u{c}').collect();
        assert_eq!(pages.len(), 2, "{text:?}");
        assert!(pages[0].contains("First page"), "{text:?}");
        assert!(pages[0].contains("line two"));
        assert!(
            pages[1].contains("Second (page)"),
            "escape decoded: {text:?}"
        );
        assert!(pages[1].contains("last line"));
        assert!(!text.contains("Tj"), "operators must not leak: {text:?}");
    }

    #[test]
    fn pdf_tj_arrays_and_hex_strings_extract() {
        let content = "[(Ker)(ned) -120 (array)] TJ [(<48656c6c6f>) ...] TJ"
            .replace("(<48656c6c6f>) ...", "<48656c6c6f> Tj");
        let text = content_stream_text(content.as_bytes(), None);
        assert!(text.contains("Kernedarray"), "{text:?}");
        assert!(text.contains("Hello"), "{text:?}");
    }

    #[test]
    fn pdf_utf16_and_octal_strings_decode() {
        // UTF-16BE hex string: "Hi"
        let text = content_stream_text(b"<FEFF00480069> Tj", None);
        assert_eq!(text, "Hi");
        // octal escape \101 = 'A'
        let text = content_stream_text(b"(\\101\\102) Tj", None);
        assert_eq!(text, "AB");
    }

    #[test]
    fn pdf_positioning_operators_break_lines() {
        // Td with non-zero y moves a line; Td 0 0 does not
        let text = content_stream_text(b"BT (a) Tj 0 -12 Td (b) Tj 0 0 Td (c) Tj ET", None);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "{text:?}");
        assert_eq!(lines[0], "a", "{text:?}");
        assert!(lines[1].contains('b') && lines[1].contains('c'), "{text:?}");
    }

    #[test]
    fn encrypted_pdf_is_refused_with_a_clear_error() {
        let bytes = encrypted_pdf(&["BT (secret) Tj ET"]);
        let err = pdf_text(&bytes).unwrap_err();
        assert!(err.contains("encrypted"), "{err}");
    }

    #[test]
    fn corrupt_pdf_errors_clearly() {
        // header but garbage objects
        let err = pdf_text(b"%PDF-1.4\nthis is not pdf at all\n%%EOF\n").unwrap_err();
        assert!(err.contains("no extractable text"), "{err}");
        // broken FlateDecode payload
        let mut bytes = pdf(&["BT (x) Tj ET"], true);
        // flip bytes inside the compressed stream (find "stream\n")
        let at = find(&bytes, b"stream\n").unwrap() + 7;
        bytes[at] ^= 0xFF;
        let err = pdf_text(&bytes).unwrap_err();
        assert!(
            err.contains("corrupt") || err.contains("FlateDecode") || err.contains("cap"),
            "{err}"
        );
    }

    #[test]
    fn pdf_text_is_not_a_pdf_error() {
        let err = pdf_text(b"PK\x03\x04not-a-pdf").unwrap_err();
        assert!(err.contains("not a PDF"), "{err}");
    }

    // ------------------------------------------------------------ ZIP

    fn open_zip(bytes: &[u8]) -> (ZipDir, std::fs::File) {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "ka-readers-zip-{}-{}.zip",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes).unwrap();
        let mut file = std::fs::File::open(&path).unwrap();
        let dir = ZipDir::open(&mut file).unwrap();
        std::fs::remove_file(&path).ok();
        (dir, file)
    }

    #[test]
    fn zip_listing_and_member_reads_store_and_deflate() {
        let bytes = zip(&[
            ("src/", b"", false, false),
            ("src/main.rs", b"fn main() {}\n", true, false),
            ("notes.txt", b"plain stored\n", false, false),
        ]);
        let (dir, mut file) = open_zip(&bytes);
        let listing = dir.listing();
        assert!(listing.contains("(3 entries)"), "{listing}");
        assert!(listing.contains("src/"));
        assert!(listing.contains("src/main.rs ("), "{listing}");

        let deflated = dir.read(&mut file, "src/main.rs", 1 << 20).unwrap();
        assert_eq!(deflated, b"fn main() {}\n");
        let stored = dir.read(&mut file, "notes.txt", 1 << 20).unwrap();
        assert_eq!(stored, b"plain stored\n");

        let err = dir.read(&mut file, "missing.rs", 1 << 20).unwrap_err();
        assert!(err.contains("not found"), "{err}");
        let err = dir.read(&mut file, "src/", 1 << 20).unwrap_err();
        assert!(err.contains("directory"), "{err}");
    }

    #[test]
    fn zip_corrupt_member_crc_fails_the_read() {
        let mut bytes = zip(&[("a.txt", b"hello world\n", true, false)]);
        // flip a byte inside the compressed payload (after local header)
        let at = find(&bytes, b"a.txt").unwrap() + 5 + 6;
        bytes[at] ^= 0xFF;
        let (dir, mut file) = open_zip(&bytes);
        let err = dir.read(&mut file, "a.txt", 1 << 20).unwrap_err();
        assert!(
            err.contains("corrupt") || err.contains("crc") || err.contains("size"),
            "{err}"
        );
    }

    #[test]
    fn zip_encrypted_and_unsupported_method_entries_error() {
        let bytes = zip(&[("secret.txt", b"locked", true, true)]);
        let (dir, mut file) = open_zip(&bytes);
        let err = dir.read(&mut file, "secret.txt", 1 << 20).unwrap_err();
        assert!(err.contains("encrypted"), "{err}");
    }

    // ------------------------------------------------------------ tar

    #[test]
    fn tar_lists_and_extracts_members() {
        let bytes = tar(&[("dir/", b""), ("dir/file.txt", b"contents here")]);
        let entries = tar_entries(&bytes).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].is_dir);
        assert_eq!(entries[0].name, "dir/");
        let file = &entries[1];
        assert_eq!(file.name, "dir/file.txt");
        assert_eq!(
            tar_entry_data(&bytes, file, 1 << 20).unwrap(),
            b"contents here"
        );
        let listing = tar_listing(&entries);
        assert!(listing.contains("dir/file.txt"), "{listing}");
    }

    #[test]
    fn tar_long_names_resolve() {
        let long = format!("deep/{}.txt", "x".repeat(120));
        let bytes = tar_with_longname(&long, b"payload", ("s.txt", b"s"));
        let entries = tar_entries(&bytes).unwrap();
        assert_eq!(entries.len(), 2, "{entries:?}");
        assert_eq!(entries[0].name, long, "GNU longname must win");
        assert_eq!(entries[1].name, "s.txt");
    }

    #[test]
    fn tar_checksum_corruption_is_detected() {
        let mut bytes = tar(&[("a.txt", b"payload")]);
        let at = find(&bytes, b"payload").unwrap() - 20;
        bytes[at] ^= 0xFF;
        let err = tar_entries(&bytes).unwrap_err();
        assert!(err.contains("corrupt"), "{err}");
    }

    #[test]
    fn tar_gz_roundtrips_through_gunzip() {
        let inner = tar(&[("t/g.txt", b"gzip-wrapped")]);
        let gz = gzip(&inner);
        assert_eq!(classify(&gz), Kind::Gzip);
        let unzipped = gunzip(&gz, 1 << 20).unwrap();
        let entries = tar_entries(&unzipped).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(
            tar_entry_data(&unzipped, &entries[0], 1 << 20).unwrap(),
            b"gzip-wrapped"
        );
    }

    #[test]
    fn gunzip_caps_decompression() {
        let big = vec![0u8; 2 * 1024 * 1024];
        let gz = gzip(&big);
        let err = gunzip(&gz, 1024).unwrap_err();
        assert!(err.contains("cap"), "{err}");
    }

    #[test]
    fn pdf_object_stream_is_inflated_and_pages_resolve() {
        let body1 = b"<< /Type /Catalog /Pages 2 0 R >>";
        let body2 = b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>";
        let header = format!("1 0 2 {} ", body1.len());
        let first = header.len();
        let mut payload = header.into_bytes();
        payload.extend_from_slice(body1);
        payload.extend_from_slice(body2);
        let compressed = zlib(&payload);
        let content = b"BT (hello objstm) Tj ET";
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.5\n");
        pdf.extend_from_slice(
            format!(
                "10 0 obj\n<< /Type /ObjStm /N 2 /First {first} /Length {} /Filter /FlateDecode >>\nstream\n",
                compressed.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(
            format!(
                "3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n4 0 obj\n<< /Length {} >>\nstream\n",
                content.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(content);
        pdf.extend_from_slice(b"\nendstream\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n");
        let text = pdf_text(&pdf).unwrap();
        assert!(text.contains("hello objstm"), "{text}");
    }

    /// `/N` of an `/ObjStm` is attacker-controlled: a crafted PDF read
    /// through the read-tier `read` hand (no permission ask) must never
    /// size an allocation from it — `Vec::with_capacity` panicked with
    /// `capacity overflow`, which aborts the whole process under the
    /// release profile's `panic = "abort"`.
    #[test]
    fn pdf_object_stream_with_absurd_n_never_aborts() {
        let mut pdf = Vec::new();
        pdf.extend_from_slice(
            b"%PDF-1.4\n\
              10 0 obj\n<< /Type /ObjStm /N 10000000000000000000 /First 0 /Length 0 >>\nstream\n\nendstream\nendobj\n\
              trailer\n<< /Root 1 0 R >>\n%%EOF\n",
        );
        // the contract is "no panic": a PDF without text is a clean error
        let err = pdf_text(&pdf).expect_err("a PDF without text is a clean error, never a panic");
        assert!(err.contains("no extractable text"), "{err}");
        // the same through the honest-token path: a huge `/N` with a
        // two-entry header yields exactly those two objects
        let mut out = Vec::new();
        parse_object_stream(
            b"1 0 2 6 (a) (b)",
            "/N 10000000000000000000 /First 7",
            &mut out,
        );
        let nums: Vec<u32> = out.iter().map(|o| o.num).collect();
        assert_eq!(nums, vec![1, 2]);
    }

    #[test]
    fn pdf_tounicode_cmap_decodes_hex_glyph_codes() {
        let content = b"BT <00480069> Tj ET";
        let cmap = "\
/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
1 begincodespacerange
<00> <FF>
endcodespacerange
2 beginbfchar
<0048> <0048>
<0069> <0069>
endbfchar
endcmap
";
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        pdf.extend_from_slice(
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        );
        pdf.extend_from_slice(
            format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes(),
        );
        pdf.extend_from_slice(content);
        pdf.extend_from_slice(b"\nendstream\nendobj\n");
        pdf.extend_from_slice(
            b"5 0 obj\n<< /Type /Font /Subtype /Type0 /ToUnicode 6 0 R >>\nendobj\n",
        );
        pdf.extend_from_slice(
            format!("6 0 obj\n<< /Length {} >>\nstream\n", cmap.len()).as_bytes(),
        );
        pdf.extend_from_slice(cmap.as_bytes());
        pdf.extend_from_slice(b"\nendstream\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF\n");
        let text = pdf_text(&pdf).unwrap();
        assert_eq!(text.trim(), "Hi", "{text}");
    }

    // ---------------------------------------------- XML (WP-15)

    fn xml_text_of(fragment: &[u8], local: &str) -> String {
        let mut text = String::new();
        collect_run_text(
            first_child(fragment, local).unwrap().unwrap().inner,
            &mut text,
        )
        .unwrap();
        text
    }

    #[test]
    fn xml_entities_cdata_comments_and_namespaces_decode() {
        let doc = br#"<?xml version="1.0"?><!-- c --><w:document xmlns:w="u"><w:body><w:p w:rsidR='x'><w:r><w:t a="1">A &amp; B &lt;c&gt; &quot;d&quot; &apos;e&apos; &#65;&#x42;</w:t></w:r><w:tab/><w:t><![CDATA[<raw&>]]></w:t></w:p><x:c r="B3" t='s'/></w:body></w:document>"#;
        let body = first_child(doc, "body").unwrap().unwrap();
        assert_eq!(
            xml_text_of(body.inner, "p"),
            "A & B <c> \"d\" 'e' AB\t<raw&>"
        );
        let cell = first_child(body.inner, "c").unwrap().unwrap();
        assert_eq!(
            (cell.name, cell.local(), cell.attr("r"), cell.attr("t")),
            ("x:c", "c", Some("B3"), Some("s"))
        );
        // an attribute before its name in document order is found either way
        assert_eq!(xml_attr(br#" t="s" r="A1""#, "r"), Some("A1"));
        assert_eq!(xml_attr(br#" r:id="rId1""#, "id"), Some("rId1"));
        assert_eq!(xml_attr(br#" r:id="rId1""#, "d"), None);
        assert_eq!(xml_attr(br#" x=1 y="2""#, "x"), None);
    }

    #[test]
    fn xml_unknown_or_invalid_references_stay_legible() {
        let mut out = String::new();
        push_unescaped(
            &mut out,
            "&nbsp; &amp; &#x110000; &#0; &#; a&b; &#x1F600; &lt",
        );
        assert_eq!(out, "&nbsp; & \u{FFFD} \u{FFFD} \u{FFFD} a&b; 😀 &lt");
        // invalid UTF-8 in a text run decodes lossily instead of failing
        let mut lossy = String::new();
        push_xml_text(&mut lossy, b"ok\xff");
        assert_eq!(lossy, "ok\u{FFFD}");
        // unterminated markup never panics
        let mut text = String::new();
        leaf_text(b"abc<!-- no end", &mut text);
        assert_eq!(text, "abc");
        leaf_text(b"<![CDATA[open", &mut text);
        assert_eq!(text, "abcopen");
    }

    #[test]
    fn xml_malformed_markup_is_an_error_not_a_panic() {
        assert!(first_child(b"<a><b><c></b></a>", "b").unwrap().is_some());
        let err = first_child(b"<a><b><c></b></a>", "c").unwrap_err();
        assert!(err.contains("unclosed <c>"), "{err}");
        let err = first_child(b"<a><b attr='x>", "b").unwrap_err();
        assert!(err.contains("unterminated"), "{err}");
        // a stray end tag at this level is stepped over
        let root = first_child(b"</><w:body><w:t>x</w:t></w:body>", "body")
            .unwrap()
            .unwrap();
        assert!(root.inner.starts_with(b"<w:t>"));
        // self-closing and nested same-name elements keep their extents
        let outer = first_child(b"<a><a><t>x</t></a><t>y</t></a>", "a")
            .unwrap()
            .unwrap();
        assert_eq!(outer.inner, b"<a><t>x</t></a><t>y</t>");
        let inner = first_child(outer.inner, "a").unwrap().unwrap();
        assert_eq!(inner.inner, b"<t>x</t>");
        let empty = first_child(b"<w:p><w:tab/></w:p>", "p").unwrap().unwrap();
        assert!(
            first_child(empty.inner, "tab")
                .unwrap()
                .unwrap()
                .inner
                .is_empty()
        );
        assert!(
            first_child(b"<w:p/>", "p")
                .unwrap()
                .unwrap()
                .inner
                .is_empty()
        );
    }

    #[test]
    fn column_references_and_letters_roundtrip() {
        assert_eq!(parse_cell_ref("A1"), Some((0, 0)));
        assert_eq!(parse_cell_ref("B3"), Some((1, 2)));
        assert_eq!(parse_cell_ref("AA27"), Some((26, 26)));
        assert_eq!(parse_cell_ref("XFD1048576"), Some((16383, 1_048_575)));
        assert_eq!(parse_cell_ref("A0"), None);
        assert_eq!(parse_cell_ref("1"), None);
        assert_eq!(parse_cell_ref("ZZZZZZZZZZZ9"), Some((u32::MAX, 8)));
        assert_eq!(column_letters(0), "A");
        assert_eq!(column_letters(25), "Z");
        assert_eq!(column_letters(26), "AA");
        assert_eq!(column_letters(27), "AB");
        assert_eq!(column_letters(701), "ZZ");
        assert_eq!(column_letters(702), "AAA");
        assert_eq!(column_letters(16383), "XFD");
        let mut names = ["sheet10.xml", "sheet2.xml", "sheet1.xml", "s.xml"];
        names.sort_by(|a, b| digit_aware_cmp(a, b));
        assert_eq!(names, ["s.xml", "sheet1.xml", "sheet2.xml", "sheet10.xml"]);
    }

    // --------------------------------------------- XLSX (WP-15)

    fn sample_xlsx() -> Vec<u8> {
        let shared = sst(&[
            "<t>Name</t>",
            "<t>Age</t>",
            "<r><rPr><b/></rPr><t>Alice</t></r><r><t xml:space=\"preserve\"> &amp; Bob</t></r><rPh sb=\"0\" eb=\"4\"><t>phonetic</t></rPh>",
            "<t xml:space=\"preserve\"> padded </t>",
        ]);
        let data = worksheet(
            "<row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c></row>\
             <row r=\"2\"><c r=\"A2\" t=\"s\"><v>2</v></c><c r=\"B2\"><v>30</v></c><c r=\"D2\" t=\"inlineStr\"><is><t>In &lt;line&gt;</t></is></c></row>\
             <row r=\"3\"><c r=\"A3\" t=\"s\"><v>3</v></c><c r=\"B3\"><v>4.5</v></c></row>",
        );
        let numbers = worksheet(
            "<row r=\"1\"><c r=\"A1\"><v>1</v></c><c r=\"B1\"><f>A1*2</f><v>2</v></c><c r=\"C1\"><f>A1+1</f></c>\
             <c r=\"D1\" t=\"b\"><v>1</v></c><c r=\"E1\" t=\"e\"><v>#DIV/0!</v></c>\
             <c r=\"F1\" t=\"str\"><f>\"a\"&amp;\"b\"</f><v>a&amp;b</v></c><c r=\"G1\"><f>A1</f><v></v></c>\
             <c r=\"H1\"><v>2.5E-3</v></c><c r=\"I1\" t=\"b\"><v>0</v></c><c r=\"J1\" t=\"s\"><v>99</v></c>\
             <c r=\"K1\" t=\"inlineStr\"><is><t>  </t></is></c></row>",
        );
        ooxml(&[
            (
                "[Content_Types].xml",
                "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"/>",
            ),
            (
                "xl/workbook.xml",
                &workbook(&[
                    ("Data &amp; More", "rId2"),
                    ("Numbers", "rId1"),
                    ("Empty", "rId3"),
                ]),
            ),
            (
                "xl/_rels/workbook.xml.rels",
                &workbook_rels(&[
                    ("rId1", "/xl/worksheets/sheet2.xml"),
                    ("rId2", "worksheets/sheet1.xml"),
                    ("rId3", "worksheets/sheet3.xml"),
                ]),
            ),
            ("xl/sharedStrings.xml", &shared),
            ("xl/worksheets/sheet1.xml", &data),
            ("xl/worksheets/sheet2.xml", &numbers),
            ("xl/worksheets/sheet3.xml", &worksheet("")),
        ])
    }

    #[test]
    fn xlsx_sheets_render_in_workbook_order_with_every_cell_type() {
        let (dir, mut file) = open_zip(&sample_xlsx());
        let text = xlsx_text(&dir, &mut file).unwrap();
        let expected = "\
# Workbook (3 sheets)

## Sheet: Data & More (3 rows × 4 cols)
| Name | Age |  |  |
| --- | --- | --- | --- |
| Alice & Bob | 30 |  | In <line> |
|  padded  | 4.5 |  |  |

## Sheet: Numbers (1 rows × 11 cols)
| A | B | C | D | E | F | G | H | I | J | K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | =A1+1 | TRUE | #DIV/0! | a&b | =A1 | 2.5E-3 | FALSE |  |    |

## Sheet: Empty (0 rows × 0 cols)
(empty sheet)

";
        assert_eq!(text, expected);
    }

    #[test]
    fn xlsx_cells_without_references_follow_the_previous_one() {
        let bytes = ooxml(&[
            ("xl/workbook.xml", &workbook(&[("S", "rId1")])),
            (
                "xl/_rels/workbook.xml.rels",
                &workbook_rels(&[("rId1", "worksheets/sheet1.xml")]),
            ),
            (
                "xl/worksheets/sheet1.xml",
                &worksheet(
                    "<row><c><v>1</v></c><c><v>2</v></c><c><v>3</v></c></row><row><c><v>4</v></c></row>",
                ),
            ),
        ]);
        let (dir, mut file) = open_zip(&bytes);
        let text = xlsx_text(&dir, &mut file).unwrap();
        assert!(text.contains("## Sheet: S (2 rows × 3 cols)"), "{text}");
        assert!(
            text.contains("| 1 | 2 | 3 |\n| --- | --- | --- |\n| 4 |  |  |\n"),
            "{text}"
        );
    }

    #[test]
    fn xlsx_single_row_sheet_gets_letter_headers() {
        let bytes = ooxml(&[(
            "xl/worksheets/sheet1.xml",
            &worksheet("<row r=\"7\"><c r=\"C7\"><v>9</v></c></row>"),
        )]);
        let (dir, mut file) = open_zip(&bytes);
        let text = xlsx_text(&dir, &mut file).unwrap();
        assert!(
            text.contains(
                "# Workbook (1 sheets; worksheet parts listed by name — no workbook part)\n\n"
            ),
            "{text}"
        );
        assert!(
            text.contains("| A | B | C |\n| --- | --- | --- |\n|  |  | 9 |\n"),
            "{text}"
        );
    }

    #[test]
    fn xlsx_without_rels_falls_back_to_sorted_worksheet_parts() {
        let bytes = ooxml(&[
            (
                "xl/workbook.xml",
                &workbook(&[("Q1", "rId1"), ("Q2", "rId2"), ("Q3", "rId3")]),
            ),
            (
                "xl/worksheets/sheet10.xml",
                &worksheet("<row><c r=\"A1\" t=\"inlineStr\"><is><t>ten</t></is></c></row>"),
            ),
            (
                "xl/worksheets/sheet2.xml",
                &worksheet("<row><c r=\"A1\" t=\"inlineStr\"><is><t>two</t></is></c></row>"),
            ),
            ("xl/worksheets/sheet1.xml", &worksheet("")),
        ]);
        let (dir, mut file) = open_zip(&bytes);
        let text = xlsx_text(&dir, &mut file).unwrap();
        let one = text.find("## Sheet: sheet1 ").unwrap();
        let two = text.find("## Sheet: sheet2 ").unwrap();
        let ten = text.find("## Sheet: sheet10 ").unwrap();
        assert!(one < two && two < ten, "{text}");
        assert!(text.contains("| ten |\n"), "{text}");
        assert!(
            text.contains("worksheet parts listed by name — sheet relationships unresolved"),
            "{text}"
        );
    }

    #[test]
    fn xlsx_sheets_cap_at_500_rows_and_50_columns_with_a_notice() {
        let mut rows = String::new();
        for r in 1..=600 {
            rows.push_str(&format!("<row r=\"{r}\">"));
            for c in 0..60u32 {
                rows.push_str(&format!(
                    "<c r=\"{}{r}\"><v>{}</v></c>",
                    column_letters(c),
                    r * 1000 + c
                ));
            }
            rows.push_str("</row>");
        }
        let bytes = zip(&[(
            "xl/worksheets/sheet1.xml",
            xml(&worksheet(&rows)).as_slice(),
            true,
            false,
        )]);
        let (dir, mut file) = open_zip(&bytes);
        let text = xlsx_text(&dir, &mut file).unwrap();
        assert!(
            text.contains("## Sheet: sheet1 (600 rows × 60 cols)"),
            "{text}"
        );
        assert!(text.contains("| 1000 | 1001 |"), "{text}");
        assert!(
            !text.contains("| 501000 |"),
            "row 501 is not rendered: {text}"
        );
        assert!(
            text.ends_with("... (truncated, 100 more rows)\n... (truncated, 10 more columns)\n\n"),
            "{text}"
        );
    }

    #[test]
    fn xlsx_zip_bomb_is_capped_by_the_shared_budget() {
        let big = "x".repeat(7 * 1024 * 1024);
        let bytes = zip(&[
            (
                "xl/workbook.xml",
                xml(&workbook(&[("A", "rId1"), ("B", "rId2"), ("C", "rId3")])).as_slice(),
                true,
                false,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                xml(&workbook_rels(&[
                    ("rId1", "worksheets/sheet1.xml"),
                    ("rId2", "worksheets/sheet2.xml"),
                    ("rId3", "worksheets/sheet3.xml"),
                ]))
                .as_slice(),
                true,
                false,
            ),
            ("xl/worksheets/sheet1.xml", big.as_bytes(), true, false),
            ("xl/worksheets/sheet2.xml", big.as_bytes(), true, false),
            ("xl/worksheets/sheet3.xml", big.as_bytes(), true, false),
        ]);
        let (dir, mut file) = open_zip(&bytes);
        let err = xlsx_text(&dir, &mut file).unwrap_err();
        assert!(err.contains("16 MB budget"), "{err}");
        // a single part over the per-part cap is named as such
        let huge = "y".repeat(9 * 1024 * 1024);
        let bytes = zip(&[
            (
                "xl/workbook.xml",
                xml(&workbook(&[("S", "rId1")])).as_slice(),
                true,
                false,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                xml(&workbook_rels(&[("rId1", "worksheets/sheet1.xml")])).as_slice(),
                true,
                false,
            ),
            ("xl/worksheets/sheet1.xml", huge.as_bytes(), true, false),
        ]);
        let (dir, mut file) = open_zip(&bytes);
        let err = xlsx_text(&dir, &mut file).unwrap_err();
        assert!(err.contains("8 MB part cap"), "{err}");
    }

    #[test]
    fn xlsx_part_malformed_xml_is_an_error() {
        let bytes = ooxml(&[(
            "xl/worksheets/sheet1.xml",
            "<worksheet><sheetData><row><c r=\"A1\"><v>",
        )]);
        let (dir, mut file) = open_zip(&bytes);
        let err = xlsx_text(&dir, &mut file).unwrap_err();
        assert!(err.contains("malformed XML"), "{err}");
    }

    // --------------------------------------------- DOCX (WP-15)

    fn sample_docx() -> Vec<u8> {
        let body = "\
<w:p><w:pPr><w:pStyle w:val=\"Title\"/></w:pPr><w:r><w:t>Quarterly &amp; Annual Report</w:t></w:r></w:p>\
<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr><w:r><w:t>Summary</w:t></w:r></w:p>\
<w:p><w:pPr><w:pStyle w:val=\"Überschrift2\"/></w:pPr><w:r><w:t>Localized heading</w:t></w:r></w:p>\
<w:p><w:pPr><w:outlineLvl w:val=\"2\"/></w:pPr><w:r><w:t>Outline heading</w:t></w:r></w:p>\
<w:p><w:r><w:t>First</w:t></w:r><w:r><w:tab/><w:t>tabbed</w:t><w:br/><w:t>next line</w:t></w:r><w:r><w:delText>dropped</w:delText></w:r><w:r><w:instrText> PAGE </w:instrText></w:r></w:p>\
<w:p/><w:p><w:r><w:t>   </w:t></w:r></w:p>\
<w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/></w:numPr></w:pPr><w:r><w:t>bullet one</w:t></w:r></w:p>\
<w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/></w:numPr></w:pPr><w:r><w:t>nested</w:t></w:r></w:p>\
<w:p><w:r><w:t>See</w:t></w:r><w:r><w:footnoteReference w:id=\"2\"/></w:r><w:r><w:t>note</w:t></w:r></w:p>\
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Region</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Sales | pipe</w:t></w:r></w:p></w:tc></w:tr>\
<w:tr><w:tc><w:p><w:r><w:t>North</w:t></w:r></w:p><w:p><w:r><w:t>second para</w:t></w:r></w:p></w:tc>\
<w:tc><w:tcPr><w:gridSpan w:val=\"2\"/></w:tcPr><w:p><w:r><w:t>1,000</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
<w:sdt><w:sdtPr/><w:sdtContent><w:p><w:r><w:t>Inside a content control</w:t></w:r></w:p></w:sdtContent></w:sdt>\
<w:p><w:r><mc:AlternateContent xmlns:mc=\"u\"><mc:Choice><w:drawing><a:p xmlns:a=\"v\"><a:r><a:t>Text box once</a:t></a:r></a:p></w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent><w:p><w:r><w:t>Text box once</w:t></w:r></w:p></w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r></w:p>";
        let styles = "<w:styles xmlns:w=\"u\"><w:style w:type=\"paragraph\" w:styleId=\"Überschrift2\"><w:name w:val=\"heading 2\"/></w:style><w:style w:type=\"character\" w:styleId=\"Heading1Char\"><w:name w:val=\"Heading 1 Char\"/></w:style></w:styles>";
        let footnotes = "<w:footnotes xmlns:w=\"u\">\
<w:footnote w:type=\"separator\" w:id=\"-1\"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>\
<w:footnote w:type=\"continuationSeparator\" w:id=\"0\"><w:p><w:r><w:continuationSeparator/></w:r></w:p></w:footnote>\
<w:footnote w:id=\"2\"><w:p><w:r><w:t>The note &lt;text&gt;</w:t></w:r></w:p><w:p><w:r><w:t>second paragraph</w:t></w:r></w:p></w:footnote></w:footnotes>";
        let endnotes = "<w:endnotes xmlns:w=\"u\"><w:endnote w:type=\"separator\" w:id=\"-1\"><w:p/></w:endnote><w:endnote w:id=\"1\"><w:p><w:r><w:t>End note</w:t></w:r></w:p></w:endnote></w:endnotes>";
        ooxml(&[
            ("word/document.xml", &document(body)),
            ("word/styles.xml", styles),
            ("word/footnotes.xml", footnotes),
            ("word/endnotes.xml", endnotes),
        ])
    }

    #[test]
    fn docx_renders_headings_lists_tables_and_notes() {
        let (dir, mut file) = open_zip(&sample_docx());
        let text = docx_text(&dir, &mut file).unwrap();
        let expected = "\
# Quarterly & Annual Report

# Summary

## Localized heading

### Outline heading

First\ttabbed
next line

- bullet one
  - nested

See[^2]note

| Region | Sales \\| pipe |  |
| --- | --- | --- |
| North second para | 1,000 |  |

Inside a content control

Text box once

## Footnotes

[^2]: The note <text> second paragraph

## Endnotes

[^1]: End note
";
        assert_eq!(text, expected);
    }

    #[test]
    fn docx_tables_pad_short_rows_and_skip_notes_that_are_only_separators() {
        let body = "\
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr>\
<w:tr><w:tc><w:p><w:r><w:t>c</w:t></w:r></w:p></w:tc></w:tr></w:tbl>\
<w:tbl><w:tr><w:tc><w:tbl><w:tr><w:tc><w:p><w:r><w:t>nested</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:tc></w:tr></w:tbl>";
        let notes = "<w:footnotes xmlns:w=\"u\"><w:footnote w:type=\"separator\" w:id=\"-1\"><w:p><w:r><w:separator/></w:r></w:p></w:footnote></w:footnotes>";
        let bytes = ooxml(&[
            ("word/document.xml", &document(body)),
            ("word/footnotes.xml", notes),
        ]);
        let (dir, mut file) = open_zip(&bytes);
        let text = docx_text(&dir, &mut file).unwrap();
        assert_eq!(
            text,
            "| a | b |\n| --- | --- |\n| c |  |\n\n| nested |\n| --- |\n"
        );
    }

    #[test]
    fn docx_without_a_document_part_is_an_error() {
        let bytes = ooxml(&[("word/styles.xml", "<w:styles/>")]);
        let (dir, mut file) = open_zip(&bytes);
        let err = docx_text(&dir, &mut file).unwrap_err();
        assert!(err.contains("no word/document.xml"), "{err}");
        // a document without any text is empty, not an error
        let bytes = ooxml(&[("word/document.xml", &document("<w:p/>"))]);
        let (dir, mut file) = open_zip(&bytes);
        assert_eq!(docx_text(&dir, &mut file).unwrap(), "\n");
    }

    // ------------------------------------------- SQLite (WP-15)

    use fixtures::{SqlObject, SqliteOpts, Val};

    fn sample_sqlite() -> Vec<u8> {
        let users = SqlObject::table(
            "users",
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, score REAL, data BLOB, note TEXT)",
            (1..=7)
                .map(|i| {
                    vec![
                        Val::Null,
                        Val::text(&format!("u{i}")),
                        Val::Real(i as f64 / 3.0),
                        if i == 1 { Val::blob(16) } else { Val::Null },
                        if i % 2 == 0 { Val::text("even") } else { Val::Null },
                    ]
                })
                .collect(),
        )
        .rows_per_page(3);
        let big = SqlObject::table(
            "big",
            "CREATE TABLE big (id INTEGER PRIMARY KEY, txt TEXT)",
            vec![
                vec![Val::Null, Val::text(&"L".repeat(3000))],
                vec![Val::Null, Val::text("short")],
            ],
        );
        let wr = SqlObject::table(
            "wr",
            "CREATE TABLE wr (a TEXT, b INTEGER, c TEXT, PRIMARY KEY (a, b)) WITHOUT ROWID",
            vec![
                vec![Val::text("a"), Val::Int(2), Val::text("ca2")],
                vec![Val::text("a"), Val::Int(9), Val::text("ca")],
                vec![Val::text("x"), Val::Int(1), Val::text("cx1")],
            ],
        )
        .without_rowid();
        let team = SqlObject::table(
            "team",
            "CREATE TABLE team (name TEXT, city TEXT, PRIMARY KEY (name, city))",
            vec![
                vec![Val::text("bob"), Val::text("NYC")],
                vec![Val::text("alice"), Val::text("LA")],
            ],
        );
        let idx = SqlObject::index(
            "idx_users_name",
            "users",
            "CREATE INDEX idx_users_name ON users(name)",
            (1..=7)
                .map(|i| vec![Val::text(&format!("u{i}")), Val::Int(i)])
                .collect(),
        );
        let auto = SqlObject::index(
            "sqlite_autoindex_team_1",
            "team",
            "",
            vec![
                vec![Val::text("alice"), Val::text("LA"), Val::Int(2)],
                vec![Val::text("bob"), Val::text("NYC"), Val::Int(1)],
            ],
        );
        sqlite_db(&[
            users,
            big,
            wr,
            team,
            idx,
            auto,
            SqlObject::other("view", "v", "v", "CREATE VIEW v AS SELECT id FROM users"),
            SqlObject::other(
                "trigger",
                "trg",
                "users",
                "CREATE TRIGGER trg AFTER INSERT ON users BEGIN SELECT 1; END",
            ),
        ])
    }

    fn sqlite_render(bytes: &[u8]) -> Result<String, String> {
        sqlite_text_from(&mut std::io::Cursor::new(bytes), SQLITE_PAGE_BUDGET)
    }

    fn sqlite_open(bytes: &[u8]) -> Result<String, String> {
        let dir = std::env::temp_dir().join(format!("ka-readers-sqlite-{}", std::process::id()));
        std::fs::write(&dir, bytes).unwrap();
        let text = sqlite_text(&mut std::fs::File::open(&dir).unwrap());
        std::fs::remove_file(&dir).ok();
        text
    }

    #[test]
    fn sqlite_renders_header_schema_counts_and_sample_rows() {
        let bytes = sample_sqlite();
        // the public entry point reads a real file; the cursor path below
        // shares it
        let text = sqlite_open(&bytes).unwrap();
        assert_eq!(text, sqlite_render(&bytes).unwrap());
        let head = "\
# SQLite 3 Database
page size 512 · 17 pages (8.5 KB) · UTF-8 · user_version 0 · application_id 0
4 tables, 1 indexes, 1 views, 1 triggers

## Schema
- table `users` — CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, score REAL, data BLOB, note TEXT);
- table `big` — CREATE TABLE big (id INTEGER PRIMARY KEY, txt TEXT);
- table `wr` — CREATE TABLE wr (a TEXT, b INTEGER, c TEXT, PRIMARY KEY (a, b)) WITHOUT ROWID;
- table `team` — CREATE TABLE team (name TEXT, city TEXT, PRIMARY KEY (name, city));
- index `idx_users_name` on `users` — CREATE INDEX idx_users_name ON users(name);
- index `sqlite_autoindex_team_1` on `team` (automatic)
- view `v` — CREATE VIEW v AS SELECT id FROM users;
- trigger `trg` on `users` — CREATE TRIGGER trg AFTER INSERT ON users BEGIN SELECT 1; END;

## Tables
### `users` (7 rows)
| id | name | score | data | note |
| --- | --- | --- | --- | --- |
| 1 | u1 | 0.3333333333333333 | <blob 16 bytes> | NULL |
| 2 | u2 | 0.6666666666666666 | NULL | even |
| 3 | u3 | 1 | NULL | NULL |
| 4 | u4 | 1.3333333333333333 | NULL | even |
| 5 | u5 | 1.6666666666666667 | NULL | NULL |
(5 of 7 rows shown)
### `big` (2 rows)
| id | txt |
| --- | --- |
";
        assert!(text.starts_with(head), "{text}");
        // the 3000-character overflowed value is clipped with an ellipsis
        let clipped = text[head.len()..].lines().next().unwrap();
        assert_eq!(
            clipped,
            format!("| 1 | {}… |", "L".repeat(SQLITE_TEXT_CHARS))
        );
        assert!(text.contains("| 2 | short |\n"), "{text}");
        assert!(
            text.ends_with(
                "### `wr` (3 rows, WITHOUT ROWID)
| a | b | c |
| --- | --- | --- |
| a | 2 | ca2 |
| a | 9 | ca |
| x | 1 | cx1 |
### `team` (2 rows)
| name | city |
| --- | --- |
| bob | NYC |
| alice | LA |
"
            ),
            "{text}"
        );
    }

    #[test]
    fn sqlite_header_fields_and_utf16_text_decode() {
        let objects = [SqlObject::table(
            "t",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)",
            vec![
                vec![Val::Null, Val::text("naïve ☃")],
                vec![Val::Null, Val::Int(-1)],
                vec![Val::Null, Val::Real(f64::INFINITY)],
            ],
        )];
        let opts = SqliteOpts {
            encoding: 2,
            user_version: 7,
            application_id: 0x1122_3344,
            ..Default::default()
        };
        let bytes = sqlite_db_with(&objects, &opts);
        let text = sqlite_render(&bytes).unwrap();
        assert!(
            text.contains("· UTF-16le · user_version 7 · application_id 287454020\n"),
            "{text}"
        );
        assert!(
            text.contains("| 1 | naïve ☃ |\n| 2 | -1 |\n| 3 | inf |\n"),
            "{text}"
        );
        let opts = SqliteOpts {
            encoding: 3,
            ..Default::default()
        };
        let text = sqlite_render(&sqlite_db_with(&objects, &opts)).unwrap();
        assert!(text.contains("· UTF-16be ·"), "{text}");
        assert!(text.contains("| 1 | naïve ☃ |"), "{text}");
        // 64 KiB pages are stored as 1; WAL mode, freelist and both
        // id fields show in the metadata line
        let opts = SqliteOpts {
            page_size: 65_536,
            ..Default::default()
        };
        let mut bytes = sqlite_db_with(&objects, &opts);
        bytes[18] = 2;
        bytes[36..40].copy_from_slice(&3u32.to_be_bytes());
        let text = sqlite_render(&bytes).unwrap();
        assert!(
            text.contains("page size 65536 · 2 pages (128.0 KB)"),
            "{text}"
        );
        assert!(text.contains("3 free pages · WAL journal mode"), "{text}");
        // an empty database is a valid, boring read
        let text = sqlite_render(&sqlite_db(&[])).unwrap();
        assert!(text.contains("1 pages (512 B)"), "{text}");
        assert!(text.contains("(the database defines no objects)"), "{text}");
        assert!(text.ends_with("## Tables\n(no user tables)\n"), "{text}");
    }

    #[test]
    fn sqlite_header_validation_rejects_bad_files() {
        let bad = |bytes: &[u8], needle: &str| {
            let err = sqlite_render(bytes).unwrap_err();
            assert!(err.contains(needle), "{needle:?} not in {err:?}");
        };
        bad(b"", "file is truncated (the 100-byte header is incomplete)");
        bad(b"SQLite format 3\0", "file is truncated");
        let mut bytes = sample_sqlite();
        bad(&bytes[..99], "file is truncated");
        bytes[0] = b'X';
        bad(&bytes, "not a SQLite 3 database");
        let mut bytes = sample_sqlite();
        bytes[16..18].copy_from_slice(&300u16.to_be_bytes());
        bad(&bytes, "invalid page size 300");
        bytes[16..18].copy_from_slice(&256u16.to_be_bytes());
        bad(&bytes, "invalid page size 256");
        let mut bytes = sample_sqlite();
        bytes[20] = 100;
        bad(&bytes, "reserved bytes");
        bytes[20] = 0;
        bytes[44..48].copy_from_slice(&5u32.to_be_bytes());
        bad(&bytes, "unsupported schema format 5");
        bytes[44..48].copy_from_slice(&4u32.to_be_bytes());
        bytes[56..60].copy_from_slice(&9u32.to_be_bytes());
        bad(&bytes, "invalid text encoding 9");
        bytes[56..60].copy_from_slice(&1u32.to_be_bytes());
        // a header page count the file cannot back up is a truncation
        // once a page beyond the end is wanted
        bytes[28..32].copy_from_slice(&1000u32.to_be_bytes());
        let text = sqlite_render(&bytes).unwrap();
        assert!(text.contains("1000 pages"), "{text}");
        bytes[24..28].copy_from_slice(&2u32.to_be_bytes()); // counters disagree: the file size decides
        assert!(sqlite_render(&bytes).unwrap().contains("17 pages (8.5 KB)"));
    }

    #[test]
    fn sqlite_varint_and_record_serial_types_decode() {
        for v in [
            0,
            1,
            127,
            128,
            300,
            16_383,
            16_384,
            1 << 55,
            1 << 56,
            i64::MAX as u64,
            1 << 63,
            u64::MAX,
        ] {
            let encoded = svarint(v);
            assert_eq!(read_varint(&encoded, 0).unwrap(), (v, encoded.len()));
            let bits = (64 - v.leading_zeros()) as usize;
            assert_eq!(encoded.len(), bits.div_ceil(7).clamp(1, 9), "{v}");
        }
        assert!(read_varint(&[0x80], 0).unwrap_err().contains("varint"));
        assert!(
            read_varint(&[0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88], 0)
                .unwrap_err()
                .contains("varint")
        );
        // the 9-byte form: 8 × 7 bits then a whole byte
        assert_eq!(
            read_varint(
                &[0x80; 8].iter().copied().chain([0x7F]).collect::<Vec<u8>>(),
                0
            )
            .unwrap(),
            (0x7F, 9)
        );
        assert_eq!(read_varint(&[0xFF; 9], 0).unwrap(), (u64::MAX, 9));

        let encoded = record(
            &[
                Val::Null,
                Val::Int(300),
                Val::Int(-5),
                Val::Int(-70_000),
                Val::Real(2.5),
                Val::Int(0),
                Val::Int(1),
                Val::text("héllo"),
                Val::Blob(vec![0x00, 0x01, 0x02]),
                Val::Int(i64::MIN),
                Val::Int(i64::MAX),
            ],
            1,
        );
        let mut values = Vec::new();
        decode_record(&encoded, 1, false, &mut values).unwrap();
        assert_eq!(
            values,
            vec![
                SqlValue::Null,
                SqlValue::Int(300),
                SqlValue::Int(-5),
                SqlValue::Int(-70_000),
                SqlValue::Real(2.5),
                SqlValue::Int(0),
                SqlValue::Int(1),
                SqlValue::Text("héllo".to_string()),
                SqlValue::Blob(3),
                SqlValue::Int(i64::MIN),
                SqlValue::Int(i64::MAX),
            ]
        );
        // serial types as tight as SQLite picks them: NULL, 2/1/3-byte
        // ints, f64, the 0/1 literals, text (6 UTF-8 bytes), blob,
        // 8-byte ints
        assert_eq!(encoded[..12], [12, 0, 2, 1, 3, 7, 8, 9, 25, 18, 6, 6]);
        // corruption is an error; a payload cut by the sample cap ends
        // in an explicit marker instead
        let mut values = Vec::new();
        let err = decode_record(&[9, 0, 0], 1, false, &mut values).unwrap_err();
        assert!(err.contains("header longer"), "{err}");
        let mut cut = record(&[Val::text("abcdef")], 1);
        cut.pop();
        let mut values = Vec::new();
        let err = decode_record(&[5, 0, 2, 1, 99], 1, false, &mut values).unwrap_err();
        assert!(err.contains("a value runs past its payload"), "{err}");
        let mut values = Vec::new();
        assert!(
            decode_record(&cut, 1, false, &mut values)
                .unwrap_err()
                .contains("runs past")
        );
        let mut values = Vec::new();
        decode_record(&cut, 1, true, &mut values).unwrap();
        assert_eq!(values, vec![SqlValue::Cut]);
        let mut values = Vec::new();
        let err = decode_record(&[3, 10, 0], 1, true, &mut values).unwrap_err();
        assert!(err.contains("reserved serial type 10"), "{err}");
    }

    #[test]
    fn sqlite_corruption_is_a_clear_error_never_a_panic() {
        let corrupt = |bytes: &[u8], needle: &str| {
            let err = sqlite_render(bytes).unwrap_err();
            assert!(err.contains(needle), "{needle:?} not in {err:?}");
        };
        // page 4 is the first leaf of `users`, page 7 its interior root,
        // page 8 the first overflow page of `big`, page 14 `wr`'s leaf
        let mut bytes = sample_sqlite();
        bytes[3 * 512] = 0x07;
        corrupt(&bytes, "page 4 has unknown b-tree type 0x07");
        let mut bytes = sample_sqlite();
        bytes[3 * 512 + 3..3 * 512 + 5].copy_from_slice(&400u16.to_be_bytes());
        corrupt(&bytes, "page 4 declares 400 cells, more than fit");
        let mut bytes = sample_sqlite();
        bytes[3 * 512 + 8..3 * 512 + 10].copy_from_slice(&0xFFFFu16.to_be_bytes());
        corrupt(&bytes, "cell 0 points outside its page");
        let mut bytes = sample_sqlite();
        bytes[6 * 512 + 8..6 * 512 + 12].copy_from_slice(&7u32.to_be_bytes());
        corrupt(&bytes, "page 7 appears twice in one b-tree — a cycle");
        let mut bytes = sample_sqlite();
        bytes[7 * 512..7 * 512 + 4].copy_from_slice(&8u32.to_be_bytes());
        corrupt(&bytes, "overflow page 8 appears twice");
        let mut bytes = sample_sqlite();
        bytes.truncate(13 * 512);
        corrupt(
            &bytes,
            "file is truncated (page 14 extends past the end of the file)",
        );
        let mut bytes = sample_sqlite();
        bytes[28..32].copy_from_slice(&5u32.to_be_bytes());
        corrupt(&bytes, "page 7 is outside the 5-page file");
        // a root page that is not a b-tree page at all
        let objects = [SqlObject::table(
            "t",
            "CREATE TABLE t (x)",
            vec![vec![Val::Int(1)]],
        )];
        let mut bytes = sqlite_db(&objects);
        bytes[512] = 0x00;
        let err = sqlite_render(&bytes).unwrap_err();
        assert_eq!(
            err,
            "sqlite: corrupt (page 2 has unknown b-tree type 0x00) — while reading table `t`"
        );
    }

    #[test]
    fn sqlite_row_cap_and_page_budget_report_lower_bounds() {
        let rows = (1..=1005).map(|i| vec![Val::Null, Val::Int(i)]).collect();
        let objects = [
            SqlObject::table("t", "CREATE TABLE t (id INTEGER PRIMARY KEY, n)", rows)
                .rows_per_page(32),
        ];
        let text = sqlite_render(&sqlite_db(&objects)).unwrap();
        assert!(text.contains("### `t` (1000+ rows)\n"), "{text}");
        assert!(text.contains("(5 of 1000+ rows shown)\n"), "{text}");
        assert!(!text.contains("| 1001 |"), "{text}");
        // a page budget spent on the schema leaves the tables unread but
        // reported; spent mid-walk it caps the count
        let bytes = sample_sqlite();
        let err = sqlite_text_from(&mut std::io::Cursor::new(&bytes), 1).unwrap_err();
        assert_eq!(err, SQLITE_OVER_BUDGET);
        let text = sqlite_text_from(&mut std::io::Cursor::new(&bytes), 3).unwrap();
        assert!(
            text.contains("### `users` (0+ rows)\n(no rows)\n"),
            "{text}"
        );
        let text = sqlite_text_from(&mut std::io::Cursor::new(&bytes), 5).unwrap();
        assert!(
            text.contains("### `users` (3+ rows)\n| id | name | score | data | note |\n"),
            "{text}"
        );
    }

    #[test]
    fn sqlite_mutated_and_truncated_files_never_panic() {
        // deterministic bit-flips and truncations over a valid database:
        // every outcome is a rendered text or an error message
        let bytes = sample_sqlite();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut ok, mut err) = (0, 0);
        for round in 0..4000u32 {
            let mut copy = bytes.clone();
            if round % 10 == 0 {
                copy.truncate((next() as usize) % copy.len());
            } else {
                for _ in 0..=round % 3 {
                    let at = next() as usize % copy.len();
                    copy[at] ^= 1 << (next() % 8);
                }
            }
            match sqlite_render(&copy) {
                Ok(text) => {
                    ok += 1;
                    assert!(text.starts_with("# SQLite 3 Database"), "{text}");
                }
                Err(e) => {
                    err += 1;
                    assert!(
                        e.starts_with("sqlite:") || e.starts_with("not a SQLite"),
                        "{e}"
                    );
                }
            }
        }
        assert!(
            ok > 0 && err > 0,
            "mutated files render ({ok}) or error ({err})"
        );
    }

    #[test]
    fn sqlite_table_shape_reads_the_ddl() {
        let shape = table_shape(
            "CREATE TABLE main.t (id INTEGER PRIMARY KEY AUTOINCREMENT, \"first name\" VARCHAR(20) NOT NULL, \
             price DECIMAL(10, 2) DEFAULT 0, [bracket] TEXT, `tick` INTEGER, -- trailing comment\n extra REAL)",
        );
        assert_eq!(
            shape.columns,
            ["id", "first name", "price", "bracket", "tick", "extra"]
        );
        assert_eq!(shape.rowid_alias, Some(0));
        assert_eq!(shape.pk, [0]);
        assert!(!shape.without_rowid);

        let shape =
            table_shape("CREATE TABLE t2 (a INT, b TEXT, PRIMARY KEY (b COLLATE NOCASE DESC, a))");
        assert_eq!(shape.columns, ["a", "b"]);
        assert_eq!(shape.pk, [1, 0]);
        assert_eq!(shape.rowid_alias, None);

        let shape = table_shape(
            "CREATE TABLE t3 (a INTEGER NOT NULL, b TEXT, CONSTRAINT \"pk name\" PRIMARY KEY(a ASC))",
        );
        assert_eq!(shape.pk, [0]);
        assert_eq!(shape.rowid_alias, Some(0));

        let shape = table_shape(
            "CREATE TABLE t4 (a INTEGER PRIMARY KEY DESC, b, UNIQUE(a, b), CHECK (a > 0))",
        );
        assert_eq!(shape.pk, [0]);
        assert_eq!(shape.rowid_alias, None);

        let shape = table_shape(
            "CREATE TABLE \"my table\" (\"c,d\" TEXT DEFAULT ',', e TEXT) WITHOUT ROWID",
        );
        assert_eq!(shape.columns, ["c,d", "e"]);
        assert!(shape.without_rowid);
        assert!(!table_shape("CREATE TABLE t (x)").without_rowid);
        assert_eq!(table_shape("CREATE TABLE x").columns, Vec::<String>::new());
        assert_eq!(table_shape("").columns, Vec::<String>::new());

        // rows store the primary key first; the alias never applies there
        let wr = TableShape {
            columns: vec!["c".into(), "a".into(), "b".into()],
            without_rowid: true,
            pk: vec![2, 1],
            rowid_alias: None,
        };
        assert_eq!(record_order(&wr, 3), [2, 1, 0]);
        assert_eq!(
            render_row(
                &[SqlValue::Int(1), SqlValue::Int(2), SqlValue::Int(3)],
                0,
                &wr
            ),
            ["3", "2", "1"]
        );
        let rowid = TableShape {
            columns: vec!["id".into(), "v".into()],
            rowid_alias: Some(0),
            ..Default::default()
        };
        assert_eq!(
            render_row(&[SqlValue::Null, SqlValue::Text("x|y".into())], 42, &rowid),
            ["42", "x\\|y"]
        );
        assert_eq!(render_row(&[], 7, &rowid), ["7", "NULL"]);
        let plain = TableShape::default();
        assert_eq!(
            render_row(&[SqlValue::Blob(5), SqlValue::Cut], 0, &plain),
            ["<blob 5 bytes>", "…"]
        );
    }

    #[test]
    fn sqlite_tables_cap_at_50_and_nameless_columns_fall_back_to_coln() {
        // the virtual table and the nameless-column table lead the schema
        // so both render inside the 50-table cap; 53 more regular tables
        // overflow it and produce the truncation notice
        let mut objects: Vec<SqlObject> = vec![
            SqlObject::other(
                "table",
                "fts",
                "fts",
                "CREATE VIRTUAL TABLE fts USING fts5(a)",
            ),
            SqlObject::table("nosql", "", vec![vec![Val::Int(9), Val::text("z")]]),
        ];
        objects.extend((1..=53).map(|i| {
            SqlObject::table(
                &format!("t{i:02}"),
                &format!("CREATE TABLE t{i:02} (x)"),
                vec![vec![Val::Int(i.into())]],
            )
        }));
        let text = sqlite_render(&sqlite_db(&objects)).unwrap();
        assert!(
            text.contains("55 tables, 0 indexes, 0 views, 0 triggers\n"),
            "{text}"
        );
        assert!(
            text.contains("### `fts` (virtual table — its rows live in shadow tables)\n"),
            "{text}"
        );
        assert!(
            text.contains("| col1 | col2 |\n| --- | --- |\n| 9 | z |\n"),
            "{text}"
        );
        assert!(text.contains("### `t48` (1 rows)\n"), "{text}");
        assert!(text.contains("… (5 more tables not shown)\n"), "{text}");
        assert!(!text.contains("### `t49`"), "{text}");
    }
}
