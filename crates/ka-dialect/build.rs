//! Build-time compiler for the embedded dialect catalog (`models-dev.toml` +
//! curated `dialects.toml`).
//!
//! Emits one deflated, pointer-free packed table (`$OUT_DIR/embedded_catalog.deflate`)
//! backed by a single deduplicated string pool. That avoids shipping ~215 KB of
//! raw TOML in `.rodata` (the packed table is ~70 KB, ~12 KB deflated) AND
//! eliminates parsing 7,000+ TOML lines on every `ka` startup (cutting startup
//! latency, peak RSS, and binary size simultaneously). `dialects.rs`
//! inflates it once per process.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::PathBuf;

/// Bytes per packed row — the layout `embedded_data::row` reads back.
const ROW_BYTES: usize = 96;
/// Blob header: six little-endian u32 counts (rows, strings, pool bytes,
/// effort ids, input mods, budgets).
const HEADER_BYTES: usize = 24;

fn main() {
    println!("cargo:rerun-if-changed=dialects.toml");
    println!("cargo:rerun-if-changed=models-dev.toml");

    if let Err(err) = generate() {
        panic!("ka-dialect build.rs failed: {err}");
    }
}

fn generate() -> Result<(), String> {
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .map_err(|e| format!("CARGO_MANIFEST_DIR missing: {e}"))?,
    );
    let out_dir =
        PathBuf::from(std::env::var("OUT_DIR").map_err(|e| format!("OUT_DIR missing: {e}"))?);

    let models_dev_text = std::fs::read_to_string(manifest_dir.join("models-dev.toml"))
        .map_err(|e| format!("read models-dev.toml: {e}"))?;
    let curated_text = std::fs::read_to_string(manifest_dir.join("dialects.toml"))
        .map_err(|e| format!("read dialects.toml: {e}"))?;

    let mut rows = parse_dialects_table(&models_dev_text, "models-dev.toml")?;
    let curated = parse_dialects_table(&curated_text, "dialects.toml")?;
    // Curated rows win per selector (whole-row replacement, matching `Catalog::overlay`).
    for (k, v) in curated {
        rows.insert(k, v);
    }

    let mut pool = StringPool::default();
    let mut effort_ids: Vec<u16> = Vec::new();
    let mut input_mods: Vec<u8> = Vec::new();
    let mut budgets: Vec<(u16, u32)> = Vec::new();
    let mut packed_rows: Vec<u8> = Vec::with_capacity(rows.len() * ROW_BYTES);

    for (selector, val) in &rows {
        let tbl = val
            .as_table()
            .ok_or_else(|| format!("dialect {selector:?} is not a table"))?;
        validate_dialect_keys(selector, tbl)?;

        let id = pool.intern(selector)?;
        let wire: u8 = match req_str(tbl, "wire", selector)? {
            "anthropic_messages" => 0,
            "openai_responses" => 1,
            "openai_chat" => 2,
            "google_gemini" => 3,
            "aws_bedrock" => 4,
            other => return Err(format!("{selector}: unknown wire {other:?}")),
        };
        let base_url = opt_str_id(tbl, "base_url", selector, &mut pool)?;
        let api_key_env = opt_str_id(tbl, "api_key_env", selector, &mut pool)?;
        let auth = opt_str_id(tbl, "auth", selector, &mut pool)?;
        let doc_url = opt_str_id(tbl, "doc_url", selector, &mut pool)?;
        let wire_model = opt_str_id(tbl, "wire_model", selector, &mut pool)?;
        let cache_ttl = opt_str_id(tbl, "cache_ttl", selector, &mut pool)?;
        let discovery: u8 = match opt_str(tbl, "discovery", selector)? {
            None => 0,
            Some("ollama") => 1,
            Some("lm_studio") => 2,
            Some("vllm") => 3,
            Some(other) => return Err(format!("{selector}: unknown discovery {other:?}")),
        };
        let context = opt_u32(tbl, "context", selector)?.unwrap_or(0);
        let max_output = opt_u32(tbl, "max_output", selector)?.unwrap_or(8_192);

        let efforts_start = u16::try_from(effort_ids.len())
            .map_err(|_| "effort pool overflow (>65535)".to_string())?;
        let mut efforts_len: u8 = 0;
        if let Some(arr_v) = tbl.get("efforts") {
            let arr = arr_v
                .as_array()
                .ok_or_else(|| format!("{selector}: efforts must be an array"))?;
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("{selector}: efforts item must be string"))?;
                effort_ids.push(pool.intern(s)?);
                efforts_len = efforts_len
                    .checked_add(1)
                    .ok_or_else(|| format!("{selector}: too many efforts"))?;
            }
        }

        let input_start = u16::try_from(input_mods.len())
            .map_err(|_| "input pool overflow (>65535)".to_string())?;
        let mut input_len: u8 = 0;
        if let Some(arr_v) = tbl.get("input") {
            let arr = arr_v
                .as_array()
                .ok_or_else(|| format!("{selector}: input must be an array"))?;
            for item in arr {
                let m: u8 = match item
                    .as_str()
                    .ok_or_else(|| format!("{selector}: input item must be string"))?
                {
                    "text" => 0,
                    "image" => 1,
                    other => return Err(format!("{selector}: unknown modality {other:?}")),
                };
                input_mods.push(m);
                input_len = input_len
                    .checked_add(1)
                    .ok_or_else(|| format!("{selector}: too many input modalities"))?;
            }
        }

        let cache: u8 = match opt_str(tbl, "cache", selector)? {
            None | Some("off") => 0,
            Some("control") => 1,
            Some("key") => 2,
            Some(other) => return Err(format!("{selector}: unknown cache {other:?}")),
        };
        let ratio = opt_f64(tbl, "ratio", selector)?.map_or(4.0_f32, |v| v as f32);
        let first_byte_timeout_ms =
            opt_u64(tbl, "first_byte_timeout_ms", selector)?.unwrap_or(120_000);
        let stream_idle_timeout_ms =
            opt_u64(tbl, "stream_idle_timeout_ms", selector)?.unwrap_or(300_000);

        let budgets_start = u16::try_from(budgets.len())
            .map_err(|_| "effort_budgets pool overflow (>65535)".to_string())?;
        let mut budgets_len: u8 = 0;
        if let Some(bt_v) = tbl.get("effort_budgets") {
            let bt = bt_v
                .as_table()
                .ok_or_else(|| format!("{selector}: effort_budgets must be a table"))?;
            for (k, v) in bt {
                let n = val_u32(v, selector, "effort_budgets")?;
                budgets.push((pool.intern(k)?, n));
                budgets_len = budgets_len
                    .checked_add(1)
                    .ok_or_else(|| format!("{selector}: too many effort_budgets"))?;
            }
        }

        let (input_per_mtok, output_per_mtok, cache_read_per_mtok, cache_write_per_mtok) =
            if let Some(p_v) = tbl.get("price") {
                let pt = p_v
                    .as_table()
                    .ok_or_else(|| format!("{selector}: price must be a table"))?;
                for k in pt.keys() {
                    if !matches!(
                        k.as_str(),
                        "input_per_mtok"
                            | "output_per_mtok"
                            | "cache_read_per_mtok"
                            | "cache_write_per_mtok"
                    ) {
                        return Err(format!("{selector}: unknown price key {k:?}"));
                    }
                }
                (
                    opt_f64(pt, "input_per_mtok", selector)?.unwrap_or(0.0),
                    opt_f64(pt, "output_per_mtok", selector)?.unwrap_or(0.0),
                    // an unset optional tier packs as NaN bits
                    opt_f64(pt, "cache_read_per_mtok", selector)?.unwrap_or(f64::NAN),
                    opt_f64(pt, "cache_write_per_mtok", selector)?.unwrap_or(f64::NAN),
                )
            } else {
                (0.0, 0.0, f64::NAN, f64::NAN)
            };

        let priced = opt_bool(tbl, "priced", selector)?.unwrap_or(false);

        let (
            reasoning_field,
            replay_reasoning,
            max_tokens_field,
            structured,
            tools,
            server_search,
            tool_dialect,
            strict_tools,
            adaptive_thinking,
            auth_header,
            api_version,
            transport,
        ) = if let Some(f_v) = tbl.get("flags") {
            let ft = f_v
                .as_table()
                .ok_or_else(|| format!("{selector}: flags must be a table"))?;
            for k in ft.keys() {
                if !matches!(
                    k.as_str(),
                    "reasoning_field"
                        | "replay_reasoning"
                        | "max_tokens_field"
                        | "structured"
                        | "tools"
                        | "server_search"
                        | "tool_dialect"
                        | "strict_tools"
                        | "adaptive_thinking"
                        | "auth_header"
                        | "api_version"
                        | "transport"
                ) {
                    return Err(format!("{selector}: unknown flags key {k:?}"));
                }
            }
            let tool_dialect: u8 = match opt_str(ft, "tool_dialect", selector)? {
                None | Some("native") => 0,
                Some("claude_edit") => 1,
                Some("codex_patch") => 2,
                Some(other) => return Err(format!("{selector}: unknown tool_dialect {other:?}")),
            };
            let transport: u8 = match opt_str(ft, "transport", selector)? {
                None | Some("sse") => 0,
                Some("websocket") => 1,
                Some("auto") => 2,
                Some(other) => return Err(format!("{selector}: unknown transport {other:?}")),
            };
            (
                opt_str_id(ft, "reasoning_field", selector, &mut pool)?,
                opt_bool(ft, "replay_reasoning", selector)?.unwrap_or(false),
                opt_str_id(ft, "max_tokens_field", selector, &mut pool)?,
                // When `[flags]` table is present, serde uses `default_true` for `structured`.
                opt_bool(ft, "structured", selector)?.unwrap_or(true),
                opt_bool(ft, "tools", selector)?.unwrap_or(false),
                opt_bool(ft, "server_search", selector)?.unwrap_or(false),
                tool_dialect,
                opt_bool(ft, "strict_tools", selector)?.unwrap_or(false),
                opt_bool(ft, "adaptive_thinking", selector)?.unwrap_or(false),
                opt_str_id(ft, "auth_header", selector, &mut pool)?,
                opt_str_id(ft, "api_version", selector, &mut pool)?,
                transport,
            )
        } else {
            // When `[flags]` table is absent, serde uses `Flags::default()` (`structured: false`).
            (
                u16::MAX,
                false,
                u16::MAX,
                false,
                false,
                false,
                0,
                false,
                false,
                u16::MAX,
                u16::MAX,
                0,
            )
        };

        let packed_bits: u16 = u16::from(wire & 0b11)
            | (u16::from((wire >> 2) & 1) << 15)
            | (u16::from(cache) << 2)
            | (u16::from(discovery) << 4)
            | (u16::from(priced) << 6)
            | (u16::from(replay_reasoning) << 7)
            | (u16::from(structured) << 8)
            | (u16::from(tools) << 9)
            | (u16::from(server_search) << 10)
            | (u16::from(tool_dialect) << 11)
            | (u16::from(strict_tools) << 13)
            | (u16::from(adaptive_thinking) << 14);

        // little-endian, fixed 96-byte rows: 12 string-pool ids, the
        // three span lengths, one pad byte, the flag bits, two pad
        // bytes, three u32 scalars, two auth string-pool ids (the old
        // pad slot), then six u64 scalars
        for id in [
            id,
            base_url,
            api_key_env,
            auth,
            doc_url,
            wire_model,
            reasoning_field,
            max_tokens_field,
            cache_ttl,
            efforts_start,
            input_start,
            budgets_start,
        ] {
            packed_rows.extend_from_slice(&id.to_le_bytes());
        }
        packed_rows.extend_from_slice(&[efforts_len, input_len, budgets_len, 0]);
        packed_rows.extend_from_slice(&packed_bits.to_le_bytes());
        packed_rows.extend_from_slice(&[transport, 0]);
        for scalar in [context, max_output, ratio.to_bits()] {
            packed_rows.extend_from_slice(&scalar.to_le_bytes());
        }
        packed_rows.extend_from_slice(&auth_header.to_le_bytes());
        packed_rows.extend_from_slice(&api_version.to_le_bytes());
        for scalar in [
            first_byte_timeout_ms,
            input_per_mtok.to_bits(),
            output_per_mtok.to_bits(),
            cache_read_per_mtok.to_bits(),
            cache_write_per_mtok.to_bits(),
            stream_idle_timeout_ms,
        ] {
            packed_rows.extend_from_slice(&scalar.to_le_bytes());
        }
    }

    // The flat blob `embedded_data` reads back: header, rows, string
    // pool, one u32 end-offset per string (the pool start is 0), the
    // effort ids, the input mods, the effort budgets.
    let mut blob = Vec::with_capacity(
        HEADER_BYTES
            + packed_rows.len()
            + pool.buf.len()
            + 4 * pool.offsets.len()
            + 2 * effort_ids.len()
            + input_mods.len()
            + 6 * budgets.len(),
    );
    for count in [
        packed_rows.len() / ROW_BYTES,
        pool.offsets.len().saturating_sub(1),
        pool.buf.len(),
        effort_ids.len(),
        input_mods.len(),
        budgets.len(),
    ] {
        let count = u32::try_from(count)
            .map_err(|_| format!("embedded catalog overflow (>4 GiB): {count}"))?;
        blob.extend_from_slice(&count.to_le_bytes());
    }
    blob.extend_from_slice(&packed_rows);
    blob.extend_from_slice(pool.buf.as_bytes());
    for offset in &pool.offsets {
        blob.extend_from_slice(&offset.to_le_bytes());
    }
    for id in &effort_ids {
        blob.extend_from_slice(&id.to_le_bytes());
    }
    blob.extend_from_slice(&input_mods);
    for (key, budget) in &budgets {
        blob.extend_from_slice(&key.to_le_bytes());
        blob.extend_from_slice(&budget.to_le_bytes());
    }

    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::best());
    encoder
        .write_all(&blob)
        .map_err(|e| format!("deflate embedded catalog: {e}"))?;
    let packed = encoder
        .finish()
        .map_err(|e| format!("deflate embedded catalog: {e}"))?;
    // the runtime inflates without a recovery path, so prove the stream
    // it embeds round-trips before it ships
    let mut back = Vec::new();
    flate2::read::DeflateDecoder::new(packed.as_slice())
        .read_to_end(&mut back)
        .map_err(|e| format!("inflate embedded catalog: {e}"))?;
    if back != blob {
        return Err("embedded catalog: deflate round-trip mismatch".to_string());
    }
    std::fs::write(out_dir.join("embedded_catalog.deflate"), &packed)
        .map_err(|e| format!("write embedded_catalog.deflate: {e}"))?;
    Ok(())
}

#[derive(Default)]
struct StringPool {
    buf: String,
    offsets: Vec<u32>,
    index: HashMap<String, u16>,
}

impl StringPool {
    fn intern(&mut self, s: &str) -> Result<u16, String> {
        if self.offsets.is_empty() {
            self.offsets.push(0);
        }
        if let Some(&id) = self.index.get(s) {
            return Ok(id);
        }
        let id = u16::try_from(self.offsets.len() - 1)
            .map_err(|_| "string pool overflow (>65534)".to_string())?;
        if id == u16::MAX {
            return Err("string pool hit sentinel u16::MAX".to_string());
        }
        self.buf.push_str(s);
        let end =
            u32::try_from(self.buf.len()).map_err(|_| "string pool byte overflow".to_string())?;
        self.offsets.push(end);
        self.index.insert(s.to_string(), id);
        Ok(id)
    }
}

fn parse_dialects_table(text: &str, name: &str) -> Result<BTreeMap<String, toml::Value>, String> {
    let root: toml::Table = toml::from_str(text).map_err(|e| format!("{name}: {e}"))?;
    for k in root.keys() {
        if k != "dialects" {
            return Err(format!("{name}: unknown top-level key {k:?}"));
        }
    }
    let dialects = root
        .get("dialects")
        .and_then(toml::Value::as_table)
        .ok_or_else(|| format!("{name}: missing [dialects] table"))?;
    Ok(dialects
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect())
}

fn validate_dialect_keys(selector: &str, tbl: &toml::Table) -> Result<(), String> {
    for k in tbl.keys() {
        if !matches!(
            k.as_str(),
            "wire"
                | "base_url"
                | "api_key_env"
                | "auth"
                | "doc_url"
                | "wire_model"
                | "discovery"
                | "context"
                | "max_output"
                | "efforts"
                | "input"
                | "cache"
                | "ratio"
                | "first_byte_timeout_ms"
                | "stream_idle_timeout_ms"
                | "cache_ttl"
                | "effort_budgets"
                | "price"
                | "priced"
                | "flags"
        ) {
            return Err(format!("{selector}: unknown key {k:?}"));
        }
    }
    Ok(())
}

fn req_str<'a>(tbl: &'a toml::Table, key: &str, selector: &str) -> Result<&'a str, String> {
    tbl.get(key)
        .and_then(toml::Value::as_str)
        .ok_or_else(|| format!("{selector}: missing string field {key:?}"))
}

fn opt_str<'a>(tbl: &'a toml::Table, key: &str, selector: &str) -> Result<Option<&'a str>, String> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("{selector}: {key:?} must be string")),
    }
}

fn opt_str_id(
    tbl: &toml::Table,
    key: &str,
    selector: &str,
    pool: &mut StringPool,
) -> Result<u16, String> {
    match opt_str(tbl, key, selector)? {
        None => Ok(u16::MAX),
        Some(s) => pool.intern(s),
    }
}

fn opt_bool(tbl: &toml::Table, key: &str, selector: &str) -> Result<Option<bool>, String> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("{selector}: {key:?} must be bool")),
    }
}

fn val_u32(v: &toml::Value, selector: &str, key: &str) -> Result<u32, String> {
    let i = v
        .as_integer()
        .ok_or_else(|| format!("{selector}: {key:?} must be integer"))?;
    u32::try_from(i).map_err(|_| format!("{selector}: {key:?} out of u32 range ({i})"))
}

fn opt_u32(tbl: &toml::Table, key: &str, selector: &str) -> Result<Option<u32>, String> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => val_u32(v, selector, key).map(Some),
    }
}

fn opt_u64(tbl: &toml::Table, key: &str, selector: &str) -> Result<Option<u64>, String> {
    match tbl.get(key) {
        None => Ok(None),
        Some(v) => {
            let i = v
                .as_integer()
                .ok_or_else(|| format!("{selector}: {key:?} must be integer"))?;
            u64::try_from(i)
                .map(Some)
                .map_err(|_| format!("{selector}: {key:?} out of u64 range ({i})"))
        }
    }
}

fn opt_f64(tbl: &toml::Table, key: &str, selector: &str) -> Result<Option<f64>, String> {
    match tbl.get(key) {
        None => Ok(None),
        Some(toml::Value::Float(f)) => Ok(Some(*f)),
        Some(toml::Value::Integer(i)) => Ok(Some(*i as f64)),
        Some(_) => Err(format!("{selector}: {key:?} must be number")),
    }
}
