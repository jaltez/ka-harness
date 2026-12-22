//! Pure encoders for inline image previews. Nothing here touches the
//! terminal: every function returns the escape sequence (or the cell
//! box) and the TUI decides when to write it. Kitty graphics and
//! iTerm2 `OSC 1337` ship the file untouched; sixel has no PNG upload,
//! so the PNG is decoded here (flate2) and rasterized into the 6×6×6
//! xterm color cube.

use std::io::Read;

use flate2::read::ZlibDecoder;
use ka_engine::config::ImagePreviewMode;

/// The terminal graphics protocol an inline preview speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageProtocol {
    /// Kitty graphics escape protocol.
    Kitty,
    /// iTerm2 `OSC 1337` inline images.
    ITerm2,
    /// Sixel raster graphics.
    Sixel,
    /// No protocol: the preview is not drawn.
    None,
}

/// Resolve the protocol for `mode`: `None` when `plain_mode` (the
/// screen-reader render) or `Off`. Explicit modes force their
/// protocol. `Auto` reads the environment through `env` (callers pass a
/// closure over `std::env::var`, tests a table):
///
/// - Kitty: `KITTY_WINDOW_ID` set, `TERM` containing "kitty",
///   `GHOSTTY_RESOURCES_DIR` set, or `TERM_PROGRAM` equal
///   (case-insensitive) to "ghostty", "WezTerm" or "Konsole";
/// - iTerm2: `TERM_PROGRAM` equal to "iTerm.app" or "mintty", or
///   `LC_TERMINAL == "iTerm2"`;
/// - Sixel: `TERM` containing "sixel", "mlterm" or "yaft", or
///   `TERM_PROGRAM` equal to "foot" or "BlackBox".
///
/// Kitty is checked first, then iTerm2, then Sixel. Empty values count
/// as unset.
pub fn detect_protocol(
    mode: ImagePreviewMode,
    plain_mode: bool,
    env: impl Fn(&str) -> Option<String>,
) -> ImageProtocol {
    use ImagePreviewMode as M;
    use ImageProtocol as P;
    match mode {
        _ if plain_mode => P::None,
        M::Kitty => P::Kitty,
        M::Iterm2 => P::ITerm2,
        M::Sixel => P::Sixel,
        M::Off => P::None,
        M::Auto => auto_protocol(env),
    }
}

fn auto_protocol(env: impl Fn(&str) -> Option<String>) -> ImageProtocol {
    let var = |k: &str| env(k).filter(|v| !v.is_empty());
    let program_is = |names: &[&str]| {
        var("TERM_PROGRAM").is_some_and(|p| names.iter().any(|n| p.eq_ignore_ascii_case(n)))
    };
    let term_has =
        |parts: &[&str]| var("TERM").is_some_and(|t| parts.iter().any(|p| t.contains(p)));
    if var("KITTY_WINDOW_ID").is_some()
        || term_has(&["kitty"])
        || var("GHOSTTY_RESOURCES_DIR").is_some()
        || program_is(&["ghostty", "WezTerm", "Konsole"])
    {
        return ImageProtocol::Kitty;
    }
    if program_is(&["iTerm.app", "mintty"]) || var("LC_TERMINAL").is_some_and(|v| v == "iTerm2") {
        return ImageProtocol::ITerm2;
    }
    if term_has(&["sixel", "mlterm", "yaft"]) || program_is(&["foot", "BlackBox"]) {
        return ImageProtocol::Sixel;
    }
    ImageProtocol::None
}

/// Base64 payload bytes per kitty graphics chunk.
pub const KITTY_CHUNK: usize = 4096;

/// Kitty graphics: `png` as one chunked APC command (`a=T`
/// transmit-and-display, `f=100` PNG, `i=<image_id>`, `c=<cols>,r=<rows>`
/// cells — the terminal letterboxes, never distorts — `q=2` so the
/// terminal answers nothing on stdin, `C=1` so the cursor does not
/// move). The base64 payload is split into [`KITTY_CHUNK`]-byte chunks,
/// each ending `\x1b\\`; the first carries the keys and `m=1` (`m=0`
/// when it is the only chunk), later ones are `\x1b_Gm=1;<data>\x1b\\`
/// (the last `m=0`). `Err` (a one-line user-facing reason) when `png`
/// is not a PNG.
pub fn encode_kitty_png(png: &[u8], cols: u16, rows: u16, image_id: u32) -> Result<String, String> {
    if !is_png(png) {
        return Err("kitty graphics previews need a PNG".into());
    }
    let payload = b64encode(png);
    let last = payload.len().div_ceil(KITTY_CHUNK).saturating_sub(1);
    let mut out = String::with_capacity(payload.len() + (last + 1) * 64);
    for (n, chunk) in payload.as_bytes().chunks(KITTY_CHUNK).enumerate() {
        if n == 0 {
            let more = u8::from(last > 0);
            out.push_str(&format!(
                "\x1b_Ga=T,f=100,i={image_id},c={cols},r={rows},q=2,C=1,m={more};"
            ));
        } else {
            let more = u8::from(n < last);
            out.push_str(&format!("\x1b_Gm={more};"));
        }
        // Base64 is ASCII, so chunk boundaries are char boundaries.
        out.push_str(&String::from_utf8_lossy(chunk));
        out.push_str("\x1b\\");
    }
    Ok(out)
}

/// Delete (free) the kitty image placed under `image_id`: the
/// clear-on-close counterpart of [`encode_kitty_png`].
pub fn kitty_delete(image_id: u32) -> String {
    format!("\x1b_Ga=d,d=I,i={image_id},q=2\x1b\\")
}

/// iTerm2 `OSC 1337` inline image, `<cols>`×`<rows>` cells with the
/// aspect ratio preserved. Works for PNG, JPEG, GIF and WebP alike
/// (the terminal sniffs the format).
pub fn encode_iterm2(data: &[u8], cols: u16, rows: u16) -> String {
    format!(
        "\x1b]1337;File=inline=1;size={};width={cols};height={rows};preserveAspectRatio=1:{}\x07",
        data.len(),
        b64encode(data)
    )
}

/// The pixel size the sixel preview of a `w`×`h` source takes under
/// `max_px`: scaled down with the aspect ratio preserved so the width
/// fits `min(max_px.0, 320)` and the height `min(max_px.1, 180)` (both
/// sides by the same factor, rounded up), never scaled up.
pub fn sixel_px(w: u32, h: u32, max_px: (u32, u32)) -> (u32, u32) {
    fit_within(
        w.max(1),
        h.max(1),
        max_px.0.clamp(1, 320),
        max_px.1.clamp(1, 180),
    )
}

/// The size of a `w`×`h` image scaled uniformly down until each side
/// fits its cap, rounding up so the box always covers the drawing. The
/// second pass only shrinks, so the first pass stays valid.
fn fit_within(w: u32, h: u32, cap_w: u32, cap_h: u32) -> (u32, u32) {
    let (mut ow, mut oh) = (w, h);
    if ow > cap_w {
        oh = ceil_div(u64::from(oh) * u64::from(cap_w), u64::from(ow)) as u32;
        ow = cap_w;
    }
    if oh > cap_h {
        ow = ceil_div(u64::from(ow) * u64::from(cap_h), u64::from(oh)) as u32;
        oh = cap_h;
    }
    (ow, oh)
}

fn ceil_div(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

/// Sixel: decode `png` (a minimal pure-Rust PNG decoder over flate2:
/// bit depth 8, non-interlaced, color types 0 gray, 2 RGB, 3 indexed
/// with `PLTE` and optional `tRNS` alpha, 4 gray+alpha, 6 RGBA),
/// scale it to [`sixel_px`] with a box filter, quantize each pixel to
/// the nearest of the 216-color cube {0,51,102,153,204,255} (xterm
/// registers 16–231) and emit `\x1bP"1;1;<w>;<h>` … `\x1b\\` with one
/// `#<idx>;2;<r>;<g>;<b>` definition per used register. `Err` carries
/// a one-line user-facing reason for anything the decoder refuses.
pub fn encode_sixel_png(png: &[u8], max_px: (u32, u32)) -> Result<String, String> {
    let img = decode_png(png)?;
    let (w, h) = sixel_px(img.w, img.h, max_px);
    let px = box_downscale(&img, w, h);
    // Register index per pixel; 0 marks a transparent pixel.
    let mut regs: Vec<u8> = Vec::new();
    let mut idx: Vec<u8> = Vec::with_capacity((w * h) as usize);
    for p in px.chunks(4) {
        if p[3] == 0 {
            idx.push(0);
            continue;
        }
        let reg = 16 + 36 * cube(p[0]) + 6 * cube(p[1]) + cube(p[2]);
        if !regs.contains(&reg) {
            regs.push(reg);
        }
        idx.push(reg);
    }
    regs.sort_unstable();

    let (w, h) = (w as usize, h as usize);
    let mut out = format!("\x1bP\"1;1;{w};{h}");
    for reg in &regs {
        let n = usize::from(reg - 16);
        // Register components are percentages: v·100/255.
        out.push_str(&format!(
            "#{reg};2;{};{};{}",
            (n / 36) * 20,
            (n / 6 % 6) * 20,
            (n % 6) * 20
        ));
    }
    for (band, band_idx) in idx.chunks(w * 6).enumerate() {
        if band > 0 {
            out.push('-');
        }
        let used: Vec<u8> = regs
            .iter()
            .copied()
            .filter(|reg| band_idx.contains(reg))
            .collect();
        for (n, reg) in used.iter().enumerate() {
            if n > 0 {
                out.push('$');
            }
            out.push('#');
            out.push_str(&reg.to_string());
            let mut x = 0;
            while x < w {
                let ch = sixel_char(band_idx, w, x, *reg);
                let mut run = 1;
                while x + run < w && sixel_char(band_idx, w, x + run, *reg) == ch {
                    run += 1;
                }
                if run >= 2 {
                    out.push('!');
                    out.push_str(&run.to_string());
                }
                out.push(ch);
                x += run;
            }
        }
    }
    out.push_str("\x1b\\");
    Ok(out)
}

/// The sixel character for column `x` of a band: bit `k` (least
/// significant = top row) set where pixel (x, k) has register `reg`.
fn sixel_char(band: &[u8], w: usize, x: usize, reg: u8) -> char {
    let mut bits = 0u8;
    for k in 0..6 {
        if band.get(k * w + x) == Some(&reg) {
            bits |= 1 << k;
        }
    }
    char::from(b'?' + bits)
}

/// Nearest level of {0,51,102,153,204,255}, as an index 0–5.
fn cube(v: u8) -> u8 {
    ((u16::from(v) * 5 + 127) / 255) as u8
}

fn is_png(d: &[u8]) -> bool {
    d.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a])
}

// ── PNG decoding ──────────────────────────────────────────────────

/// The largest source the sixel decoder accepts, in pixels.
const MAX_PIXELS: u64 = 24 * 1024 * 1024;

#[derive(Debug)]
struct DecodedPng {
    w: u32,
    h: u32,
    /// RGBA8, `w*h*4` bytes, row-major.
    rgba: Vec<u8>,
}

fn decode_png(png: &[u8]) -> Result<DecodedPng, String> {
    if !is_png(png) {
        return Err("sixel previews need a PNG".into());
    }
    let mut rest = png.get(8..).unwrap_or(&[]);
    let mut ihdr: Option<&[u8]> = None;
    let mut plte: &[u8] = &[];
    let mut trns: &[u8] = &[];
    let mut idat: Vec<u8> = Vec::new();
    while rest.len() >= 12 {
        let len = usize::try_from(be32(rest)).map_err(|_| "PNG chunk is too large")?;
        let data = rest.get(8..8 + len).ok_or("truncated PNG")?;
        match rest.get(4..8) {
            Some(b"IHDR") => ihdr = Some(data),
            Some(b"PLTE") => plte = data,
            Some(b"tRNS") => trns = data,
            Some(b"IDAT") => idat.extend_from_slice(data),
            Some(b"IEND") => break,
            _ => {}
        }
        rest = rest.get(len + 12..).unwrap_or(&[]);
    }
    let ihdr = ihdr.filter(|h| h.len() >= 13).ok_or("bad PNG header")?;
    let w = be32(ihdr);
    let h = be32(ihdr.get(4..).unwrap_or(&[0; 4]));
    if w == 0 || h == 0 {
        return Err("empty PNG".into());
    }
    if u64::from(w) * u64::from(h) > MAX_PIXELS {
        return Err("PNG too large for a sixel preview".into());
    }
    if ihdr[8] != 8 {
        return Err("sixel previews need an 8-bit PNG".into());
    }
    if ihdr[12] != 0 {
        return Err("sixel previews need a non-interlaced PNG".into());
    }
    let ctype = ihdr[9];
    let channels = match ctype {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Err("unsupported PNG color type".into()),
    };
    if ctype == 3 && plte.len() < 3 {
        return Err("indexed PNG has no palette".into());
    }
    let mut raw = Vec::new();
    ZlibDecoder::new(idat.as_slice())
        .read_to_end(&mut raw)
        .map_err(|_| "PNG image data is corrupt".to_string())?;
    let (w, h) = (w as usize, h as usize);
    let stride = w * channels;
    if raw.len() < h * (stride + 1) {
        return Err("PNG image data is corrupt".into());
    }
    unfilter(&mut raw, h, stride, channels)?;
    let mut rgba = Vec::with_capacity(w * h * 4);
    for line in raw.chunks_exact(stride + 1).take(h) {
        for p in line[1..].chunks_exact(channels) {
            match ctype {
                0 => rgba.extend_from_slice(&[p[0], p[0], p[0], 255]),
                2 => rgba.extend_from_slice(&[p[0], p[1], p[2], 255]),
                3 => {
                    let i = usize::from(p[0]) * 3;
                    let a = trns.get(usize::from(p[0])).copied().unwrap_or(255);
                    rgba.extend_from_slice(&[
                        plte.get(i).copied().unwrap_or(0),
                        plte.get(i + 1).copied().unwrap_or(0),
                        plte.get(i + 2).copied().unwrap_or(0),
                        a,
                    ]);
                }
                4 => rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]]),
                _ => rgba.extend_from_slice(p),
            }
        }
    }
    Ok(DecodedPng {
        w: w as u32,
        h: h as u32,
        rgba,
    })
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Undo the per-scanline filters (0 None, 1 Sub, 2 Up, 3 Average,
/// 4 Paeth) in place over the packed `h * (stride + 1)` layout.
fn unfilter(raw: &mut [u8], h: usize, stride: usize, channels: usize) -> Result<(), String> {
    for y in 0..h {
        let start = y * (stride + 1);
        let ft = raw[start];
        let (before, rest) = raw.split_at_mut(start + 1);
        let cur = &mut rest[..stride];
        let prev: &[u8] = if y == 0 {
            &[]
        } else {
            &before[start - stride..start]
        };
        let above = |i: usize| prev.get(i).copied().unwrap_or(0);
        match ft {
            0 => {}
            1 => {
                for i in channels..stride {
                    cur[i] = cur[i].wrapping_add(cur[i - channels]);
                }
            }
            2 => {
                for (c, a) in cur.iter_mut().zip(prev) {
                    *c = c.wrapping_add(*a);
                }
            }
            3 => {
                for i in 0..stride {
                    let l = if i >= channels { cur[i - channels] } else { 0 };
                    let a = above(i);
                    cur[i] = cur[i].wrapping_add(((u16::from(l) + u16::from(a)) / 2) as u8);
                }
            }
            4 => {
                for i in 0..stride {
                    let l = if i >= channels { cur[i - channels] } else { 0 };
                    let a = above(i);
                    let c = if i >= channels {
                        above(i - channels)
                    } else {
                        0
                    };
                    cur[i] = cur[i].wrapping_add(paeth(l, a, c));
                }
            }
            _ => return Err("PNG image data is corrupt".into()),
        }
    }
    Ok(())
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Area-average `img` down to `w`×`h` (never up). Alpha-weighted, so
/// transparent reads as black.
fn box_downscale(img: &DecodedPng, w: u32, h: u32) -> Vec<u8> {
    let (sw, sh) = (u64::from(img.w), u64::from(img.h));
    if sw == u64::from(w) && sh == u64::from(h) {
        return img.rgba.clone();
    }
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..u64::from(h) {
        let (y0, y1) = (y * sh / u64::from(h), (y + 1) * sh / u64::from(h));
        for x in 0..u64::from(w) {
            let (x0, x1) = (x * sw / u64::from(w), (x + 1) * sw / u64::from(w));
            let (mut sum, mut wa, mut a) = ([0u64; 3], 0u64, 0u64);
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = &img.rgba[(sy * sw + sx) as usize * 4..][..4];
                    let alpha = u64::from(p[3]);
                    for c in 0..3 {
                        sum[c] += u64::from(p[c]) * alpha;
                    }
                    wa += alpha;
                    a += alpha;
                }
            }
            let n = (x1 - x0) * (y1 - y0);
            let px = if wa == 0 {
                [0; 3]
            } else {
                sum.map(|s| ((s + wa / 2) / wa) as u8)
            };
            out.extend_from_slice(&[px[0], px[1], px[2], (a / n) as u8]);
        }
    }
    out
}

/// Cells `(cols, rows)` a preview of `w`×`h` pixels takes in a box at
/// most `max_cols`×`max_rows`. Kitty and iTerm2 scale the image, so
/// the box is a nominal 10×20 px cell, scaled down uniformly to fit
/// the max (never up); sixel is real pixels: [`sixel_px`] under
/// `(max_cols·8, max_rows·16)` (the smallest common cell, so the
/// reserved box always covers the drawing), ceil-divided by 8 and 16.
/// At least 1×1. `None` protocol → (0, 0).
pub fn preview_cells(
    protocol: ImageProtocol,
    w: u32,
    h: u32,
    max_cols: u16,
    max_rows: u16,
) -> (u16, u16) {
    let (mc, mr) = (u32::from(max_cols), u32::from(max_rows));
    let (cols, rows) = match protocol {
        ImageProtocol::None => return (0, 0),
        ImageProtocol::Sixel => {
            let (pw, ph) = sixel_px(w, h, (mc * 8, mr * 16));
            (pw.div_ceil(8), ph.div_ceil(16))
        }
        ImageProtocol::Kitty | ImageProtocol::ITerm2 => fit_within(
            w.max(1).div_ceil(10),
            h.max(1).div_ceil(20),
            mc.max(1),
            mr.max(1),
        ),
    };
    (
        cols.clamp(1, mc.max(1)) as u16,
        rows.clamp(1, mr.max(1)) as u16,
    )
}

/// Encode `data` for `protocol`: `None` → `Err("no inline preview
/// protocol")`. Kitty and Sixel need PNG bytes, iTerm2 takes any of
/// the four formats. `cells` is the kitty/iTerm2 box; sixel draws at
/// `(max_cols·8, max_rows·16)` px.
pub fn encode_inline(
    protocol: ImageProtocol,
    data: &[u8],
    cells: (u16, u16),
    max_cols: u16,
    max_rows: u16,
    image_id: u32,
) -> Result<String, String> {
    match protocol {
        ImageProtocol::None => Err("no inline preview protocol".into()),
        ImageProtocol::Kitty => encode_kitty_png(data, cells.0, cells.1, image_id),
        ImageProtocol::ITerm2 => Ok(encode_iterm2(data, cells.0, cells.1)),
        ImageProtocol::Sixel => {
            encode_sixel_png(data, (u32::from(max_cols) * 8, u32::from(max_rows) * 16))
        }
    }
}

/// Pixel dimensions from the header only: PNG (`IHDR`), JPEG (the
/// first SOF marker), GIF (logical screen descriptor), WebP (`VP8`,
/// `VP8L` or `VP8X`). `None` when unrecognized.
pub fn image_dimensions(data: &[u8]) -> Option<(u32, u32)> {
    let u16le = |i: usize| Some(u16::from_le_bytes([*data.get(i)?, *data.get(i + 1)?]));
    if is_png(data) {
        let ihdr = data.get(16..29)?;
        return Some((be32(ihdr), be32(ihdr.get(4..)?)));
    }
    if data.starts_with(b"GIF") {
        return Some((u32::from(u16le(6)?), u32::from(u16le(8)?)));
    }
    if data.starts_with(b"\xff\xd8") {
        let mut i = 2;
        while data.get(i) == Some(&0xff) {
            let marker = *data.get(i + 1)?;
            // Fill bytes; standalone markers (RSTn, SOI, EOI, TEM) carry no length.
            if marker == 0xff {
                i += 1;
                continue;
            }
            if (0xd0..=0xd9).contains(&marker) || marker == 0x01 {
                i += 2;
                continue;
            }
            let len = usize::from(u16::from_be_bytes([*data.get(i + 2)?, *data.get(i + 3)?]));
            let is_sof = matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc);
            if is_sof {
                let h = u16::from_be_bytes([*data.get(i + 5)?, *data.get(i + 6)?]);
                let w = u16::from_be_bytes([*data.get(i + 7)?, *data.get(i + 8)?]);
                return Some((u32::from(w), u32::from(h)));
            }
            i += 2 + len;
        }
        return None;
    }
    if data.get(0..4) == Some(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        return match data.get(12..16)? {
            b"VP8 " => {
                // Simple lossy: 3-byte frame tag, 3-byte start code, 14-bit sizes.
                let d = &data[20..];
                let w = usize::from(u16le(26)?) & 0x3fff;
                let h = usize::from(u16le(28)?) & 0x3fff;
                let _ = d;
                Some((w as u32, h as u32))
            }
            b"VP8L" => {
                let bits = u32::from_le_bytes([
                    *data.get(21)?,
                    *data.get(22)?,
                    *data.get(23)?,
                    *data.get(24)?,
                ]);
                Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
            }
            b"VP8X" => {
                let w = u32::from(*data.get(24)?)
                    | u32::from(*data.get(25)?) << 8
                    | u32::from(*data.get(26)?) << 16;
                let h = u32::from(*data.get(27)?)
                    | u32::from(*data.get(28)?) << 8
                    | u32::from(*data.get(29)?) << 16;
                Some((w + 1, h + 1))
            }
            _ => None,
        };
    }
    None
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 (with padding) — `ka_protocol::ImagePart.data` is
/// base64.
pub fn b64encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = u32::from_be_bytes([0, b[0], b[1], b[2]]);
        out.push(B64[(n >> 18) as usize] as char);
        out.push(B64[(n >> 12 & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64[(n >> 6 & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Decode base64: tolerates missing padding and whitespace; `Err` on
/// other characters.
pub fn b64decode(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for ch in text.chars() {
        if ch.is_whitespace() || ch == '=' {
            continue;
        }
        let v = B64
            .iter()
            .position(|&c| c as char == ch)
            .ok_or("attachment is not valid base64")?;
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    if bits >= 6 {
        return Err("attachment is not valid base64".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::collections::HashMap;
    use std::io::Write;

    use ImagePreviewMode as M;
    use ImageProtocol as P;
    use flate2::{Compression, write::ZlibEncoder};

    use super::*;

    fn env<'a>(table: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let table: HashMap<&str, &str> = table.iter().copied().collect();
        move |k| table.get(k).map(|v| v.to_string())
    }

    #[test]
    fn explicit_modes_force_their_protocol() {
        for (mode, want) in [
            (M::Kitty, P::Kitty),
            (M::Iterm2, P::ITerm2),
            (M::Sixel, P::Sixel),
            (M::Off, P::None),
        ] {
            assert_eq!(detect_protocol(mode, false, env(&[])), want);
            // The environment never overrides an explicit mode.
            assert_eq!(
                detect_protocol(mode, false, env(&[("TERM", "xterm-256color")])),
                want
            );
        }
        assert_eq!(
            detect_protocol(M::Kitty, false, env(&[("TERM", "xterm-256color")])),
            P::Kitty
        );
    }

    #[test]
    fn plain_mode_disables_every_mode() {
        for mode in [M::Auto, M::Kitty, M::Iterm2, M::Sixel, M::Off] {
            assert_eq!(
                detect_protocol(mode, true, env(&[("TERM", "xterm-kitty")])),
                P::None
            );
        }
    }

    #[test]
    fn auto_detects_kitty_signals() {
        for table in [
            &[("KITTY_WINDOW_ID", "1")][..],
            &[("TERM", "xterm-kitty")][..],
            &[("GHOSTTY_RESOURCES_DIR", "/opt")][..],
            &[("TERM_PROGRAM", "ghostty")][..],
            &[("TERM_PROGRAM", "wezterm")][..],
            &[("TERM_PROGRAM", "Konsole")][..],
        ] {
            assert_eq!(
                detect_protocol(M::Auto, false, env(table)),
                P::Kitty,
                "{table:?}"
            );
        }
    }

    #[test]
    fn auto_detects_iterm2_signals() {
        for table in [
            &[("TERM_PROGRAM", "iTerm.app")][..],
            &[("TERM_PROGRAM", "Mintty")][..],
            &[("LC_TERMINAL", "iTerm2")][..],
        ] {
            assert_eq!(
                detect_protocol(M::Auto, false, env(table)),
                P::ITerm2,
                "{table:?}"
            );
        }
    }

    #[test]
    fn auto_detects_sixel_signals() {
        for table in [
            &[("TERM", "xterm-256color-sixel")][..],
            &[("TERM", "mlterm")][..],
            &[("TERM", "yaft")][..],
            &[("TERM_PROGRAM", "foot")][..],
            &[("TERM_PROGRAM", "BlackBox")][..],
        ] {
            assert_eq!(
                detect_protocol(M::Auto, false, env(table)),
                P::Sixel,
                "{table:?}"
            );
        }
    }

    #[test]
    fn auto_unknown_and_precedence() {
        assert_eq!(detect_protocol(M::Auto, false, env(&[])), P::None);
        assert_eq!(
            detect_protocol(M::Auto, false, env(&[("TERM", "xterm-256color")])),
            P::None
        );
        // Empty values are unset.
        assert_eq!(
            detect_protocol(M::Auto, false, env(&[("TERM_PROGRAM", "")])),
            P::None
        );
        // Kitty beats a sixel TERM; iTerm2 beats sixel.
        assert_eq!(
            detect_protocol(
                M::Auto,
                false,
                env(&[("TERM", "xterm-sixel"), ("KITTY_WINDOW_ID", "7")])
            ),
            P::Kitty
        );
        assert_eq!(
            detect_protocol(
                M::Auto,
                false,
                env(&[("TERM", "sixel"), ("TERM_PROGRAM", "iTerm.app")])
            ),
            P::ITerm2
        );
    }

    // ── kitty / iTerm2 ────────────────────────────────────────────

    fn big_png(n: usize) -> Vec<u8> {
        let mut v = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        v.extend(std::iter::repeat_n(0xab, n));
        v
    }

    #[test]
    fn kitty_short_payload_is_one_command() {
        let s = encode_kitty_png(&big_png(10), 4, 2, 3).unwrap();
        assert!(s.starts_with("\x1b_Ga=T,f=100,i=3,c=4,r=2,q=2,C=1,m=0;"));
        assert!(s.ends_with("\x1b\\"));
        assert_eq!(s.matches("\x1b_G").count(), 1);
    }

    #[test]
    fn kitty_chunks_of_4096() {
        let png = big_png(4000); // ~5336 base64 chars
        let s = encode_kitty_png(&png, 4, 2, 9).unwrap();
        assert!(s.starts_with("\x1b_Ga=T,f=100,i=9,c=4,r=2,q=2,C=1,m=1;"));
        let parts: Vec<&str> = s.split("\x1b\\").filter(|p| !p.is_empty()).collect();
        assert_eq!(parts.len(), 2);
        let body0 = parts[0].split_once(';').unwrap().1;
        assert_eq!(body0.len(), KITTY_CHUNK);
        assert!(parts[1].starts_with("\x1b_Gm=0;"));
        assert_eq!(s.matches("\x1b\\").count(), 2);
        let payload: String = [body0, parts[1].split_once(';').unwrap().1].concat();
        assert_eq!(b64decode(&payload).unwrap(), png);
        for key in ["a=T", "f=100", "i=9", "c=4", "r=2", "q=2", "C=1"] {
            assert!(s.contains(key), "{key}");
        }
    }

    #[test]
    fn kitty_many_chunks_and_delete() {
        let png = big_png(9000);
        let s = encode_kitty_png(&png, 1, 1, 1).unwrap();
        let cmds: Vec<&str> = s.split("\x1b\\").filter(|p| !p.is_empty()).collect();
        assert_eq!(cmds.len(), 3);
        assert!(cmds[1].starts_with("\x1b_Gm=1;"));
        assert!(cmds[2].starts_with("\x1b_Gm=0;"));
        assert_eq!(cmds[1].len(), "\x1b_Gm=1;".len() + KITTY_CHUNK);
        let payload: String = cmds
            .iter()
            .map(|c| c.split_once(';').unwrap().1.to_string())
            .collect();
        assert_eq!(b64decode(&payload).unwrap(), png);
        assert_eq!(kitty_delete(42), "\x1b_Ga=d,d=I,i=42,q=2\x1b\\");
    }

    #[test]
    fn kitty_rejects_non_png() {
        assert!(encode_kitty_png(b"GIF89a", 1, 1, 1).is_err());
        assert_eq!(
            encode_inline(P::Kitty, b"jpeg", (1, 1), 1, 1, 1).unwrap_err(),
            "kitty graphics previews need a PNG"
        );
    }

    #[test]
    fn iterm2_exact_framing() {
        let s = encode_iterm2(b"hello", 7, 3);
        assert_eq!(
            s,
            format!(
                "\x1b]1337;File=inline=1;size=5;width=7;height=3;preserveAspectRatio=1:{}\x07",
                b64encode(b"hello")
            )
        );
        assert_eq!(
            encode_iterm2(b"hi", 1, 1),
            "\x1b]1337;File=inline=1;size=2;width=1;height=1;preserveAspectRatio=1:aGk=\x07"
        );
    }

    // ── PNG builder ───────────────────────────────────────────────

    fn crc_table() -> Vec<u32> {
        (0..256)
            .map(|n| {
                let mut c = n;
                for _ in 0..8 {
                    c = if c & 1 == 0 {
                        0xedb8_8320 ^ (c >> 1)
                    } else {
                        c >> 1
                    };
                }
                c
            })
            .collect()
    }

    fn crc32(parts: &[&[u8]]) -> u32 {
        let table = crc_table();
        let mut c = !0u32;
        for part in parts {
            for &b in *part {
                c = table[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
            }
        }
        !c
    }

    fn chunk(out: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32(&[kind, data]).to_be_bytes());
    }

    fn zlib(data: &[u8]) -> Vec<u8> {
        let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
        e.write_all(data).unwrap();
        e.finish().unwrap()
    }

    fn ihdr(w: u32, h: u32, ctype: u8) -> Vec<u8> {
        let mut d = vec![0; 13];
        d[0..4].copy_from_slice(&w.to_be_bytes());
        d[4..8].copy_from_slice(&h.to_be_bytes());
        d[8] = 8;
        d[9] = ctype;
        d
    }

    /// RGBA8 → the sample bytes of `ctype` (indices for type 3 come
    /// from the red channel).
    fn samples(ctype: u8, rgba: &[u8]) -> Vec<u8> {
        let mut s = Vec::new();
        for p in rgba.chunks(4) {
            match ctype {
                0 => s.push(p[0]),
                2 => s.extend_from_slice(&p[..3]),
                3 => s.push(p[0]),
                4 => s.extend_from_slice(&p[..2]),
                _ => s.extend_from_slice(p),
            }
        }
        s
    }

    /// Filtered (or filter-0) scanlines: `filter` applied to every row.
    fn scanlines(ctype: u8, w: u32, h: u32, rgba: &[u8], filter: u8) -> Vec<u8> {
        let (bpp, sw) = (samples(ctype, &rgba[..4]).len(), samples(ctype, rgba));
        let w = w as usize;
        let mut out = Vec::new();
        let paeth = |a: u8, b: u8, c: u8| -> u8 {
            let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
            let p = a + b - c;
            let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
            (if pa <= pb && pa <= pc {
                a
            } else if pb <= pc {
                b
            } else {
                c
            }) as u8
        };
        for y in 0..h as usize {
            let row = &sw[y * w * bpp..][..w * bpp];
            let zeros = vec![0u8; w * bpp];
            let prev: &[u8] = if y == 0 {
                &zeros
            } else {
                &sw[(y - 1) * w * bpp..][..w * bpp]
            };
            out.push(filter);
            for i in 0..row.len() {
                let l = if i >= bpp { row[i - bpp] } else { 0 };
                let a = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                out.push(match filter {
                    1 => row[i].wrapping_sub(l),
                    2 => row[i].wrapping_sub(a),
                    3 => row[i].wrapping_sub(((u16::from(l) + u16::from(a)) / 2) as u8),
                    4 => row[i].wrapping_sub(paeth(l, a, c)),
                    _ => row[i],
                });
            }
        }
        out
    }

    fn png(ctype: u8, w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        png_filtered(ctype, w, h, rgba, 0, &[], &[])
    }

    fn png_filtered(
        ctype: u8,
        w: u32,
        h: u32,
        rgba: &[u8],
        filter: u8,
        plte: &[u8],
        trns: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        chunk(&mut out, b"IHDR", &ihdr(w, h, ctype));
        if ctype == 3 {
            chunk(&mut out, b"PLTE", plte);
            if !trns.is_empty() {
                chunk(&mut out, b"tRNS", trns);
            }
        }
        // An ancillary chunk the decoder must skip.
        chunk(&mut out, b"gAMA", &[0, 0, 0x00, 0x00]);
        let z = zlib(&scanlines(ctype, w, h, rgba, filter));
        // Split IDAT to exercise concatenation.
        let (a, b) = z.split_at(z.len() / 2);
        chunk(&mut out, b"IDAT", a);
        chunk(&mut out, b"IDAT", b);
        chunk(&mut out, b"IEND", &[]);
        out
    }

    fn solid(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        rgb.iter()
            .chain(&[255])
            .cycle()
            .take((w * h * 4) as usize)
            .copied()
            .collect()
    }

    // ── PNG decoding ──────────────────────────────────────────────

    #[test]
    fn decodes_rgb_rgba_gray_ga() {
        let rgba: Vec<u8> = (0..16u8).collect();
        let d = decode_png(&png(6, 2, 2, &rgba)).unwrap();
        assert_eq!((d.w, d.h, d.rgba.as_slice()), (2, 2, rgba.as_slice()));
        let d = decode_png(&png(2, 2, 2, &rgba)).unwrap();
        assert_eq!(
            d.rgba,
            vec![0, 1, 2, 255, 4, 5, 6, 255, 8, 9, 10, 255, 12, 13, 14, 255]
        );
        let d = decode_png(&png(0, 4, 1, &rgba)).unwrap();
        assert_eq!(
            d.rgba,
            vec![0, 0, 0, 255, 4, 4, 4, 255, 8, 8, 8, 255, 12, 12, 12, 255]
        );
        let d = decode_png(&png(4, 2, 2, &rgba)).unwrap();
        assert_eq!(
            d.rgba,
            vec![0, 0, 0, 1, 4, 4, 4, 5, 8, 8, 8, 9, 12, 12, 12, 13]
        );
    }

    #[test]
    fn decodes_indexed_with_trns() {
        let plte: Vec<u8> = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255]]
            .iter()
            .flatten()
            .copied()
            .collect();
        let idx: Vec<u8> = [0, 1, 2].iter().flat_map(|i| [*i, 0, 0, 255]).collect();
        let d = decode_png(&png_filtered(3, 3, 1, &idx, 0, &plte, &[255, 0])).unwrap();
        assert_eq!(d.rgba, vec![255, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255, 255]);
    }

    #[test]
    fn every_filter_round_trips() {
        let rgba: Vec<u8> = (0..=255u8).collect();
        for f in 0..5 {
            let d = decode_png(&png_filtered(6, 8, 8, &rgba, f, &[], &[])).unwrap();
            assert_eq!(d.rgba, rgba, "filter {f}");
            for ct in [0, 2, 4] {
                let d = decode_png(&png_filtered(ct, 4, 4, &rgba, f, &[], &[])).unwrap();
                assert_eq!(d.rgba.len(), 64, "filter {f} ctype {ct}");
            }
        }
    }

    #[test]
    fn decoder_refusals() {
        assert_eq!(
            decode_png(b"nope").unwrap_err(),
            "sixel previews need a PNG"
        );
        let mut p = png(2, 2, 1, &[0; 12]);
        p[24] = 16; // bit depth
        assert_eq!(
            decode_png(&p).unwrap_err(),
            "sixel previews need an 8-bit PNG"
        );
        p[24] = 8;
        p[28] = 1; // interlace
        assert_eq!(
            decode_png(&p).unwrap_err(),
            "sixel previews need a non-interlaced PNG"
        );
        p[28] = 0;
        p[25] = 7; // color type
        assert_eq!(decode_png(&p).unwrap_err(), "unsupported PNG color type");
        assert_eq!(
            decode_png(&png_filtered(3, 2, 1, &[0; 8], 0, &[], &[])).unwrap_err(),
            "indexed PNG has no palette"
        );
        // Corrupt zlib: every IDAT payload overwritten.
        let mut p = png(2, 1, 1, &[1, 2, 3, 255]);
        let ats: Vec<usize> = (4..p.len() - 4)
            .filter(|&i| &p[i..i + 4] == b"IDAT")
            .collect();
        for at in ats {
            let start = at + 4;
            let len = be32(&p[at - 4..]) as usize;
            p[start..start + len].fill(0xff);
        }
        assert_eq!(decode_png(&p).unwrap_err(), "PNG image data is corrupt");
        // Too many pixels.
        let mut p = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        chunk(&mut p, b"IHDR", &ihdr(6000, 5000, 2));
        assert_eq!(
            decode_png(&p).unwrap_err(),
            "PNG too large for a sixel preview"
        );
    }

    // ── sixel ─────────────────────────────────────────────────────

    #[test]
    fn sixel_px_caps_and_scales() {
        assert_eq!(sixel_px(1920, 1080, (320, 180)), (320, 180));
        assert_eq!(sixel_px(100, 50, (320, 180)), (100, 50));
        assert_eq!(sixel_px(400, 100, (320, 180)), (320, 80));
        assert_eq!(sixel_px(100, 400, (320, 180)), (45, 180));
        assert_eq!(sixel_px(640, 480, (1000, 1000)), (240, 180));
        assert_eq!(sixel_px(0, 0, (320, 180)), (1, 1));
    }

    #[test]
    fn sixel_two_by_two_is_one_band() {
        let s = encode_sixel_png(
            &png(
                2,
                2,
                2,
                &[
                    255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255,
                ],
            ),
            (320, 180),
        )
        .unwrap();
        assert!(s.starts_with("\x1bP\"1;1;2;2"));
        assert!(s.ends_with("\x1b\\"));
        assert!(!s.contains('-'));
        // Registers are defined in index order (blue 21 before red 196),
        // then selected per color; `$` separates the two colors.
        assert_eq!(
            s,
            "\x1bP\"1;1;2;2#21;2;0;0;100#196;2;100;0;0#21!2A$#196!2@\x1b\\"
        );
    }

    #[test]
    fn sixel_bands() {
        let s = encode_sixel_png(&png(2, 1, 13, &solid(1, 13, [10, 200, 10])), (320, 180)).unwrap();
        assert!(s.starts_with("\x1bP\"1;1;1;13"));
        assert_eq!(s.matches('-').count(), 2);
    }

    #[test]
    fn sixel_rle_solid() {
        let s = encode_sixel_png(&png(2, 64, 1, &solid(64, 1, [7, 7, 7])), (320, 180)).unwrap();
        assert_eq!(s.matches(";2;").count(), 1);
        assert!(s.contains("#16;2;0;0;0"), "{s:?}");
        assert!(s.contains("#16!64@"), "{s:?}");
    }

    #[test]
    fn sixel_gradient_uses_only_touched_registers() {
        let mut rgba = Vec::new();
        for x in 0..6u32 {
            rgba.extend_from_slice(&[(x * 51) as u8, 0, 0, 255]);
        }
        let s = encode_sixel_png(&png(2, 6, 1, &rgba), (320, 180)).unwrap();
        assert_eq!(s.matches(";2;").count(), 6);
        assert!(s.contains("#16;2;0;0;0") && s.contains("#196;2;100;0;0"));
    }

    #[test]
    fn sixel_box_average_downscale() {
        let s = encode_sixel_png(
            &png(
                2,
                2,
                2,
                &[
                    255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255,
                ],
            ),
            (1, 1),
        )
        .unwrap();
        // (128,0,128) is nearest the cube's 153 levels: register 16 + 36·3 + 3.
        assert!(s.starts_with("\x1bP\"1;1;1;1#127;2;60;0;60#127@"), "{s:?}");
    }

    #[test]
    fn sixel_skips_transparent() {
        let mut rgba = Vec::new();
        for _ in 0..6 {
            rgba.extend_from_slice(&[255, 0, 0, 255, 1, 2, 3, 0]);
        }
        let s = encode_sixel_png(&png(6, 6, 2, &rgba), (320, 180)).unwrap();
        // Only red is defined; the transparent columns are empty (`?`).
        assert_eq!(s, "\x1bP\"1;1;6;2#196;2;100;0;0#196B?B?B?\x1b\\");
    }

    // ── layout ────────────────────────────────────────────────────

    #[test]
    fn preview_cells_numbers() {
        assert_eq!(preview_cells(P::None, 1920, 1080, 60, 20), (0, 0));
        assert_eq!(preview_cells(P::Kitty, 1920, 1080, 60, 20), (60, 17));
        assert_eq!(preview_cells(P::ITerm2, 1920, 1080, 60, 20), (60, 17));
        assert_eq!(preview_cells(P::Kitty, 100, 50, 60, 20), (10, 3));
        assert_eq!(preview_cells(P::Kitty, 100, 50, 5, 20), (5, 2));
        assert_eq!(preview_cells(P::Sixel, 320, 180, 60, 20), (40, 12));
        assert_eq!(preview_cells(P::Sixel, 1920, 1080, 60, 20), (40, 12));
        assert_eq!(preview_cells(P::Sixel, 1, 1, 1, 1), (1, 1));
        assert_eq!(preview_cells(P::Kitty, 0, 0, 0, 0), (1, 1));
    }

    #[test]
    fn encode_inline_dispatch() {
        let png = png(2, 1, 1, &[1, 2, 3, 255]);
        assert!(
            encode_inline(P::Kitty, &png, (2, 1), 2, 1, 5)
                .unwrap()
                .starts_with("\x1b_Ga=T,f=100,i=5,c=2,r=1")
        );
        assert!(
            encode_inline(P::ITerm2, b"jpeg", (2, 1), 2, 1, 5)
                .unwrap()
                .starts_with("\x1b]1337;")
        );
        assert_eq!(
            encode_inline(P::Sixel, b"jpeg", (2, 1), 2, 1, 5).unwrap_err(),
            "sixel previews need a PNG"
        );
        assert!(
            encode_inline(P::Sixel, &png, (2, 1), 2, 1, 5)
                .unwrap()
                .starts_with("\x1bP\"1;1;1;1")
        );
        assert_eq!(
            encode_inline(P::None, &png, (1, 1), 1, 1, 5).unwrap_err(),
            "no inline preview protocol"
        );
    }

    #[test]
    fn image_dimensions_each_format() {
        assert_eq!(
            image_dimensions(&png(2, 321, 123, &vec![0; 321 * 123 * 4])),
            Some((321, 123))
        );
        // JPEG: APP0 then SOF0 (precision, height, width).
        let jpeg = [
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x0e, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xc0,
            0x00, 0x11, 8, 0x01, 0x20, 0x02, 0x58,
        ];
        assert_eq!(image_dimensions(&jpeg), Some((600, 288)));
        let sof2 = [
            0xff, 0xd8, 0xff, 0xdb, 0x00, 0x05, 0, 0, 0, 0xff, 0xc2, 0x00, 0x11, 8, 0, 9, 0, 7,
        ];
        assert_eq!(image_dimensions(&sof2), Some((7, 9)));
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&[0x20, 0x03, 0x58, 0x02]);
        assert_eq!(image_dimensions(&gif), Some((800, 600)));
        // WebP lossy (VP8 ): frame tag, start code 9d 01 2a, 14-bit width/height.
        let mut vp8 = b"RIFF\0\0\0\0WEBPVP8 \x10\0\0\0\x00\x00\x00\x9d\x01\x2a".to_vec();
        vp8.extend_from_slice(&[0x10, 0x02, 0x40, 0x01]);
        assert_eq!(image_dimensions(&vp8), Some((528, 320)));
        // WebP lossless (VP8L): signature then 14+14 bits of size-1.
        let mut vp8l = b"RIFF\0\0\0\0WEBPVP8L\x10\0\0\0\x2f".to_vec();
        vp8l.extend_from_slice(&((63u32) | (199u32) << 14).to_le_bytes());
        assert_eq!(image_dimensions(&vp8l), Some((64, 200)));
        // WebP extended (VP8X): 24-bit width-1, height-1.
        let mut vp8x = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\x00\0\0\0".to_vec();
        vp8x.extend_from_slice(&[0x0f, 0x01, 0x00, 0x2f, 0x00, 0x00]);
        assert_eq!(image_dimensions(&vp8x), Some((272, 48)));
        assert_eq!(image_dimensions(b""), None);
        assert_eq!(image_dimensions(b"RIFF\0\0\0\0WEBPICCP"), None);
    }

    #[test]
    fn base64_roundtrip_and_tolerance() {
        assert_eq!(b64encode(b""), "");
        assert_eq!(b64encode(b"f"), "Zg==");
        assert_eq!(b64encode(b"fo"), "Zm8=");
        assert_eq!(b64encode(b"foo"), "Zm9v");
        assert_eq!(b64encode(b"foobar"), "Zm9vYmFy");
        for n in 0..40 {
            let data: Vec<u8> = (0..n as u8).map(|b| b.wrapping_mul(37)).collect();
            assert_eq!(b64decode(&b64encode(&data)).unwrap(), data);
        }
        assert_eq!(b64decode("Zm9v YmFy\nZm9v").unwrap(), b"foobarfoo");
        assert_eq!(b64decode("Zg").unwrap(), b"f");
        assert_eq!(b64decode("Zm8").unwrap(), b"fo");
        assert_eq!(b64decode("Zm9vYmFy").unwrap(), b"foobar");
        assert!(b64decode("Zm9v*").is_err());
        assert!(b64decode("A").is_err());
    }
}
