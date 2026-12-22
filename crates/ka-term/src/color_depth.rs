//! Color at the depth the terminal can show.
//!
//! The palette is 24-bit. A terminal that cannot show 24-bit color
//! approximates every color on its own, each client by a different
//! rule, and that is how the palette loses its relationships on a
//! remote or a phone client: dim text stops reading as dim, surfaces
//! stop matching, accents drift together. So the terminal is asked
//! once what it can show, and every color is fitted to the nearest one
//! it shows exactly.

use std::sync::LazyLock;

use ratatui::style::{Color, Style};

/// How many colors the terminal shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Depth {
    /// 24-bit: the palette goes out as it is.
    TrueColor,
    /// xterm's 256: the sixteen system colors, a 6 by 6 by 6 cube and
    /// a 24-step gray ramp.
    TwoFiftySix,
    /// The sixteen ANSI colors, whatever the terminal's theme makes them.
    Sixteen,
    /// No color (`NO_COLOR`): crossterm strips every color escape, so
    /// a color that carried meaning is silently gone — on a dark
    /// terminal a dim ink vanishes, and a selection band drawn only as
    /// a background disappears. Text falls back to the terminal's own
    /// ink and its "dim" gray, every background is dropped, and the
    /// selection, drag and hover grounds come back as reverse video,
    /// which is not a color. Dim is never emitted: on a dark terminal
    /// it is the invisible trap.
    Mono,
}

/// What a terminal says about itself. `COLORTERM` announces 24-bit
/// color with `truecolor` or `24bit`, and a `TERM` from the `direct`
/// family (`xterm-direct`) does the same. A `TERM` naming `256color`
/// announces 256. Anything else gets the sixteen ANSI colors.
///
/// This is crossterm's rule with two gaps closed: that one ignored a
/// `256color` TERM whenever COLORTERM was set to anything at all, and
/// did not know `direct`. It reads the environment itself, so it
/// cannot be tried against a table; this can. The Windows variables
/// (`WT_SESSION`, `ConEmuANSI`, `ANSICON`) and `NO_COLOR` are read by
/// [`depth_from_env`].
pub fn depth_from(term: Option<&str>, colorterm: Option<&str>) -> Depth {
    depth_from_env(term, colorterm, None, None, None, None)
}

/// [`depth_from`] with the rest of what a terminal can say about
/// itself: `NO_COLOR` (any non-empty value asks for no color at all,
/// whatever the value), and the Windows terminals, which set no
/// useful `TERM`: Windows Terminal (`WT_SESSION`) has shown 24-bit
/// since its first release, ConEmu announces itself with
/// `ConEmuANSI=ON`, and ANSICON (`ANSICON` set) maps everything above
/// the first sixteen to the nearest of them, so it gets no more than
/// those sixteen — ka's own fit is closer than its fallback.
pub fn depth_from_env(
    term: Option<&str>,
    colorterm: Option<&str>,
    no_color: Option<&str>,
    wt_session: Option<&str>,
    conemu_ansi: Option<&str>,
    ansicon: Option<&str>,
) -> Depth {
    let set = |value: Option<&str>| value.is_some_and(|v| !v.is_empty());
    if set(no_color) {
        return Depth::Mono;
    }
    if set(ansicon) {
        return Depth::Sixteen;
    }
    let says = |value: Option<&str>, words: &[&str]| {
        value.is_some_and(|v| {
            let v = v.to_ascii_lowercase();
            words.iter().any(|word| v.contains(word))
        })
    };
    let conemu = matches!(conemu_ansi, Some(v) if v.eq_ignore_ascii_case("on") || v == "1");
    if says(colorterm, &["truecolor", "24bit"])
        || says(term, &["direct"])
        || set(wt_session)
        || conemu
    {
        Depth::TrueColor
    } else if says(term, &["256color"]) || says(colorterm, &["256"]) {
        Depth::TwoFiftySix
    } else {
        Depth::Sixteen
    }
}

/// This terminal's depth, read once.
pub fn terminal_depth() -> Depth {
    static DEPTH: LazyLock<Depth> = LazyLock::new(|| {
        let var = |name: &str| std::env::var(name).ok();
        depth_from_env(
            var("TERM").as_deref(),
            var("COLORTERM").as_deref(),
            var("NO_COLOR").as_deref(),
            var("WT_SESSION").as_deref(),
            var("ConEmuANSI").as_deref(),
            var("ANSICON").as_deref(),
        )
    });
    *DEPTH
}

/// The sixteen ANSI colors in xterm's own theme, in index order.
const ANSI_XTERM: [[u8; 3]; 16] = [
    [0, 0, 0],
    [205, 0, 0],
    [0, 205, 0],
    [205, 205, 0],
    [0, 0, 238],
    [205, 0, 205],
    [0, 205, 205],
    [229, 229, 229],
    [127, 127, 127],
    [255, 0, 0],
    [0, 255, 0],
    [255, 255, 0],
    [92, 92, 255],
    [255, 0, 255],
    [0, 255, 255],
    [255, 255, 255],
];

/// The same sixteen by index, in the classic escape form every
/// terminal with sixteen colors reads.
const ANSI: [Color; 16] = [
    Color::Black,
    Color::Red,
    Color::Green,
    Color::Yellow,
    Color::Blue,
    Color::Magenta,
    Color::Cyan,
    Color::Gray,
    Color::DarkGray,
    Color::LightRed,
    Color::LightGreen,
    Color::LightYellow,
    Color::LightBlue,
    Color::LightMagenta,
    Color::LightCyan,
    Color::White,
];

/// xterm's 256 colors: the sixteen above, a cube on six levels, a
/// gray ramp.
const fn xterm_256() -> [[u8; 3]; 256] {
    const LEVELS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let mut out = [[0u8; 3]; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = if i < 16 {
            ANSI_XTERM[i]
        } else if i < 232 {
            let c = i - 16;
            [LEVELS[c / 36], LEVELS[(c / 6) % 6], LEVELS[c % 6]]
        } else {
            let g = (8 + (i - 232) * 10) as u8;
            [g, g, g]
        };
        i += 1;
    }
    out
}

static XTERM_256: [[u8; 3]; 256] = xterm_256();

/// Below this lightness a color is a surface or a line, not a color
/// anyone reads: at sixteen colors it becomes the terminal's black.
/// Every surface and plain border in the palette sits under 0.35 and
/// the focus border, the darkest color that must stay one, at 0.61.
const DARK: f32 = 0.40;

/// A color in OKLab, a space where the distance between two colors
/// tracks how different they look, so that "the nearest color" means
/// what it should.
#[derive(Clone, Copy)]
struct Lab {
    l: f32,
    a: f32,
    b: f32,
}

impl Lab {
    fn of([r, g, b]: [u8; 3]) -> Self {
        fn linear(byte: u8) -> f32 {
            let c = f32::from(byte) / 255.0;
            if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        let (r, g, b) = (linear(r), linear(g), linear(b));
        let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_993 * b).cbrt();
        let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
        let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
        Self {
            l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
            a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
            b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
        }
    }

    fn distance_to(self, other: Self) -> f32 {
        (self.l - other.l).powi(2) + (self.a - other.a).powi(2) + (self.b - other.b).powi(2)
    }

    fn chroma(self) -> f32 {
        (self.a * self.a + self.b * self.b).sqrt()
    }
}

static LABS_256: LazyLock<[Lab; 256]> = LazyLock::new(|| XTERM_256.map(Lab::of));

/// The index in [`XTERM_256`] nearest `rgb`, among `pool`.
fn nearest(pool: &[Lab], rgb: [u8; 3]) -> usize {
    let query = Lab::of(rgb);
    pool.iter()
        .enumerate()
        .map(|(index, candidate)| (query.distance_to(*candidate), index))
        .min_by(|x, y| x.0.total_cmp(&y.0))
        .map_or(0, |(_, index)| index)
}

/// The ANSI entries that carry a hue: `Gray` (7) and `White` (15) are
/// lightness, and Black is the dark threshold.
const ANSI_CHROMATIC: [usize; 12] = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14];

/// Above this OKLab chroma a color is a hue, not a neutral.
const CHROMA_FLOOR: f32 = 0.06;

/// Below this OKLab lightness a neutral is the palette's quiet ink or
/// its lines: at [`Depth::Mono`] it becomes the terminal's own dim
/// gray. The palette's faint text sits at ~0.66 and its meta text,
/// which must stay at full strength, at ~0.73.
const MONO_DIM: f32 = 0.70;

/// The grounds that mark a row: the selection, the drag-selection band
/// and the hover lift. Under [`Depth::Mono`] they are not colors but
/// reverse video.
const HIGHLIGHT_GROUNDS: [Color; 3] = [
    crate::palette::SEL_BG,
    crate::palette::BG_SELECT,
    crate::palette::BG_HOVER,
];

/// The nearest ANSI color that carries a hue. A pale violet can sit a
/// hair closer to the terminal's gray than to cyan, but dropping the
/// hue reads worse than the extra distance.
fn nearest_chromatic(rgb: [u8; 3]) -> usize {
    let query = Lab::of(rgb);
    ANSI_CHROMATIC
        .iter()
        .copied()
        .min_by(|a, b| {
            query
                .distance_to(LABS_256[*a])
                .total_cmp(&query.distance_to(LABS_256[*b]))
        })
        .unwrap_or(ANSI_CHROMATIC[0])
}

impl Depth {
    /// The nearest color this depth shows exactly. A color already at
    /// or below this depth is left alone: reset, an ANSI color, a
    /// palette index this depth has.
    pub fn fit(self, color: Color) -> Color {
        if self == Self::Mono {
            return match color {
                Color::Rgb(r, g, b) => {
                    let lab = Lab::of([r, g, b]);
                    if lab.chroma() < CHROMA_FLOOR && lab.l < MONO_DIM {
                        Color::DarkGray
                    } else {
                        Color::Reset
                    }
                }
                // reset, an ANSI color and a palette index are no color
                // escape beyond what a monochrome terminal already shows
                other => other,
            };
        }
        match self.index(color) {
            Some(index) if index < 16 => ANSI[index],
            Some(index) => Color::Indexed(index as u8),
            None => color,
        }
    }

    /// A whole style at this depth: every color through [`Self::fit`].
    /// Under [`Depth::Mono`] no background survives the strip, so the
    /// backgrounds are dropped and a highlight ground turns into
    /// `REVERSED` — the selection stays visible without a color — and
    /// `DIM` is removed rather than passed on.
    pub fn fit_style(self, style: ratatui::style::Style) -> ratatui::style::Style {
        use ratatui::style::Modifier;
        let mut out = Style {
            fg: style.fg.map(|c| self.fit(c)),
            bg: style.bg.map(|c| self.fit(c)),
            underline_color: style.underline_color.map(|c| self.fit(c)),
            add_modifier: style.add_modifier,
            sub_modifier: style.sub_modifier,
        };
        if self == Self::Mono {
            let highlighted = style.bg.is_some_and(|c| HIGHLIGHT_GROUNDS.contains(&c));
            out.bg = None;
            if highlighted {
                out.add_modifier |= Modifier::REVERSED;
            }
            out.add_modifier -= Modifier::DIM;
        }
        out
    }

    /// The palette index `color` becomes at this depth; `None` when it
    /// goes out as it is.
    fn index(self, color: Color) -> Option<usize> {
        if matches!(self, Self::TrueColor | Self::Mono) {
            return None;
        }
        let rgb = match color {
            Color::Rgb(r, g, b) => [r, g, b],
            // reset and the sixteen ANSI colors are already at every
            // depth, and so is a palette index this depth has
            Color::Indexed(n) if self == Self::TwoFiftySix || n < 16 => return None,
            Color::Indexed(n) => XTERM_256[usize::from(n)],
            _ => return None,
        };
        Some(match self {
            Self::Sixteen => {
                let query = Lab::of(rgb);
                if query.l < DARK {
                    0
                } else {
                    let index = nearest(&LABS_256[..16], rgb);
                    if query.chroma() > CHROMA_FLOOR && !ANSI_CHROMATIC.contains(&index) {
                        nearest_chromatic(rgb)
                    } else {
                        index
                    }
                }
            }
            _ => nearest(&LABS_256[..], rgb),
        })
    }
}

// ── terminal background (OSC 11 / COLORFGBG) ──────────────────────

/// The `OSC 11` background-color query (BEL-terminated, `q` style):
/// write it to the terminal and parse the reply with
/// [`parse_osc11_response`].
pub const OSC11_QUERY: &[u8] = b"\x1b]11;?\x07";

/// Parse `COLORFGBG` (`fg;bg`, e.g. `15;0`): `Some(true)` when the
/// background index says a light terminal (7 or 9..=15), `Some(false)`
/// when it says dark (0..=6 or 8), `None` when absent or unreadable.
/// Indexes above 15 carry no light/dark meaning.
pub fn colorfgbg_is_light(value: Option<&str>) -> Option<bool> {
    let (_, bg) = value?.rsplit_once(';')?;
    let bg = bg.trim().parse::<u8>().ok()?;
    match bg {
        0..=6 | 8 => Some(false),
        7 | 9..=15 => Some(true),
        _ => None,
    }
}

/// Parse an `OSC 11` background response: `\x1b]11;rgb:RRRR/GGGG/BBBB`
/// terminated by BEL (`\x07`) or ST (`\x1b\\`), or the bare `rgb:...`
/// payload. Each X11 component may carry 1–4 hex digits and is scaled to
/// the full 16-bit range (`f` → `ffff`). Malformed replies are `None`.
pub fn parse_osc11_response(response: &str) -> Option<(u16, u16, u16)> {
    let payload = if let Some(at) = response.find("\x1b]11;") {
        response.get(at + 5..)?
    } else if let Some(rest) = response.strip_prefix("]11;") {
        rest
    } else {
        response
    };
    // Cut at the first terminator; anything after it is not part of the reply.
    let end = payload
        .find('\x07')
        .into_iter()
        .chain(payload.find("\x1b\\"))
        .min()
        .unwrap_or(payload.len());
    let payload = payload.get(..end)?.trim();
    let bytes = payload.as_bytes();
    if bytes.len() < 4 || !bytes[..4].eq_ignore_ascii_case(b"rgb:") {
        return None;
    }
    let rest = payload.get(4..)?;
    let mut parts = rest.split('/');
    let r = scale_x11_component(parts.next()?)?;
    let g = scale_x11_component(parts.next()?)?;
    let b = scale_x11_component(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some((r, g, b))
}

fn scale_x11_component(part: &str) -> Option<u16> {
    if part.is_empty() || part.len() > 4 || !part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let value = u32::from_str_radix(part, 16).ok()?;
    let max = (1u32 << (4 * part.len())) - 1;
    Some(((value * 65535 + max / 2) / max) as u16)
}

/// Rec. 709 luminance > 0.5 on a 16-bit RGB triple: a light terminal
/// background.
pub fn is_light_rgb(r: u16, g: u16, b: u16) -> bool {
    let r = f64::from(r) / 65535.0;
    let g = f64::from(g) / 65535.0;
    let b = f64::from(b) / 65535.0;
    0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5
}

/// Whether an `OSC 11` background probe may run: an interactive
/// terminal on both ends, `NO_COLOR` unset (non-empty disables), and
/// not in `/plain`.
pub fn osc11_probe_allowed(
    no_color: Option<&str>,
    stdin_tty: bool,
    stdout_tty: bool,
    plain_mode: bool,
) -> bool {
    !plain_mode && stdin_tty && stdout_tty && no_color.is_none_or(|value| value.is_empty())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use ratatui::style::Modifier;

    /// Relative luminance, for the contrast between a text and its surface.
    fn luminance(rgb: [u8; 3]) -> f32 {
        fn linear(byte: u8) -> f32 {
            let c = f32::from(byte) / 255.0;
            if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        0.212_6 * linear(rgb[0]) + 0.715_2 * linear(rgb[1]) + 0.072_2 * linear(rgb[2])
    }

    fn contrast(text: [u8; 3], surface: [u8; 3]) -> f32 {
        let (a, b) = (luminance(text) + 0.05, luminance(surface) + 0.05);
        a.max(b) / a.min(b)
    }

    fn shown(depth: Depth, rgb: [u8; 3]) -> [u8; 3] {
        match depth.index(Color::Rgb(rgb[0], rgb[1], rgb[2])) {
            Some(index) => XTERM_256[index],
            None => rgb,
        }
    }

    const ACCENTS: [[u8; 3]; 8] = [
        [192, 163, 255],
        [252, 161, 105],
        [96, 211, 233],
        [239, 147, 217],
        [157, 214, 119],
        [236, 200, 101],
        [254, 133, 137],
        [124, 187, 252],
    ];

    #[test]
    fn depth_is_what_the_terminal_announces() {
        // the usual desktop
        assert_eq!(depth_from(None, Some("truecolor")), Depth::TrueColor);
        assert_eq!(
            depth_from(Some("xterm-256color"), Some("24bit")),
            Depth::TrueColor
        );
        assert_eq!(depth_from(Some("xterm-direct"), None), Depth::TrueColor);
        // 256 by either name, also beside a COLORTERM that says nothing useful
        assert_eq!(depth_from(Some("xterm-256color"), None), Depth::TwoFiftySix);
        assert_eq!(
            depth_from(Some("screen-256color"), Some("1")),
            Depth::TwoFiftySix
        );
        // a client that announces nothing gets the sixteen ANSI colors
        assert_eq!(depth_from(Some("xterm"), None), Depth::Sixteen);
        assert_eq!(depth_from(Some("screen"), None), Depth::Sixteen);
        assert_eq!(depth_from(Some("linux"), None), Depth::Sixteen);
        assert_eq!(depth_from(None, None), Depth::Sixteen);
    }

    #[test]
    fn depth_from_env_reads_no_color_and_the_windows_terminals() {
        // NO_COLOR: present and not empty, whatever the value
        assert_eq!(
            depth_from_env(None, None, Some("1"), None, None, None),
            Depth::Mono
        );
        assert_eq!(
            depth_from_env(None, None, Some("false"), None, None, None),
            Depth::Mono
        );
        // empty does not count
        assert_eq!(
            depth_from_env(None, None, Some(""), None, None, None),
            Depth::Sixteen
        );
        // Windows Terminal, ConEmu by termenv's rule
        assert_eq!(
            depth_from_env(None, None, None, Some("{guid}"), None, None),
            Depth::TrueColor
        );
        assert_eq!(
            depth_from_env(None, None, None, None, Some("ON"), None),
            Depth::TrueColor
        );
        assert_eq!(
            depth_from_env(None, None, None, None, Some("on"), None),
            Depth::TrueColor
        );
        assert_eq!(
            depth_from_env(None, None, None, None, Some("1"), None),
            Depth::TrueColor
        );
        assert_eq!(
            depth_from_env(None, None, None, None, Some("OFF"), None),
            Depth::Sixteen
        );
        assert_eq!(
            depth_from_env(None, None, None, Some(""), None, None),
            Depth::Sixteen
        );
        // ANSICON caps even a truecolor announcement
        assert_eq!(
            depth_from_env(None, Some("truecolor"), None, None, None, Some("x")),
            Depth::Sixteen
        );
        assert_eq!(
            depth_from_env(Some("xterm-256color"), None, None, None, None, Some("")),
            Depth::TwoFiftySix
        );
        // precedence: NO_COLOR over ANSICON over truecolor
        assert_eq!(
            depth_from_env(None, Some("truecolor"), Some("1"), None, None, Some("x")),
            Depth::Mono
        );
        // without the new variables this is `depth_from`
        for (term, colorterm) in [
            (Some("xterm-256color"), Some("truecolor")),
            (Some("screen"), Some("1")),
            (None, None),
            (Some("xterm-direct"), None),
        ] {
            assert_eq!(
                depth_from_env(term, colorterm, None, None, None, None),
                depth_from(term, colorterm)
            );
        }
    }

    const MONO_PALETTES: [(Color, Color); 7] = [
        (crate::palette::FAINT, Color::DarkGray),
        (crate::palette::BORDER, Color::DarkGray),
        (crate::palette::CHIP_FG, Color::DarkGray),
        (crate::palette::FG, Color::Reset),
        (crate::palette::STRONG, Color::Reset),
        (crate::palette::ACCENT, Color::Reset),
        (crate::palette::META, Color::Reset),
    ];

    #[test]
    fn mono_keeps_a_dim_neutral_and_reset_the_rest() {
        for (color, want) in MONO_PALETTES {
            assert_eq!(Depth::Mono.fit(color), want, "{color:?}");
        }
        assert_eq!(Depth::Mono.fit(Color::Reset), Color::Reset);
        assert_eq!(Depth::Mono.fit(Color::Red), Color::Red);
        assert_eq!(Depth::Mono.fit(Color::Indexed(203)), Color::Indexed(203));
        for color in [Color::Rgb(1, 2, 3), Color::White, Color::Indexed(1)] {
            assert_eq!(Depth::TrueColor.fit(color), color);
        }
    }

    #[test]
    fn mono_style_drops_backgrounds_and_reverses_the_highlights() {
        for ground in [
            crate::palette::SEL_BG,
            crate::palette::BG_SELECT,
            crate::palette::BG_HOVER,
        ] {
            let out = Depth::Mono.fit_style(
                Style::new()
                    .fg(crate::palette::SEL_FG)
                    .bg(ground)
                    .add_modifier(Modifier::BOLD),
            );
            assert_eq!(out.bg, None);
            assert!(out.add_modifier.contains(Modifier::REVERSED), "{ground:?}");
            assert!(out.add_modifier.contains(Modifier::BOLD));
            assert_eq!(out.fg, Some(Color::Reset));
        }
        // a surface is just dropped, and dim never comes out
        let plain = Depth::Mono.fit_style(
            Style::new()
                .bg(crate::palette::BG)
                .fg(crate::palette::FAINT)
                .add_modifier(Modifier::DIM),
        );
        assert_eq!(plain.bg, None);
        assert!(!plain.add_modifier.contains(Modifier::DIM));
        assert_eq!(plain.fg, Some(Color::DarkGray));
        // true color returns the style as it is; fewer colors fit each field and add nothing
        let full = Style::new()
            .fg(Color::Rgb(192, 163, 255))
            .bg(crate::palette::SEL_BG)
            .underline_color(crate::palette::BG);
        assert_eq!(Depth::TrueColor.fit_style(full), full);
        let out = Depth::Sixteen.fit_style(full);
        assert_eq!(out.fg, Some(Depth::Sixteen.fit(full.fg.unwrap())));
        assert_eq!(out.bg, Some(Depth::Sixteen.fit(crate::palette::SEL_BG)));
        assert_eq!(
            out.underline_color,
            Some(Depth::Sixteen.fit(crate::palette::BG))
        );
        for depth in [
            Depth::TrueColor,
            Depth::TwoFiftySix,
            Depth::Sixteen,
            Depth::Mono,
        ] {
            assert!(!depth.fit_style(full).add_modifier.contains(Modifier::DIM));
            assert_eq!(depth.fit_style(Style::new()), Style::new());
        }
    }

    #[test]
    fn true_color_changes_nothing() {
        for color in [
            Color::Rgb(1, 2, 3),
            Color::Indexed(203),
            Color::Reset,
            Color::DarkGray,
        ] {
            assert_eq!(Depth::TrueColor.fit(color), color);
        }
    }

    #[test]
    fn at_256_no_24_bit_color_leaves_and_accents_stay_apart() {
        // the known answers, so a change in the math shows up as a number
        assert_eq!(
            Depth::TwoFiftySix.fit(Color::Rgb(192, 163, 255)),
            Color::Indexed(147)
        );
        assert_eq!(
            Depth::TwoFiftySix.fit(Color::Rgb(254, 133, 137)),
            Color::Indexed(210)
        );
        assert_eq!(
            Depth::TwoFiftySix.fit(Color::Rgb(23, 22, 21)),
            Color::Indexed(233)
        );
        // every accent keeps its own entry
        let targets: Vec<Color> = ACCENTS
            .iter()
            .map(|c| Depth::TwoFiftySix.fit(Color::Rgb(c[0], c[1], c[2])))
            .collect();
        for (i, a) in targets.iter().enumerate() {
            for b in &targets[i + 1..] {
                assert_ne!(a, b, "two accents share {a:?}");
            }
        }
    }

    #[test]
    fn at_256_text_stays_as_readable_on_its_surface() {
        // (text, surface) pairs the transcript, composer and panels draw
        for (text, surface) in [
            ([227, 224, 220], [23, 22, 21]),
            ([227, 224, 220], [31, 30, 28]),
            ([227, 224, 220], [38, 30, 25]),
            ([167, 162, 156], [31, 30, 28]),
            ([148, 144, 138], [23, 22, 21]),
            ([244, 242, 239], [43, 38, 54]),
            ([20, 19, 18], [236, 200, 101]),
            ([254, 133, 137], [45, 26, 28]),
        ] {
            let before = contrast(text, surface);
            let after = contrast(
                shown(Depth::TwoFiftySix, text),
                shown(Depth::TwoFiftySix, surface),
            );
            // readable, and close to what it was after fitting both the
            // text and its surface to the nearest xterm entry
            assert!(
                after >= 4.5 && after >= before * 0.85,
                "{text:?} on {surface:?}: {before:.2} before, {after:.2} after"
            );
        }
    }

    #[test]
    fn at_sixteen_tinted_surfaces_are_black_and_accents_stay_colors() {
        // the selection and hover fills and the error tint, which would land on pure red
        for surface in [
            [43u8, 38, 54],
            [39, 37, 35],
            [45, 26, 28],
            [31, 30, 28],
            [23, 22, 21],
        ] {
            assert_eq!(
                Depth::Sixteen.fit(Color::Rgb(surface[0], surface[1], surface[2])),
                Color::Black,
                "{surface:?}"
            );
        }
        assert_eq!(Depth::Sixteen.fit(Color::Rgb(227, 224, 220)), Color::Gray);
        // text on every one of those surfaces is still readable
        for surface in [[43u8, 38, 54], [31, 30, 28], [23, 22, 21]] {
            assert!(
                contrast(
                    shown(Depth::Sixteen, [227, 224, 220]),
                    shown(Depth::Sixteen, surface)
                ) >= 4.5
            );
        }
        // an accent is never black, white or either gray
        for accent in ACCENTS {
            let fitted = Depth::Sixteen.fit(Color::Rgb(accent[0], accent[1], accent[2]));
            assert!(
                !matches!(
                    fitted,
                    Color::Black | Color::White | Color::Gray | Color::DarkGray | Color::Reset
                ),
                "{accent:?} became {fitted:?}"
            );
        }
    }

    #[test]
    fn a_color_already_at_the_depth_passes_and_one_above_it_is_fitted() {
        // an index a 256-color terminal has
        assert_eq!(
            Depth::TwoFiftySix.fit(Color::Indexed(203)),
            Color::Indexed(203)
        );
        // an index a sixteen-color terminal has, and one it does not (a theme may name either)
        assert_eq!(Depth::Sixteen.fit(Color::Indexed(3)), Color::Indexed(3));
        assert_eq!(Depth::Sixteen.fit(Color::Indexed(203)), Color::LightRed);
        assert_eq!(Depth::Sixteen.fit(Color::Rgb(255, 95, 95)), Color::LightRed);
        for depth in [Depth::TwoFiftySix, Depth::Sixteen, Depth::Mono] {
            assert_eq!(depth.fit(Color::Reset), Color::Reset);
            assert_eq!(depth.fit(Color::Cyan), Color::Cyan);
        }
    }

    #[test]
    fn colorfgbg_reads_the_background_index() {
        // dark backgrounds: 0..=6 and the bright black 8
        for value in ["15;0", "0;0", "15;6", "15;8", "0;8", "15;0;0"] {
            assert_eq!(colorfgbg_is_light(Some(value)), Some(false), "{value}");
        }
        // light backgrounds: white 7 and bright colors 9..=15
        for value in [
            "0;15", "0;7", "0;9", "0;10", "0;11", "0;12", "0;13", "0;14", "0;15",
        ] {
            assert_eq!(colorfgbg_is_light(Some(value)), Some(true), "{value}");
        }
        assert_eq!(colorfgbg_is_light(Some(" 0 ; 15 ")), Some(true));
        // missing, malformed, and meaningless indexes are unknown
        for value in [
            None,
            Some(""),
            Some("garbage"),
            Some("15"),
            Some("15;x"),
            Some("15;16"),
        ] {
            assert_eq!(colorfgbg_is_light(value), None, "{value:?}");
        }
    }

    #[test]
    fn osc11_parses_x11_components_and_terminators() {
        // 4-digit white / black, BEL terminator
        assert_eq!(
            parse_osc11_response("\x1b]11;rgb:ffff/ffff/ffff\x07"),
            Some((0xffff, 0xffff, 0xffff))
        );
        assert_eq!(
            parse_osc11_response("\x1b]11;rgb:0000/0000/0000\x07"),
            Some((0, 0, 0))
        );
        // 1-, 2- and 3-digit components scale to the full 16-bit range
        assert_eq!(
            parse_osc11_response("\x1b]11;rgb:f/0/0\x1b\\"),
            Some((0xffff, 0, 0))
        );
        assert_eq!(
            parse_osc11_response("\x1b]11;rgb:00/ff/80\x07"),
            Some((0, 0xffff, 0x8080))
        );
        assert_eq!(
            parse_osc11_response("\x1b]11;rgb:800/400/c00\x07"),
            Some((0x8008, 0x4004, 0xc00b))
        );
        // bare payloads are accepted too
        assert_eq!(
            parse_osc11_response("rgb:ffff/0000/ffff"),
            Some((0xffff, 0, 0xffff))
        );
        // malformed shapes stay unresolved
        for bad in [
            "",
            "\x1b]11;rgb:ffff/ffff\x07",
            "\x1b]11;rgb:ffff/ffff/ffff/ffff\x07",
            "\x1b]11;rgb:ffff//ffff\x07",
            "\x1b]11;rgb:fffff/0/0\x07",
            "\x1b]11;rgb:ggg/0/0\x07",
            "\x1b]11;cmyk:ffff/ffff/ffff\x07",
            "\x1b]10;rgb:ffff/ffff/ffff\x07",
            "\x1b]11;rgb:ffff/ffff",
        ] {
            assert_eq!(parse_osc11_response(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn luminance_splits_light_and_dark_backgrounds() {
        assert!(is_light_rgb(0xffff, 0xffff, 0xffff));
        assert!(is_light_rgb(0xf0f0, 0xf0f0, 0xf0f0));
        assert!(!is_light_rgb(0, 0, 0));
        assert!(!is_light_rgb(0x1818, 0x1818, 0x1818));
        // Rec. 709 weights: green reads bright, blue reads dark
        assert!(is_light_rgb(0, 0xffff, 0));
        assert!(!is_light_rgb(0xffff, 0, 0));
        assert!(!is_light_rgb(0, 0, 0xffff));
        let Some((r, g, b)) = parse_osc11_response("\x1b]11;rgb:ffff/ffff/ffff\x07") else {
            panic!("white parses");
        };
        assert!(is_light_rgb(r, g, b));
    }

    #[test]
    fn osc11_probe_needs_an_interactive_color_terminal() {
        assert!(osc11_probe_allowed(None, true, true, false));
        assert!(osc11_probe_allowed(Some(""), true, true, false));
        assert!(!osc11_probe_allowed(Some("1"), true, true, false));
        assert!(!osc11_probe_allowed(None, false, true, false));
        assert!(!osc11_probe_allowed(None, true, false, false));
        assert!(!osc11_probe_allowed(None, true, true, true));
    }
}
