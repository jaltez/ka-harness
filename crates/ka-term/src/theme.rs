//! Theme loading (`[tui] theme`): a TOML file recolors the Essence Dark
//! palette token by token, live. Files live in `.ka/themes/<name>.toml`
//! (project, trust-gated — an untrusted project's themes never load)
//! and `~/.config/ka/themes/<name>.toml` (user); the project layer
//! shadows the user layer, and both shadow the built-in `essence-dark`
//! (the default palette) and `essence-light` themes. `default` is an
//! alias for `essence-dark`; no file is needed for either.
//!
//! Format:
//!
//! ```toml
//! [color]
//! bg = "#1a1714"        # hex (#rgb, #rrggbb) …
//! accent = 135          # … or an ANSI index 0-255
//! [symbols]
//! prompt = "❯"          # glyph overrides (see icons::SYMBOL_KEYS)
//! ```
//!
//! Every palette token in [`TOKENS`] is a valid `color` key; tokens the
//! file omits keep the Essence Dark value, tokens it invents are rejected
//! with a note (the rest still applies). The recolor itself rides the
//! render backend: each cell's style colors are mapped
//! default→override at draw time (see `TuiTerminal`), so switching a
//! theme needs no re-render pass — only a full repaint, which
//! `/theme`'s `terminal.clear()` already triggers. Effects that blend
//! palette colors resolve the endpoints through [`resolve`] first, so
//! gradient and dim intermediates stay inside the active theme's range.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use ratatui::style::Color;

use crate::icons;

/// The built-in default theme's internal name.
pub const DEFAULT_NAME: &str = "essence-dark";

/// The built-in light theme's internal name.
pub const LIGHT_NAME: &str = "essence-light";

/// The `[tui] theme` / `/theme` name that follows the terminal
/// background (`essence-light` on a light terminal, `essence-dark` on
/// a dark one).
pub const AUTO_NAME: &str = "auto";

/// Themes compiled into the binary. A same-named file in the project or
/// user theme directory shadows the built-in.
const BUILTIN: &[(&str, &str)] = &[
    // No overrides: `palette.rs` is the source of the default.
    (DEFAULT_NAME, ""),
    (LIGHT_NAME, include_str!("../themes/essence-light.toml")),
];

/// Resolve the automatic theme from `COLORFGBG` (instant) and an
/// optional `OSC 11` RGB probe (authoritative when it answered). Falls
/// back to `essence-dark` when neither says light.
pub fn auto_theme(colorfgbg: Option<&str>, osc_rgb: Option<(u16, u16, u16)>) -> &'static str {
    let light = match osc_rgb {
        Some((r, g, b)) => crate::color_depth::is_light_rgb(r, g, b),
        None => crate::color_depth::colorfgbg_is_light(colorfgbg).unwrap_or(false),
    };
    if light { LIGHT_NAME } else { DEFAULT_NAME }
}

/// The embedded TOML for `name`, if any.
fn builtin(name: &str) -> Option<&'static str> {
    BUILTIN
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, text)| *text)
}

/// Picker label: internal names, with the default theme marked.
pub fn label(name: &str) -> String {
    if name == DEFAULT_NAME {
        format!("{name} (default)")
    } else {
        name.to_string()
    }
}

/// Every palette token a theme may set: `(token name, Essence Dark
/// default)`. Aliased tokens (`heading` = `accent`, `sel_fg` =
/// `strong`, …) are their own entries: the map is built in this order,
/// so when a theme sets two aliases that share a default to different
/// values the later one wins (same fate either way — the render backend
/// maps colors, not token names).
pub const TOKENS: &[(&str, Color)] = &[
    // surfaces
    ("bg", crate::palette::BG),
    ("bg_panel", crate::palette::BG_PANEL),
    ("bg_surface", crate::palette::BG_SURFACE),
    ("bg_code", crate::palette::BG_CODE),
    ("bg_user", crate::palette::BG_USER),
    ("bg_tool", crate::palette::BG_TOOL),
    ("bg_err_tint", crate::palette::BG_ERR_TINT),
    ("bg_select", crate::palette::BG_SELECT),
    ("bg_hover", crate::palette::BG_HOVER),
    ("shadow", crate::palette::SHADOW),
    // text ramp
    ("fg", crate::palette::FG),
    ("strong", crate::palette::STRONG),
    ("ink_dim", crate::palette::INK_DIM),
    ("meta", crate::palette::META),
    ("faint", crate::palette::FAINT),
    ("chip_fg", crate::palette::CHIP_FG),
    // lines
    ("border", crate::palette::BORDER),
    ("border_focus", crate::palette::BORDER_FOCUS),
    ("border_quiet", crate::palette::BORDER_QUIET),
    ("rule", crate::palette::RULE),
    // accent wheel
    ("accent", crate::palette::ACCENT),
    ("user", crate::palette::USER),
    ("tool", crate::palette::TOOL),
    ("think", crate::palette::THINK),
    ("ok", crate::palette::OK),
    ("warn", crate::palette::WARN),
    ("err", crate::palette::ERR),
    ("link", crate::palette::LINK),
    ("sel_bg", crate::palette::SEL_BG),
    ("sel_fg", crate::palette::SEL_FG),
    // markdown roles
    ("heading", crate::palette::HEADING),
    ("code_inline", crate::palette::CODE_INLINE),
    ("code_block", crate::palette::CODE_BLOCK),
    ("syntax_comment", crate::palette::SYNTAX_COMMENT),
    ("syntax_keyword", crate::palette::SYNTAX_KEYWORD),
    ("syntax_string", crate::palette::SYNTAX_STRING),
    ("syntax_number", crate::palette::SYNTAX_NUMBER),
];

/// One loaded theme: the token → color overrides plus any notes about
/// ignored keys (surfaced in the transcript, never fatal).
#[derive(Debug, Clone, Default)]
pub struct Theme {
    /// Theme name as loaded (`default` = the built-in palette).
    pub name: String,
    /// Token name → color, only for tokens the file sets.
    pub colors: HashMap<String, Color>,
    /// Glyph key → glyph, only for symbols the file sets.
    pub symbols: HashMap<String, String>,
    /// Non-fatal notes: unknown tokens, unparsable values.
    pub notes: Vec<String>,
}

/// `#rgb`/`#rrggbb`/`rrggbb` hex or an ANSI index 0-255.
pub fn parse_color(value: &str) -> Option<Color> {
    let v = value.trim();
    if !v.is_empty() && v.chars().all(|c| c.is_ascii_digit()) {
        // a bare number is always an ANSI index — never hex
        return v.parse::<u8>().ok().map(Color::Indexed);
    }
    let hex = v.strip_prefix('#').unwrap_or(v);
    let hex = hex.strip_prefix("0x").unwrap_or(hex);
    match hex.len() {
        6 => u32::from_str_radix(hex, 16)
            .ok()
            .map(|rgb| Color::Rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)),
        3 => u32::from_str_radix(hex, 16).ok().map(|rgb| {
            let (r, g, b) = ((rgb >> 8) & 0xF, (rgb >> 4) & 0xF, rgb & 0xF);
            Color::Rgb((r * 17) as u8, (g * 17) as u8, (b * 17) as u8)
        }),
        _ => None,
    }
}

/// Parse a theme TOML. Missing tokens fall back to Essence Dark (they are
/// simply absent from `colors`); unknown tokens and unparsable values
/// become notes — the rest of the theme still applies.
pub fn from_toml(name: &str, text: &str) -> Result<Theme, String> {
    let doc: toml::Table = toml::from_str(text).map_err(|e| format!("theme {name}: {e}"))?;
    let mut theme = Theme {
        name: name.to_string(),
        ..Default::default()
    };
    if let Some(color) = doc.get("color") {
        let table = color
            .as_table()
            .ok_or_else(|| format!("theme {name}: [color] must be a table"))?;
        for (key, value) in table {
            let Some(token) = TOKENS.iter().find(|(t, _)| t == key) else {
                theme.notes.push(format!(
                    "theme {name}: unknown color token {key:?} ignored — try /help for the token list"
                ));
                continue;
            };
            // TOML strings for hex, integers for ANSI indexes
            let parsed = match value {
                toml::Value::String(s) => parse_color(s),
                toml::Value::Integer(i) if (0..=255).contains(i) => Some(Color::Indexed(*i as u8)),
                _ => None,
            };
            match parsed {
                Some(c) => {
                    theme.colors.insert(token.0.to_string(), c);
                }
                None => theme.notes.push(format!(
                    "theme {name}: bad value for {key:?} (use #rrggbb or an ANSI index 0-255)"
                )),
            }
        }
    }
    if let Some(symbols) = doc.get("symbols") {
        let table = symbols
            .as_table()
            .ok_or_else(|| format!("theme {name}: [symbols] must be a table"))?;
        for (key, value) in table {
            let Some(text) = value.as_str() else {
                theme
                    .notes
                    .push(format!("theme {name}: symbols.{key} must be a string"));
                continue;
            };
            if !icons::SYMBOL_KEYS.contains(&key.as_str()) {
                theme.notes.push(format!(
                    "theme {name}: unknown symbol {key:?} ignored (known: {})",
                    icons::SYMBOL_KEYS.join(", ")
                ));
                continue;
            }
            theme.symbols.insert(key.to_string(), text.to_string());
        }
    }
    for key in ["color", "symbols"] {
        if let Some(other) = doc.get(key) {
            if other.as_table().is_none() {
                return Err(format!("theme {name}: [{key}] must be a table"));
            }
        }
    }
    let extra: Vec<&String> = doc
        .keys()
        .filter(|k| *k != "color" && *k != "symbols")
        .collect();
    if !extra.is_empty() {
        theme.notes.push(format!(
            "theme {name}: unknown table(s) {} ignored (expected [color] and [symbols])",
            extra
                .iter()
                .map(|s| format!("[{s}]"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    Ok(theme)
}

/// Theme search paths: `.ka/themes` under the project root (only when
/// the project is trusted) and `~/.config/ka/themes`.
pub fn theme_dirs(cwd: &Path, project_trusted: bool) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if project_trusted {
        dirs.push(ka_engine::project_root(cwd).join(".ka/themes"));
    }
    if let Some(home) = crate::home_dir() {
        let mut dir = home;
        dir.extend([".config", "ka", "themes"]);
        dirs.push(dir);
    }
    dirs
}

/// Theme names available to this session (project layer first, then
/// user), sorted and de-duplicated.
pub fn available(cwd: &Path, project_trusted: bool) -> Vec<String> {
    let mut names = Vec::new();
    for dir in theme_dirs(cwd, project_trusted) {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "toml") {
                continue;
            }
            let name = path.file_stem().unwrap_or_default().to_string_lossy();
            // `default` is the essence-dark alias, never a file row.
            if !name.is_empty() && name != "default" && !names.iter().any(|n| *n == name) {
                names.push(name.into_owned());
            }
        }
    }
    for (name, _) in BUILTIN {
        if !names.iter().any(|n| n == name) {
            names.push((*name).to_string());
        }
    }
    names.sort();
    names
}

/// Resolve + parse one theme by name: project layer shadows user, and
/// both shadow a built-in. `Err` when the name exists nowhere or the
/// TOML is broken.
pub fn load(name: &str, cwd: &Path, project_trusted: bool) -> Result<Theme, String> {
    // `default` is the same theme as `essence-dark`, not a separate
    // row or file.
    let name = if name == "default" {
        DEFAULT_NAME
    } else {
        name
    };
    for dir in theme_dirs(cwd, project_trusted) {
        let path = dir.join(format!("{name}.toml"));
        if let Ok(text) = std::fs::read_to_string(&path) {
            return from_toml(name, &text);
        }
    }
    if let Some(text) = builtin(name) {
        return from_toml(name, text);
    }
    Err(format!(
        "theme {name:?} not found — look in .ka/themes/ (trusted projects), \
         ~/.config/ka/themes/, or a built-in ({})",
        BUILTIN
            .iter()
            .map(|(n, _)| *n)
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

// ── runtime recolor ───────────────────────────────────────────────

/// default Essence Dark color → themed color. `None` = the built-in
/// palette (no mapping work per cell).
static TINT: RwLock<Option<Arc<HashMap<Color, Color>>>> = RwLock::new(None);

/// The live default→override map the render backend consults. `None`
/// when Essence Dark is active (every color passes through untouched).
pub fn tint() -> Option<Arc<HashMap<Color, Color>>> {
    TINT.read().ok().and_then(|g| g.clone())
}

/// Resolve one palette default through the active theme. Content
/// colors (indices, named colors, non-palette RGB) pass through
/// untouched. Effects call this before blending, so gradients and
/// dimmed backdrops land inside the active theme's range instead of
/// leaving dark-mode intermediates on a light canvas.
pub fn resolve(color: Color) -> Color {
    TINT.read()
        .ok()
        .and_then(|guard| guard.as_ref().and_then(|map| map.get(&color).copied()))
        .unwrap_or(color)
}

/// Activate a theme (live): rebuild the tint map from the token
/// overrides and push the glyph overrides into the icon layer. `None`
/// restores the Essence Dark defaults.
pub fn apply(theme: Option<&Theme>) {
    let map = theme.and_then(|t| {
        let mut map: HashMap<Color, Color> = HashMap::with_capacity(TOKENS.len());
        // TOKENS order fixes alias resolution: later tokens win
        for (token, default) in TOKENS {
            if let Some(over) = t.colors.get(*token) {
                map.insert(*default, *over);
            }
        }
        // `essence-dark` carries no overrides: the built-in palette is
        // the mapping-free default, identical to `apply(None)`.
        (!map.is_empty()).then_some(map)
    });
    if let Ok(mut g) = TINT.write() {
        *g = map.map(Arc::new);
    }
    // glyph overrides ride along (icons read through the accessor fns)
    icons::set_symbols(theme.map(|t| &t.symbols));
}

/// Whether the project layer is trusted at `cwd` — gates both
/// `.ka/themes/` and the project `.ka/ka.toml`.
pub fn surface_trusted(cwd: &Path) -> bool {
    ka_engine::trust::project_trusted(&ka_engine::project_root(cwd))
}

/// The config the surface reads for itself: the WHOLE chain the main
/// binary resolved for the engine — defaults < user (unless
/// `--ignore-user-config`) < `--profile` < project < `--config` files <
/// `KA_*` env (`KA_TUI__MOUSE=native`) < flags — handed to
/// `ka_term::tui::run`, so every layer that shapes the engine shapes
/// the screen identically: `[tui]` (theme, title, mouse, status line,
/// notifications, diff dock), `[keybindings]`, and the tables the
/// read-only panels print (`/hooks`, `/permissions`, `/doctor`). A
/// surface with no harness behind it takes [`SurfaceConfig::load`],
/// which sees the two files it can read on its own.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceConfig {
    /// The resolved chain.
    pub config: ka_engine::Config,
}

impl SurfaceConfig {
    /// The resolved chain, as the engine loaded it.
    pub fn from_config(cfg: &ka_engine::Config) -> Self {
        Self {
            config: cfg.clone(),
        }
    }

    /// The merged `[tui]` table.
    pub fn tui(&self) -> &ka_engine::config::Tui {
        &self.config.tui
    }

    /// The merged `[keybindings]` table (action id → chord), when set.
    pub fn keybindings(&self) -> Option<&std::collections::BTreeMap<String, String>> {
        self.config.keybindings.as_ref()
    }

    /// Defaults < user `~/.config/ka/ka.toml` < project `.ka/ka.toml`
    /// (only when the project is trusted) — the fallback for a surface
    /// with no harness to resolve the chain for it.
    pub fn load(cwd: &Path) -> Result<Self, String> {
        let project = surface_trusted(cwd);
        let user = ka_engine::config::user_config_path();
        let project_path = ka_engine::project_root(cwd).join(".ka/ka.toml");
        let mut cfg = ka_engine::Config::default();
        for path in [Some(user), project.then_some(project_path)]
            .into_iter()
            .flatten()
        {
            let text = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(format!("{}: {e}", path.display())),
            };
            let layer = ka_engine::Config::parse_layer(&text, &path.display().to_string())
                .map_err(|e| e.to_string())?;
            // Merged layers re-validate (cross-field invariants like
            // classifier thresholds): a broken overlay fails the surface
            // load loudly instead of silently changing gate behavior.
            cfg.overlay_checked(layer).map_err(|e| e.to_string())?;
        }
        Ok(Self::from_config(&cfg))
    }
}

/// The two-file fallback ([`SurfaceConfig::load`]) as the surface's
/// config — what standalone ka-term surfaces (`ka board`) read.
pub fn surface_config(cwd: &Path) -> Result<SurfaceConfig, String> {
    SurfaceConfig::load(cwd)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// The surface's slice of a resolved chain: the merged `[tui]` table
    /// and `[keybindings]` come through as the engine saw them, so the
    /// keyboard resolves from the same chords the harness validated.
    #[test]
    fn surface_config_slices_tui_and_keybindings_off_the_chain() {
        let cfg = ka_engine::Config::parse_layer(
            "[tui]\ntheme = \"solarized\"\nmouse = \"native\"\n\n[keybindings]\n\"popups.todos\" = \"alt+x\"\n\n[[hooks]]\nevent = \"pre_tool_use\"\ntool = \"bash\"\ncommand = \"guard.sh\"\n",
            "test",
        )
        .unwrap();
        let surface = SurfaceConfig::from_config(&cfg);
        assert_eq!(surface.tui().theme.as_deref(), Some("solarized"));
        assert_eq!(
            surface.tui().mouse,
            Some(ka_engine::config::MouseMode::Native)
        );
        assert!(!surface.config.effective_mouse_capture());
        let todos = surface
            .keybindings()
            .and_then(|t| t.get("popups.todos"))
            .map(String::as_str);
        assert_eq!(todos, Some("alt+x"));
        let bindings = crate::keys::Bindings::resolve(surface.keybindings()).unwrap();
        assert_eq!(bindings.display("popups.todos"), "alt+x");
        // the read-only panels read the same chain: /hooks prints the
        // profile's [[hooks]] row exactly as the engine's hooks see it
        assert_eq!(surface.config.hooks.len(), 1);
        assert!(
            crate::panels::hooks_rows(&surface.config, Path::new("/nonexistent-ka"))
                .iter()
                .any(|row| row.contains("guard.sh"))
        );
        // nothing set: the plain defaults, and the default keyboard
        let bare = SurfaceConfig::from_config(&ka_engine::Config::default());
        assert_eq!(bare, SurfaceConfig::default());
        assert_eq!(
            crate::keys::Bindings::resolve(bare.keybindings())
                .unwrap()
                .display("popups.todos"),
            "alt+o"
        );
    }

    #[test]
    fn parse_color_reads_hex_and_index() {
        assert_eq!(parse_color("#fca169"), Some(crate::palette::USER));
        assert_eq!(parse_color("fca169"), Some(crate::palette::USER));
        assert_eq!(parse_color("#f91"), parse_color("#ff9911"));
        assert_eq!(parse_color("9"), Some(Color::Indexed(9)));
        assert_eq!(parse_color("256"), None, "ANSI indexes stop at 255");
        assert_eq!(parse_color("#12345"), None);
        assert_eq!(parse_color("nope"), None);
    }

    #[test]
    fn from_toml_overrides_notes_and_defaults() {
        let theme = from_toml(
            "dusk",
            "[color]\naccent = \"#123456\"\nbogus = \"#ffffff\"\n\n[symbols]\nprompt = \">\"\nnope = \"x\"\n",
        )
        .expect("parses");
        assert_eq!(
            theme.colors.get("accent"),
            Some(&Color::Rgb(0x12, 0x34, 0x56))
        );
        assert!(
            !theme.colors.contains_key("bg"),
            "missing tokens stay Essence Dark"
        );
        assert_eq!(theme.symbols.get("prompt").map(String::as_str), Some(">"));
        assert_eq!(
            theme.notes.len(),
            2,
            "unknown token + unknown symbol: {:?}",
            theme.notes
        );
        assert!(theme.notes[0].contains("bogus"));
        assert!(theme.notes[1].contains("nope"));
    }

    #[test]
    fn from_toml_rejects_broken_files() {
        assert!(from_toml("x", "color = 3").is_err());
        // named colors are unsupported: a note, and the token stays
        // Essence Dark — the rest of the file still applies
        let t = from_toml("x", "[color]\naccent = \"lime\"\nbg = 4\n").expect("parses");
        assert!(
            t.notes.len() == 1 && t.notes[0].contains("accent"),
            "{:?}",
            t.notes
        );
        assert_eq!(t.colors.get("bg"), Some(&Color::Indexed(4)));
        assert!(from_toml("x", "color = 3").is_err());
        assert!(from_toml("x", "color = 3\n").is_err());
        // out-of-range and unparsable VALUES are notes, not failures —
        // the rest of the theme still applies
        let t = from_toml("x", "[color]\naccent = 300\nok = \"#010203\"\n").expect("parses");
        assert!(
            t.notes.len() == 1 && t.notes[0].contains("accent"),
            "{:?}",
            t.notes
        );
        assert_eq!(t.colors.get("ok"), Some(&Color::Rgb(1, 2, 3)));
    }

    #[test]
    fn token_names_cover_the_palette_aliases() {
        // every constant a renderer can reach through palette:: must be
        // settable, or a theme silently keeps Essence Dark there
        let names: Vec<_> = TOKENS.iter().map(|(t, _)| *t).collect();
        for token in [
            "bg",
            "fg",
            "accent",
            "strong",
            "sel_bg",
            "code_block",
            "syntax_string",
        ] {
            assert!(names.contains(&token), "missing theme token {token:?}");
        }
        // aliases are distinct entries so both spellings work
        assert!(names.contains(&"heading") && names.contains(&"sel_fg"));
    }

    #[test]
    fn apply_maps_defaults_and_none_restores() {
        let theme = from_toml("t", "[color]\naccent = \"#010203\"\n").expect("parses");
        apply(Some(&theme));
        let map = tint().expect("theme active");
        assert_eq!(map.get(&crate::palette::ACCENT), Some(&Color::Rgb(1, 2, 3)));
        assert_eq!(resolve(crate::palette::ACCENT), Color::Rgb(1, 2, 3));
        assert!(
            !map.contains_key(&crate::palette::BG),
            "unset tokens unmapped"
        );
        assert_eq!(
            resolve(crate::palette::BG),
            crate::palette::BG,
            "content and unset palette colors pass through"
        );
        assert_eq!(resolve(Color::Indexed(9)), Color::Indexed(9));
        apply(None);
        assert!(tint().is_none());
        assert_eq!(resolve(crate::palette::ACCENT), crate::palette::ACCENT);

        // essence-dark carries no overrides: applying it is the default.
        let dark = from_toml(
            DEFAULT_NAME,
            builtin(DEFAULT_NAME).expect("essence-dark is built in"),
        )
        .expect("built-in parses");
        apply(Some(&dark));
        assert!(tint().is_none(), "essence-dark == apply(None)");
    }

    #[test]
    fn builtin_essence_light_covers_every_token() {
        let text = builtin("essence-light").expect("essence-light is built in");
        let theme = from_toml("essence-light", text).expect("built-in parses");
        assert!(theme.notes.is_empty(), "{:?}", theme.notes);
        for (token, _) in TOKENS {
            assert!(
                theme.colors.contains_key(*token),
                "built-in omits {token:?}; a dark token would leak through"
            );
        }
        assert_eq!(
            theme.colors.get("accent"),
            Some(&Color::Rgb(0x6A, 0x43, 0xB0))
        );
        assert_eq!(theme.colors.get("bg"), Some(&Color::Rgb(0xFB, 0xF8, 0xF3)));
    }

    #[test]
    fn builtin_essence_dark_is_the_default() {
        let text = builtin(DEFAULT_NAME).expect("essence-dark is built in");
        let theme = from_toml(DEFAULT_NAME, text).expect("built-in parses");
        assert!(theme.colors.is_empty(), "palette.rs is the source");
        assert!(theme.symbols.is_empty());
        assert!(theme.notes.is_empty());
    }

    #[test]
    fn default_is_an_alias_for_essence_dark() {
        let cwd = std::path::Path::new(".");
        let dark = load(DEFAULT_NAME, cwd, false).expect("built-in essence-dark");
        let alias = load("default", cwd, false).expect("default alias");
        assert_eq!(alias.name, dark.name);
        assert_eq!(alias.colors, dark.colors);
        assert_eq!(alias.symbols, dark.symbols);
        assert_eq!(alias.notes, dark.notes);
    }

    #[test]
    fn default_label_marks_only_essence_dark() {
        assert_eq!(label(DEFAULT_NAME), "essence-dark (default)");
        assert_eq!(label("essence-light"), "essence-light");
        assert_eq!(label("my-theme"), "my-theme");
    }

    #[test]
    fn builtin_themes_are_listed_with_local_themes() {
        let names = available(std::path::Path::new("."), false);
        for name in [DEFAULT_NAME, "essence-light"] {
            assert!(
                names.iter().any(|n| n == name),
                "the /theme picker lists {name}: {names:?}"
            );
        }
        assert!(
            !names.iter().any(|n| n == "default"),
            "default is an alias, not a row: {names:?}"
        );
    }

    #[test]
    fn auto_theme_follows_colorfgbg_and_osc11() {
        assert_eq!(auto_theme(None, None), DEFAULT_NAME);
        assert_eq!(auto_theme(Some("15;0"), None), DEFAULT_NAME);
        assert_eq!(auto_theme(Some("0;15"), None), LIGHT_NAME);
        // an OSC 11 answer outranks COLORFGBG in both directions
        assert_eq!(
            auto_theme(Some("15;0"), Some((0xffff, 0xffff, 0xffff))),
            LIGHT_NAME
        );
        assert_eq!(auto_theme(Some("0;15"), Some((0, 0, 0))), DEFAULT_NAME);
        assert_eq!(auto_theme(None, Some((0xf000, 0xf000, 0xf000))), LIGHT_NAME);
        assert_eq!(
            auto_theme(None, Some((0x1000, 0x1000, 0x1000))),
            DEFAULT_NAME
        );
    }
}
