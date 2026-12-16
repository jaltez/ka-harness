//! The `code_map` hand: deterministic, zero-embedding structural code map and
//! symbol dependency / blast-radius graph.
//!
//! Operates in two modes over gitignore-respecting source walks:
//! - **Repo / subtree map** (no `symbol`): extracts top-level symbols (via live
//!   LSP `documentSymbol` when ready, else `hands::read::heuristic_outline`) and
//!   intra-repo import edges across Rust, TypeScript/JS, Python, and Go, ranks
//!   files by import fan-in (in-degree), and renders a compact line-budgeted map.
//! - **Symbol blast-radius** (`symbol = "Foo"` or `"Type::method"`): locates
//!   definitions (`documentSymbol` / structural outline), finds callers and
//!   reference sites (`textDocument/references` when ready, else deterministic
//!   word-boundary scan), and lists modules directly importing defining files.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Value, json};

use super::read::heuristic_outline;
use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};
use crate::lsp::{LspManager, SymbolSpan, identifier_byte_offset, language_for, path_of_uri};

/// Default file cap for repo/subtree map mode.
pub const DEFAULT_MAX_FILES: usize = 80;
/// Hard ceiling for repo/subtree map `max_files`.
pub const HARD_MAX_FILES: usize = 400;
/// Default rendered output line budget.
pub const DEFAULT_MAX_LINES: usize = 120;
/// Hard ceiling for rendered output line budget.
pub const HARD_MAX_LINES: usize = 500;
/// Default scan cap for symbol blast-radius mode.
pub const DEFAULT_BLAST_SCAN_FILES: usize = 2_000;
/// Hard ceiling for filesystem walk discovery before deterministic sorting.
const HARD_WALK_CAP: usize = 4_000;
/// Per-file byte cap (skips generated/minified mega-files).
pub const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
/// Max lines read per file for structural scanning.
const MAX_LINES_PER_FILE: usize = 30_000;
/// Max symbols displayed inline per file row in repo map mode.
const MAX_SYMBOLS_PER_ROW: usize = 8;
/// Max definitions queried via LSP `textDocument/references`.
const MAX_LSP_REF_DEFS: usize = 5;

/// Supported source extensions for structural mapping.
const SOURCE_EXTS: &[&str] = &[
    "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "pyi", "go", "c", "cc", "cpp", "h", "hpp",
    "java", "kt", "rb",
];

/// Build/vendor directories skipped even when no `.gitignore` is present.
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    ".next",
];

/// Options shared between the `code_map` hand and the `ka map` CLI subcommand.
#[derive(Debug, Clone)]
pub struct MapOptions {
    /// Directory or single file to scan.
    pub root: PathBuf,
    /// Base directory for display paths (usually workspace cwd).
    pub base: PathBuf,
    /// Optional symbol query (`Foo` or `Type::method`) for blast-radius mode.
    pub symbol: Option<String>,
    /// Optional explicit file cap (`None` -> `DEFAULT_MAX_FILES` in repo map,
    /// `DEFAULT_BLAST_SCAN_FILES` in symbol blast-radius mode).
    pub max_files: Option<usize>,
    /// Maximum rendered output lines (clamped to `1..=HARD_MAX_LINES`).
    pub max_lines: usize,
    /// Additional workspace roots scanned alongside `root` (multi-root
    /// `[workspace] extra_dirs` / `--add-dir`).
    pub extra_roots: Vec<PathBuf>,
}

impl MapOptions {
    /// Default options for mapping `root` relative to `base`.
    pub fn for_dir(root: PathBuf, base: PathBuf) -> Self {
        Self {
            root,
            base,
            symbol: None,
            max_files: None,
            max_lines: DEFAULT_MAX_LINES,
            extra_roots: Vec::new(),
        }
    }
}

/// The `code_map` hand (read-only, Read-tier, idempotent).
pub struct CodeMapHand {
    lsp: Option<Arc<LspManager>>,
}

impl Default for CodeMapHand {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeMapHand {
    /// Build without an attached LSP manager (uses deterministic zero-dep scanner).
    pub fn new() -> Self {
        Self { lsp: None }
    }

    /// Build with an optional live LSP manager (`documentSymbol` + `references`
    /// used automatically when a server is ready, falling back cleanly otherwise).
    pub fn with_lsp(lsp: Arc<LspManager>) -> Self {
        Self { lsp: Some(lsp) }
    }
}

impl Hand for CodeMapHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "code_map".to_string(),
            description: "Build a deterministic structural code map or symbol blast-radius graph \
                (zero embeddings; uses LSP when ready, fast zero-dep parser fallback otherwise). \
                Omit `symbol` for a fan-in-ranked repo/subtree map of files, key symbols, and \
                import counts; pass `symbol` (e.g. `Engine` or `Engine::run`) to trace definitions, \
                callers/references (`path:line`), and directly importing modules."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory or file to map/scope (default: cwd)"
                    },
                    "symbol": {
                        "type": "string",
                        "description": "Symbol name (`Foo` or `Type::method`) for definition + caller blast-radius mode"
                    },
                    "max_files": {
                        "type": "integer",
                        "description": "Max source files to scan in repo map mode (default: 80, max: 400)"
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "Max output lines to return (default: 120, max: 500)"
                    }
                }
            }),
            clearance: Clearance::Read,
            read_only: true,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let explicit_root = args
                .get("path")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let root = explicit_root
                .map(|p| super::read::resolve(ctx, p))
                .unwrap_or_else(|| ctx.cwd.clone());
            let extra_roots = if explicit_root.is_some() {
                Vec::new()
            } else {
                ctx.extra_dirs.clone()
            };

            let symbol = match args.get("symbol").and_then(Value::as_str) {
                Some(raw) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        return ToolOutput::err("code_map: 'symbol' must not be empty");
                    }
                    Some(trimmed.to_string())
                }
                None => None,
            };

            let max_files = args
                .get("max_files")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let max_lines = args
                .get("max_lines")
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .unwrap_or(DEFAULT_MAX_LINES);

            let opts = MapOptions {
                root,
                base: ctx.cwd.clone(),
                symbol,
                max_files,
                max_lines,
                extra_roots,
            };

            match render_map(opts, self.lsp.clone()).await {
                Ok(out) => ToolOutput::ok(out),
                Err(msg) => ToolOutput::err(format!("code_map: {msg}")),
            }
        })
    }
}

/// Entry point shared by [`CodeMapHand`] and `ka map`.
pub async fn render_map(opts: MapOptions, lsp: Option<Arc<LspManager>>) -> Result<String, String> {
    let max_lines = opts.max_lines.clamp(1, HARD_MAX_LINES);
    if let Some(symbol) = opts.symbol.clone() {
        render_symbol_blast_radius(opts, symbol, max_lines, lsp).await
    } else {
        render_repo_map(opts, max_lines, lsp).await
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lang {
    Rust,
    TsJs,
    Python,
    Go,
    Other,
}

impl Lang {
    fn from_ext(ext: &str) -> Self {
        match ext {
            "rs" => Self::Rust,
            "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => Self::TsJs,
            "py" | "pyi" => Self::Python,
            "go" => Self::Go,
            _ => Self::Other,
        }
    }

    fn uses_hash_comments(self, ext: &str) -> bool {
        self == Self::Python || ext == "rb"
    }
}

#[derive(Debug, Clone)]
struct FileEntry {
    abs_path: PathBuf,
    /// Display path relative to `base` (normalized with `/`).
    rel_path: String,
    /// Path relative to scan `root` (normalized with `/`).
    scan_rel: String,
    ext: String,
    lang: Lang,
    lines: Vec<String>,
    symbols: Vec<SymbolSpan>,
}

#[derive(Debug)]
struct ScannedWorkspace {
    files: Vec<FileEntry>,
    discovered_total: usize,
    /// Directed outgoing edges: `imports[src]` contains `dst`.
    imports: Vec<BTreeSet<usize>>,
    /// Directed incoming edges: `imported_by[dst]` contains `src`.
    imported_by: Vec<BTreeSet<usize>>,
}

/// Scan files + structural outlines + import graph on a blocking thread.
fn scan_roots_blocking(
    roots: &[PathBuf],
    base: &Path,
    file_cap: usize,
    extract_outlines: bool,
) -> Result<ScannedWorkspace, String> {
    let primary = roots.first().cloned().unwrap_or_else(|| base.to_path_buf());
    let mut entries: Vec<(PathBuf, PathBuf, bool)> = Vec::new();
    let mut discovered_total = 0usize;
    for (idx, root) in roots.iter().enumerate() {
        let meta = std::fs::metadata(root).map_err(|e| format!("{}: {e}", root.display()))?;
        if meta.is_file() {
            if meta.len() > MAX_FILE_BYTES {
                return Err(format!(
                    "{}: file exceeds {} KB scan cap",
                    root.display(),
                    MAX_FILE_BYTES / 1024
                ));
            }
            entries.push((root.clone(), root.clone(), idx > 0));
            discovered_total += 1;
        } else if meta.is_dir() {
            let (paths, total) = collect_source_files(root, file_cap);
            discovered_total += total;
            for p in paths {
                entries.push((p, root.clone(), idx > 0));
            }
        } else {
            return Err(format!(
                "{}: not a regular file or directory",
                root.display()
            ));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries.truncate(file_cap);

    let mut files: Vec<FileEntry> = Vec::with_capacity(entries.len());
    for (abs_path, root, is_extra) in entries {
        let Ok(text) = std::fs::read_to_string(&abs_path) else {
            continue;
        };
        let ext = abs_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let lang = Lang::from_ext(&ext);
        let lines: Vec<String> = text
            .lines()
            .take(MAX_LINES_PER_FILE)
            .map(str::to_string)
            .collect();
        let symbols = if extract_outlines {
            heuristic_outline(&abs_path, &lines)
        } else {
            Vec::new()
        };
        let rel_path = if is_extra && !abs_path.starts_with(base) {
            abs_path.to_string_lossy().replace('\\', "/")
        } else {
            display_rel(&abs_path, base, &root)
        };
        let scan_rel = display_rel(&abs_path, &root, base);
        files.push(FileEntry {
            abs_path,
            rel_path,
            scan_rel,
            ext,
            lang,
            lines,
            symbols,
        });
    }

    let (imports, imported_by) = build_import_graph(&files, &primary, base);
    Ok(ScannedWorkspace {
        files,
        discovered_total,
        imports,
        imported_by,
    })
}

/// Walk `root` collecting source files (gitignore-aware, hidden-skipping,
/// sorted deterministically before capping at `file_cap`).
fn collect_source_files(root: &Path, file_cap: usize) -> (Vec<PathBuf>, usize) {
    let mut found: Vec<(String, PathBuf)> = Vec::new();
    let walker = ignore::WalkBuilder::new(root)
        .hidden(true)
        .git_ignore(true)
        .git_global(true)
        .add_custom_ignore_filename(".kaignore")
        .require_git(false)
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            if entry.file_type().is_some_and(|t| t.is_dir()) {
                let name = entry.file_name().to_string_lossy();
                return !SKIP_DIRS.contains(&name.as_ref());
            }
            true
        })
        .build();

    for entry in walker.flatten() {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let path = entry.path();
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let ext_lower = ext.to_ascii_lowercase();
        if !SOURCE_EXTS.contains(&ext_lower.as_str()) {
            continue;
        }
        let size = entry.metadata().map(|m| m.len()).unwrap_or(u64::MAX);
        if size > MAX_FILE_BYTES {
            continue;
        }
        let rel = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        found.push((rel, path.to_path_buf()));
        if found.len() >= HARD_WALK_CAP {
            break;
        }
    }

    found.sort_by(|a, b| a.0.cmp(&b.0));
    let total = found.len();
    found.truncate(file_cap);
    (found.into_iter().map(|(_, p)| p).collect(), total)
}

fn display_rel(path: &Path, primary: &Path, fallback: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(primary) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if !s.is_empty() {
            return s;
        }
    }
    if let Ok(rel) = path.strip_prefix(fallback) {
        let s = rel.to_string_lossy().replace('\\', "/");
        if !s.is_empty() {
            return s;
        }
    }
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().replace('\\', "/"))
}

// ---------------------------------------------------------------------------
// Mode 1: Repo / Subtree Map
// ---------------------------------------------------------------------------

async fn render_repo_map(
    opts: MapOptions,
    max_lines: usize,
    lsp: Option<Arc<LspManager>>,
) -> Result<String, String> {
    let file_cap = opts
        .max_files
        .unwrap_or(DEFAULT_MAX_FILES)
        .clamp(1, HARD_MAX_FILES);
    let root = opts.root.clone();
    let base = opts.base.clone();
    let mut roots = vec![root.clone()];
    roots.extend(opts.extra_roots.iter().cloned());

    let mut ws =
        tokio::task::spawn_blocking(move || scan_roots_blocking(&roots, &base, file_cap, true))
            .await
            .map_err(|e| format!("scan task failed: {e}"))??;

    let scope = scope_label(&opts.root, &opts.base);
    if ws.files.is_empty() {
        return Ok(format!(
            "[code_map {scope} (0 source files)]\n(no supported source files found)\n"
        ));
    }

    // Enrich symbols from any already-ready LSP server (never stalls cold servers).
    let mut used_lsp = false;
    if let Some(mgr) = lsp.as_ref() {
        for file in &mut ws.files {
            if language_for(&file.abs_path).is_some_and(|lang| mgr.is_ready(lang))
                && let Some(syms) = mgr.document_symbols(&file.abs_path).await
                && !syms.is_empty()
            {
                file.symbols = syms;
                used_lsp = true;
            }
        }
    }

    let total_edges: usize = ws.imports.iter().map(BTreeSet::len).sum();
    let mut ranked: Vec<usize> = (0..ws.files.len()).collect();
    ranked.sort_by(|&a, &b| {
        let in_a = ws.imported_by[a].len();
        let in_b = ws.imported_by[b].len();
        let out_a = ws.imports[a].len();
        let out_b = ws.imports[b].len();
        let sym_a = ws.files[a].symbols.len();
        let sym_b = ws.files[b].symbols.len();
        in_b.cmp(&in_a)
            .then_with(|| out_b.cmp(&out_a))
            .then_with(|| sym_b.cmp(&sym_a))
            .then_with(|| ws.files[a].rel_path.cmp(&ws.files[b].rel_path))
    });

    let source_tag = if used_lsp { "lsp+scan" } else { "scan" };
    let file_note = if ws.discovered_total > ws.files.len() {
        format!(
            "{} of {} files (capped at max_files={file_cap})",
            ws.files.len(),
            ws.discovered_total
        )
    } else {
        format!("{} files", ws.files.len())
    };
    let mut out_lines: Vec<String> = Vec::with_capacity(ws.files.len() + 2);
    out_lines.push(format!(
        "[code_map {scope} ({file_note}, {total_edges} import edges, ranked by fan-in, {source_tag})]"
    ));

    for idx in ranked {
        let file = &ws.files[idx];
        let fan_in = ws.imported_by[idx].len();
        let fan_out = ws.imports[idx].len();
        let sym_summary = format_file_symbols(&file.symbols);
        if sym_summary.is_empty() {
            out_lines.push(format!("{} [in:{fan_in} out:{fan_out}]", file.rel_path));
        } else {
            out_lines.push(format!(
                "{} [in:{fan_in} out:{fan_out}]  {sym_summary}",
                file.rel_path
            ));
        }
    }

    Ok(cap_lines(out_lines, max_lines))
}

fn format_file_symbols(symbols: &[SymbolSpan]) -> String {
    if symbols.is_empty() {
        return String::new();
    }
    // Prefer concrete declarations over bare `impl` headers when both exist.
    let concrete: Vec<&SymbolSpan> = symbols.iter().filter(|s| s.kind != "impl").collect();
    let chosen: Vec<&SymbolSpan> = if concrete.is_empty() {
        symbols.iter().collect()
    } else {
        concrete
    };
    let mut parts: Vec<String> = Vec::with_capacity(chosen.len().min(MAX_SYMBOLS_PER_ROW));
    for s in chosen.iter().take(MAX_SYMBOLS_PER_ROW) {
        if s.start_line == s.end_line {
            parts.push(format!("{} {}(L{})", s.kind, s.qualified, s.start_line));
        } else {
            parts.push(format!(
                "{} {}(L{}-{})",
                s.kind, s.qualified, s.start_line, s.end_line
            ));
        }
    }
    let mut line = parts.join(", ");
    if chosen.len() > MAX_SYMBOLS_PER_ROW {
        line.push_str(&format!(" (+{} more)", chosen.len() - MAX_SYMBOLS_PER_ROW));
    }
    line
}

// ---------------------------------------------------------------------------
// Mode 2: Symbol Blast-Radius
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct DefinitionSite {
    file_idx: usize,
    rel_path: String,
    span: SymbolSpan,
    signature: String,
}

#[derive(Debug, Clone)]
struct ReferenceSite {
    rel_path: String,
    line: usize,
    enclosing: Option<String>,
    snippet: String,
}

async fn render_symbol_blast_radius(
    opts: MapOptions,
    query: String,
    max_lines: usize,
    lsp: Option<Arc<LspManager>>,
) -> Result<String, String> {
    let normalized = query.replace('.', "::");
    let (container, bare_name) = match normalized.rsplit_once("::") {
        Some((c, name)) if !c.is_empty() && !name.is_empty() => {
            (Some(c.to_string()), name.to_string())
        }
        _ => (None, normalized.clone()),
    };
    if bare_name.is_empty() {
        return Err("symbol must not be empty".to_string());
    }

    let file_cap = opts
        .max_files
        .unwrap_or(DEFAULT_BLAST_SCAN_FILES)
        .clamp(1, HARD_WALK_CAP);
    let root = opts.root.clone();
    let base = opts.base.clone();
    let mut roots = vec![root.clone()];
    roots.extend(opts.extra_roots.iter().cloned());

    let mut ws =
        tokio::task::spawn_blocking(move || scan_roots_blocking(&roots, &base, file_cap, true))
            .await
            .map_err(|e| format!("scan task failed: {e}"))??;

    // Enrich candidate files that mention `bare_name` via ready LSP servers.
    let mut def_source = "scan";
    if let Some(mgr) = lsp.as_ref() {
        for file in &mut ws.files {
            if !language_for(&file.abs_path).is_some_and(|lang| mgr.is_ready(lang)) {
                continue;
            }
            let mentions_bare = file
                .lines
                .iter()
                .any(|l| identifier_byte_offset(l, &bare_name).is_some());
            if !mentions_bare {
                continue;
            }
            if let Some(syms) = mgr.document_symbols(&file.abs_path).await
                && !syms.is_empty()
            {
                file.symbols = syms;
                def_source = "lsp";
            }
        }
    }

    let definitions = find_definitions(&ws.files, &normalized, container.as_deref(), &bare_name);

    // Map abs_path (and canonicalized path) -> file_idx for resolving LSP locations.
    let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::with_capacity(ws.files.len() * 2);
    for (idx, f) in ws.files.iter().enumerate() {
        path_to_idx.insert(f.abs_path.clone(), idx);
        if let Ok(canon) = std::fs::canonicalize(&f.abs_path) {
            path_to_idx.insert(canon, idx);
        }
    }

    // Try live LSP `textDocument/references` when a ready server covers our definitions.
    let mut lsp_refs: Option<Vec<ReferenceSite>> = None;
    if let Some(mgr) = lsp.as_ref()
        && !definitions.is_empty()
    {
        let mut collected: Vec<ReferenceSite> = Vec::new();
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        let mut queried_any = false;
        for def in definitions.iter().take(MAX_LSP_REF_DEFS) {
            let abs = &ws.files[def.file_idx].abs_path;
            if !language_for(abs).is_some_and(|lang| mgr.is_ready(lang)) {
                continue;
            }
            if let Some(locs) = mgr.references(abs, def.span.start_line, &bare_name).await {
                queried_any = true;
                for loc in locs {
                    let Some(path_str) = path_of_uri(&loc.uri) else {
                        continue;
                    };
                    let loc_path = PathBuf::from(&path_str);
                    let line_no = loc.line as usize + 1;
                    let rel = display_rel(&loc_path, &opts.base, &opts.root);
                    if !seen.insert((rel.clone(), line_no)) {
                        continue;
                    }
                    let (enclosing, snippet) = if let Some(&fidx) =
                        path_to_idx.get(&loc_path).or_else(|| {
                            std::fs::canonicalize(&loc_path)
                                .ok()
                                .and_then(|c| path_to_idx.get(&c))
                        }) {
                        let file = &ws.files[fidx];
                        let snip = file
                            .lines
                            .get(line_no.saturating_sub(1))
                            .map(|l| truncate_snippet(l.trim(), 100))
                            .unwrap_or_default();
                        (enclosing_symbol(&file.symbols, line_no), snip)
                    } else {
                        let snip = std::fs::read_to_string(&loc_path)
                            .ok()
                            .and_then(|t| {
                                t.lines()
                                    .nth(line_no.saturating_sub(1))
                                    .map(|l| truncate_snippet(l.trim(), 100))
                            })
                            .unwrap_or_default();
                        (None, snip)
                    };
                    collected.push(ReferenceSite {
                        rel_path: rel,
                        line: line_no,
                        enclosing,
                        snippet,
                    });
                }
            }
        }
        if queried_any {
            collected.sort_by(|a, b| {
                a.rel_path
                    .cmp(&b.rel_path)
                    .then_with(|| a.line.cmp(&b.line))
            });
            lsp_refs = Some(collected);
        }
    }

    let (ref_source, references) = match lsp_refs {
        Some(refs) => ("lsp", refs),
        None => (
            "scan",
            scan_references(&ws, &definitions, container.as_deref(), &bare_name),
        ),
    };

    // Directly importing modules for all defining files.
    let def_file_set: HashSet<usize> = definitions.iter().map(|d| d.file_idx).collect();
    let mut importers: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for &def_idx in &def_file_set {
        let def_rel = &ws.files[def_idx].rel_path;
        for &imp_idx in &ws.imported_by[def_idx] {
            if def_file_set.contains(&imp_idx) {
                continue;
            }
            importers.entry(imp_idx).or_default().push(def_rel.clone());
        }
    }
    let mut importer_rows: Vec<(String, Vec<String>)> = importers
        .into_iter()
        .map(|(imp_idx, mut targets)| {
            targets.sort();
            targets.dedup();
            (ws.files[imp_idx].rel_path.clone(), targets)
        })
        .collect();
    importer_rows.sort_by(|a, b| a.0.cmp(&b.0));

    let ref_files: HashSet<&str> = references.iter().map(|r| r.rel_path.as_str()).collect();
    let mut out_lines: Vec<String> = Vec::new();
    out_lines.push(format!(
        "[code_map symbol: {query} (defs: {def_source}, refs: {ref_source})]"
    ));

    out_lines.push(format!("Definitions ({}):", definitions.len()));
    if definitions.is_empty() {
        out_lines.push("  (none)".to_string());
    } else {
        for d in &definitions {
            let range = if d.span.start_line == d.span.end_line {
                format!("{}", d.span.start_line)
            } else {
                format!("{}-{}", d.span.start_line, d.span.end_line)
            };
            if d.signature.is_empty() {
                out_lines.push(format!(
                    "  {}:{range}  {} {}",
                    d.rel_path, d.span.kind, d.span.qualified
                ));
            } else {
                out_lines.push(format!(
                    "  {}:{range}  {} {}  `{}`",
                    d.rel_path, d.span.kind, d.span.qualified, d.signature
                ));
            }
        }
    }

    let file_word = if ref_files.len() == 1 {
        "file"
    } else {
        "files"
    };
    out_lines.push(format!(
        "Callers / References ({} across {} {file_word}):",
        references.len(),
        ref_files.len()
    ));
    if references.is_empty() {
        out_lines.push("  (none)".to_string());
    } else {
        for r in &references {
            match (&r.enclosing, r.snippet.is_empty()) {
                (Some(enc), false) => {
                    out_lines.push(format!(
                        "  {}:{}  [in {enc}]  {}",
                        r.rel_path, r.line, r.snippet
                    ));
                }
                (Some(enc), true) => {
                    out_lines.push(format!("  {}:{}  [in {enc}]", r.rel_path, r.line));
                }
                (None, false) => {
                    out_lines.push(format!("  {}:{}  {}", r.rel_path, r.line, r.snippet));
                }
                (None, true) => {
                    out_lines.push(format!("  {}:{}", r.rel_path, r.line));
                }
            }
        }
    }

    out_lines.push(format!("Directly Imported By ({}):", importer_rows.len()));
    if importer_rows.is_empty() {
        out_lines.push("  (none)".to_string());
    } else {
        for (imp_rel, targets) in &importer_rows {
            out_lines.push(format!("  {imp_rel} (imports {})", targets.join(", ")));
        }
    }

    Ok(cap_lines(out_lines, max_lines))
}

fn find_definitions(
    files: &[FileEntry],
    normalized: &str,
    container: Option<&str>,
    bare_name: &str,
) -> Vec<DefinitionSite> {
    let mut all_matches: Vec<DefinitionSite> = Vec::new();
    let suffix = format!("::{normalized}");
    for (file_idx, file) in files.iter().enumerate() {
        for span in &file.symbols {
            let matched = match container {
                Some(_) => span.qualified == normalized || span.qualified.ends_with(&suffix),
                None => span.name == bare_name || span.qualified == bare_name,
            };
            if matched {
                let signature = file
                    .lines
                    .get(span.start_line.saturating_sub(1))
                    .map(|l| truncate_snippet(l.trim(), 90))
                    .unwrap_or_default();
                all_matches.push(DefinitionSite {
                    file_idx,
                    rel_path: file.rel_path.clone(),
                    span: span.clone(),
                    signature,
                });
            }
        }
    }

    // Drop `impl Type` blocks when concrete type definitions (`struct`/`enum`/`trait`/`class`) exist.
    let has_non_impl = all_matches.iter().any(|d| d.span.kind != "impl");
    if has_non_impl {
        all_matches.retain(|d| d.span.kind != "impl");
    }

    all_matches.sort_by(|a, b| {
        a.rel_path
            .cmp(&b.rel_path)
            .then_with(|| a.span.start_line.cmp(&b.span.start_line))
    });
    all_matches
}

fn scan_references(
    ws: &ScannedWorkspace,
    definitions: &[DefinitionSite],
    container: Option<&str>,
    bare_name: &str,
) -> Vec<ReferenceSite> {
    let def_headers: HashSet<(usize, usize)> = definitions
        .iter()
        .map(|d| (d.file_idx, d.span.start_line))
        .collect();
    let def_files: HashSet<usize> = definitions.iter().map(|d| d.file_idx).collect();

    if let Some(c) = container {
        let mut refs = scan_qualified_references(ws, &def_headers, &def_files, c, bare_name, true);
        if refs.is_empty() {
            refs = scan_qualified_references(ws, &def_headers, &def_files, c, bare_name, false);
        }
        return refs;
    }

    let mut refs: Vec<ReferenceSite> = Vec::new();
    for (fidx, file) in ws.files.iter().enumerate() {
        let hash_comment = file.lang.uses_hash_comments(&file.ext);
        for (lidx, raw) in file.lines.iter().enumerate() {
            let line_no = lidx + 1;
            if def_headers.contains(&(fidx, line_no)) {
                continue;
            }
            let code = strip_line_comment(raw, hash_comment);
            if is_block_comment_line(code) {
                continue;
            }
            if identifier_byte_offset(code, bare_name).is_some() {
                refs.push(ReferenceSite {
                    rel_path: file.rel_path.clone(),
                    line: line_no,
                    enclosing: enclosing_symbol(&file.symbols, line_no),
                    snippet: truncate_snippet(raw.trim(), 100),
                });
            }
        }
    }
    refs
}

fn scan_qualified_references(
    ws: &ScannedWorkspace,
    def_headers: &HashSet<(usize, usize)>,
    def_files: &HashSet<usize>,
    container: &str,
    bare_name: &str,
    contextual_only: bool,
) -> Vec<ReferenceSite> {
    let colon_qual = format!("{container}::{bare_name}");
    let dot_qual = format!("{container}.{bare_name}");
    let dot_call = format!(".{bare_name}");
    let colon_call = format!("::{bare_name}");
    let bare_call = format!("{bare_name}(");

    let mut refs: Vec<ReferenceSite> = Vec::new();
    for (fidx, file) in ws.files.iter().enumerate() {
        let hash_comment = file.lang.uses_hash_comments(&file.ext);
        let file_has_context = !contextual_only
            || def_files.contains(&fidx)
            || ws.imports[fidx].iter().any(|dst| def_files.contains(dst))
            || file.lines.iter().any(|l| {
                let c = strip_line_comment(l, hash_comment);
                identifier_byte_offset(c, container).is_some()
            });

        for (lidx, raw) in file.lines.iter().enumerate() {
            let line_no = lidx + 1;
            if def_headers.contains(&(fidx, line_no)) {
                continue;
            }
            let code = strip_line_comment(raw, hash_comment);
            if is_block_comment_line(code) {
                continue;
            }
            let direct_hit = contains_qualified_token(code, &colon_qual)
                || contains_qualified_token(code, &dot_qual);
            let context_hit = file_has_context
                && identifier_byte_offset(code, bare_name).is_some()
                && (!contextual_only
                    || code.contains(&dot_call)
                    || code.contains(&colon_call)
                    || code.contains(&bare_call));
            if direct_hit || context_hit {
                refs.push(ReferenceSite {
                    rel_path: file.rel_path.clone(),
                    line: line_no,
                    enclosing: enclosing_symbol(&file.symbols, line_no),
                    snippet: truncate_snippet(raw.trim(), 100),
                });
            }
        }
    }
    refs
}

fn contains_qualified_token(line: &str, token: &str) -> bool {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut from = 0;
    while let Some(hit) = line[from..].find(token) {
        let start = from + hit;
        let end = start + token.len();
        let before_ok = line[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word(c));
        let after_ok = line[end..].chars().next().is_none_or(|c| !is_word(c));
        if before_ok && after_ok {
            return true;
        }
        from = end;
    }
    false
}

fn enclosing_symbol(symbols: &[SymbolSpan], line_no: usize) -> Option<String> {
    symbols
        .iter()
        .filter(|s| s.start_line <= line_no && line_no <= s.end_line)
        .min_by_key(|s| {
            let is_impl = usize::from(s.kind == "impl");
            (s.end_line.saturating_sub(s.start_line), is_impl)
        })
        .map(|s| s.qualified.clone())
}

// ---------------------------------------------------------------------------
// Import Extraction & Intra-Repo Dependency Graph
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct RustFileMeta {
    crate_root: String,
    crate_name: Option<String>,
    segments: Vec<String>,
    is_mod_root: bool,
}

fn build_import_graph(
    files: &[FileEntry],
    root: &Path,
    base: &Path,
) -> (Vec<BTreeSet<usize>>, Vec<BTreeSet<usize>>) {
    let n = files.len();
    let mut imports: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut imported_by: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];

    // Normalized path indices (scan_rel and rel_path -> file_idx).
    let mut by_scan_rel: HashMap<String, usize> = HashMap::with_capacity(n * 2);
    let mut by_rel: HashMap<String, usize> = HashMap::with_capacity(n * 2);
    // Go directory -> non-test file indices (plus fallback all files).
    let mut go_pkg_files: HashMap<String, Vec<usize>> = HashMap::new();

    for (idx, file) in files.iter().enumerate() {
        by_scan_rel.insert(file.scan_rel.clone(), idx);
        by_rel.insert(file.rel_path.clone(), idx);
        if file.lang == Lang::Go {
            let dir = parent_rel(&file.scan_rel).to_string();
            go_pkg_files.entry(dir).or_default().push(idx);
        }
    }

    // Rust module index: (crate_root, segments) -> file_idx, plus crate_name -> crate_root.
    let root_crate_name = read_cargo_package_name(base)
        .or_else(|| read_cargo_package_name(root))
        .or_else(|| {
            root.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.replace('-', "_"))
        });
    let mut rust_meta: Vec<Option<RustFileMeta>> = Vec::with_capacity(n);
    let mut rust_mod_index: HashMap<(String, Vec<String>), usize> = HashMap::new();
    let mut rust_crate_roots: HashMap<String, String> = HashMap::new();

    for (idx, file) in files.iter().enumerate() {
        if file.lang != Lang::Rust {
            rust_meta.push(None);
            continue;
        }
        let meta = compute_rust_meta(&file.scan_rel, root_crate_name.as_deref());
        if let Some(cname) = &meta.crate_name {
            rust_crate_roots
                .entry(cname.clone())
                .or_insert_with(|| meta.crate_root.clone());
        }
        let key = (meta.crate_root.clone(), meta.segments.clone());
        // Prefer `lib.rs` over `main.rs` when both occupy the crate root `[]`.
        let is_lib = file.scan_rel.ends_with("/lib.rs") || file.scan_rel == "lib.rs";
        if is_lib || !rust_mod_index.contains_key(&key) {
            rust_mod_index.insert(key, idx);
        }
        rust_meta.push(Some(meta));
    }

    let go_module_prefix = read_go_module_path(base).or_else(|| read_go_module_path(root));

    for (src_idx, file) in files.iter().enumerate() {
        let mut targets: Vec<usize> = Vec::new();
        match file.lang {
            Lang::Rust => {
                if let Some(meta) = rust_meta.get(src_idx).and_then(Option::as_ref) {
                    resolve_rust_imports(
                        file,
                        meta,
                        &rust_mod_index,
                        &rust_crate_roots,
                        &by_scan_rel,
                        &mut targets,
                    );
                }
            }
            Lang::TsJs => {
                resolve_ts_js_imports(file, &by_scan_rel, &by_rel, &mut targets);
            }
            Lang::Python => {
                resolve_python_imports(file, &by_scan_rel, &by_rel, &mut targets);
            }
            Lang::Go => {
                resolve_go_imports(
                    file,
                    go_module_prefix.as_deref(),
                    &go_pkg_files,
                    &mut targets,
                );
            }
            Lang::Other => {}
        }

        for dst_idx in targets {
            if dst_idx != src_idx {
                imports[src_idx].insert(dst_idx);
                imported_by[dst_idx].insert(src_idx);
            }
        }
    }

    (imports, imported_by)
}

fn read_cargo_package_name(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("Cargo.toml")).ok()?;
    let mut in_package = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            in_package = line == "[package]";
            continue;
        }
        if in_package
            && let Some(rest) = line.strip_prefix("name")
            && let Some(after_eq) = rest.trim_start().strip_prefix('=')
        {
            let val = after_eq.trim().trim_matches('"').trim_matches('\'');
            if !val.is_empty() {
                return Some(val.replace('-', "_"));
            }
        }
    }
    None
}

fn read_go_module_path(dir: &Path) -> Option<String> {
    let text = std::fs::read_to_string(dir.join("go.mod")).ok()?;
    for raw in text.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("module ") {
            let name = rest.split_whitespace().next()?;
            if !name.is_empty() {
                return Some(name.trim_matches('"').to_string());
            }
        }
    }
    None
}

fn compute_rust_meta(scan_rel: &str, root_crate_name: Option<&str>) -> RustFileMeta {
    let parts: Vec<&str> = scan_rel.split('/').filter(|s| !s.is_empty()).collect();
    // Find the last `src` directory component (so `crates/ka-engine/src/hands/read.rs`
    // gets crate_root = "crates/ka-engine/src", crate_name = "ka_engine").
    let src_pos = parts
        .iter()
        .enumerate()
        .rev()
        .skip(1) // exclude the filename itself
        .find(|(_, seg)| **seg == "src")
        .map(|(i, _)| i);

    let (crate_root, crate_name, rel_parts) = match src_pos {
        Some(pos) => {
            let crate_root = parts[..=pos].join("/");
            let crate_name = if pos > 0 {
                Some(parts[pos - 1].replace('-', "_"))
            } else {
                root_crate_name.map(str::to_string)
            };
            (crate_root, crate_name, &parts[pos + 1..])
        }
        None => (
            String::new(),
            root_crate_name.map(str::to_string),
            &parts[..],
        ),
    };

    let filename = rel_parts.last().copied().unwrap_or("");
    let stem = filename.strip_suffix(".rs").unwrap_or(filename);
    let is_mod_root = matches!(stem, "lib" | "main" | "mod");

    let mut segments: Vec<String> = rel_parts
        .iter()
        .take(rel_parts.len().saturating_sub(1))
        .map(|s| (*s).to_string())
        .collect();
    if !is_mod_root && !stem.is_empty() {
        segments.push(stem.to_string());
    }

    RustFileMeta {
        crate_root,
        crate_name,
        segments,
        is_mod_root,
    }
}

fn resolve_rust_imports(
    file: &FileEntry,
    meta: &RustFileMeta,
    mod_index: &HashMap<(String, Vec<String>), usize>,
    crate_roots: &HashMap<String, String>,
    by_scan_rel: &HashMap<String, usize>,
    out: &mut Vec<usize>,
) {
    let dir = parent_rel(&file.scan_rel);
    let file_stem = file
        .scan_rel
        .rsplit('/')
        .next()
        .unwrap_or(&file.scan_rel)
        .strip_suffix(".rs")
        .unwrap_or("");

    let mut i = 0usize;
    while i < file.lines.len() {
        let code = strip_line_comment(&file.lines[i], false).trim();
        let body = strip_rust_vis(code);

        // External `mod foo;`
        if let Some(rest) = body.strip_prefix("mod ") {
            if !rest.contains('{') && rest.trim_end().ends_with(';') {
                let ident = rest.trim_end_matches(';').trim().trim_start_matches("r#");
                if is_ident(ident) {
                    let candidates = if meta.is_mod_root {
                        vec![
                            join_rel(dir, &format!("{ident}.rs")),
                            join_rel(dir, &format!("{ident}/mod.rs")),
                        ]
                    } else {
                        vec![
                            join_rel(dir, &format!("{file_stem}/{ident}.rs")),
                            join_rel(dir, &format!("{file_stem}/{ident}/mod.rs")),
                            join_rel(dir, &format!("{ident}.rs")),
                            join_rel(dir, &format!("{ident}/mod.rs")),
                        ]
                    };
                    for cand in candidates {
                        if let Some(&dst) = by_scan_rel.get(&cand) {
                            out.push(dst);
                            break;
                        }
                    }
                }
            }
            i += 1;
            continue;
        }

        // `use ...;` (single- or multi-line)
        if let Some(after_use) = body.strip_prefix("use ") {
            let mut stmt = after_use.to_string();
            let mut j = i;
            while !stmt.contains(';') && j + 1 < file.lines.len() && j - i < 64 {
                j += 1;
                stmt.push(' ');
                stmt.push_str(strip_line_comment(&file.lines[j], false).trim());
            }
            if let Some((before_semi, _)) = stmt.split_once(';') {
                let mut expanded = Vec::new();
                expand_rust_use_tree(before_semi.trim(), "", &mut expanded);
                for path in expanded {
                    if let Some(dst) = resolve_rust_use_path(&path, meta, mod_index, crate_roots) {
                        out.push(dst);
                    }
                }
            }
            i = j + 1;
            continue;
        }

        i += 1;
    }
}

fn strip_rust_vis(s: &str) -> &str {
    let s = s.trim_start();
    if let Some(rest) = s.strip_prefix("pub") {
        if let Some(after_space) = rest.strip_prefix(' ') {
            return after_space.trim_start();
        }
        if let Some(after_paren) = rest.strip_prefix('(')
            && let Some((_, tail)) = after_paren.split_once(')')
        {
            return tail.trim_start();
        }
    }
    s
}

/// Recursively expand Rust `use` paths like `crate::a::{b, c::{self, D as E}}`.
fn expand_rust_use_tree(tree: &str, prefix: &str, out: &mut Vec<String>) {
    let trimmed = tree.trim().trim_start_matches("::");
    if trimmed.is_empty() {
        return;
    }
    for part in split_top_level_commas(trimmed) {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        if let Some(open) = item.find('{') {
            if let Some(close) = item.rfind('}')
                && close > open
            {
                let head = item[..open].trim().trim_end_matches("::").trim();
                let next_prefix = combine_rust_prefix(prefix, head);
                let inner = &item[open + 1..close];
                expand_rust_use_tree(inner, &next_prefix, out);
            }
        } else {
            let no_alias = item
                .split_once(" as ")
                .map(|(l, _)| l)
                .unwrap_or(item)
                .trim();
            let no_glob = no_alias
                .trim_end_matches("::*")
                .trim_end_matches('*')
                .trim();
            if no_glob == "self" || no_glob.is_empty() {
                if !prefix.is_empty() {
                    out.push(prefix.to_string());
                }
            } else {
                out.push(combine_rust_prefix(prefix, no_glob));
            }
        }
    }
}

fn combine_rust_prefix(prefix: &str, head: &str) -> String {
    let head = head.trim().trim_matches(':');
    match (prefix.is_empty(), head.is_empty()) {
        (true, _) => head.to_string(),
        (false, true) => prefix.to_string(),
        (false, false) => format!("{prefix}::{head}"),
    }
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start <= s.len() {
        parts.push(&s[start..]);
    }
    parts
}

fn resolve_rust_use_path(
    path: &str,
    meta: &RustFileMeta,
    mod_index: &HashMap<(String, Vec<String>), usize>,
    crate_roots: &HashMap<String, String>,
) -> Option<usize> {
    let segs: Vec<&str> = path
        .split("::")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let first = *segs.first()?;

    let lookup_longest = |crate_root: &str, target: &[String], min_len: usize| -> Option<usize> {
        let mut len = target.len();
        while len >= min_len {
            if let Some(&idx) = mod_index.get(&(crate_root.to_string(), target[..len].to_vec())) {
                return Some(idx);
            }
            if len == 0 {
                break;
            }
            len -= 1;
        }
        None
    };

    if first == "crate" {
        let rest: Vec<String> = segs[1..].iter().map(|s| (*s).to_string()).collect();
        return lookup_longest(&meta.crate_root, &rest, 0);
    }
    if first == "self" {
        let mut target = meta.segments.clone();
        target.extend(segs[1..].iter().map(|s| (*s).to_string()));
        return lookup_longest(&meta.crate_root, &target, meta.segments.len());
    }
    if first == "super" {
        let mut supers = 0usize;
        while segs.get(supers) == Some(&"super") {
            supers += 1;
        }
        if supers > meta.segments.len() {
            return None;
        }
        let base_len = meta.segments.len() - supers;
        let mut target = meta.segments[..base_len].to_vec();
        target.extend(segs[supers..].iter().map(|s| (*s).to_string()));
        return lookup_longest(&meta.crate_root, &target, base_len);
    }

    // Cross-crate workspace import (e.g. `ka_engine::hands::read`)
    if let Some(other_root) = crate_roots.get(first) {
        let rest: Vec<String> = segs[1..].iter().map(|s| (*s).to_string()).collect();
        if let Some(idx) = lookup_longest(other_root, &rest, 0) {
            return Some(idx);
        }
    }

    // Local sibling/root module import (Rust 2015 / flat directory repos like `use core::Foo;`)
    let local: Vec<String> = segs.iter().map(|s| (*s).to_string()).collect();
    lookup_longest(&meta.crate_root, &local, 1)
}

// --- TypeScript / JavaScript import extraction ---

fn resolve_ts_js_imports(
    file: &FileEntry,
    by_scan_rel: &HashMap<String, usize>,
    by_rel: &HashMap<String, usize>,
    out: &mut Vec<usize>,
) {
    let dir = parent_rel(&file.scan_rel);
    for raw in &file.lines {
        let code = strip_line_comment(raw, false);
        let trimmed = code.trim();
        if trimmed.is_empty() || is_block_comment_line(trimmed) {
            continue;
        }
        let mut specs = Vec::new();
        extract_ts_js_specifiers(trimmed, &mut specs);
        for spec in specs {
            if let Some(dst) = resolve_ts_js_specifier(&spec, dir, by_scan_rel, by_rel) {
                out.push(dst);
            }
        }
    }
}

fn extract_ts_js_specifiers(line: &str, out: &mut Vec<String>) {
    // 1. Side-effect import: `import './foo'` or `import "./foo"`
    if let Some(rest) = line.strip_prefix("import ") {
        let r = rest.trim_start();
        if (r.starts_with('\'') || r.starts_with('"'))
            && let Some((spec, _)) = parse_quoted_str(r)
        {
            out.push(spec);
        }
    }
    // 2. `from '...'` / `from "..."` (covers single- and multi-line import/export)
    let mut scan = line;
    while let Some(pos) = scan.find("from") {
        let before_ok = pos == 0
            || scan[..pos]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_whitespace() || c == '}' || c == '*');
        let after = &scan[pos + 4..];
        let after_ok = after
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || c == '\'' || c == '"');
        if before_ok && after_ok {
            let q = after.trim_start();
            if let Some((spec, _)) = parse_quoted_str(q) {
                out.push(spec);
            }
        }
        scan = after;
    }
    // 3. `require('...')` and dynamic `import('...')`
    for needle in ["require(", "import("] {
        let mut s = line;
        while let Some(pos) = s.find(needle) {
            let before_ok = pos == 0
                || s[..pos]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !c.is_alphanumeric() && c != '_' && c != '.');
            let after = &s[pos + needle.len()..];
            if before_ok && let Some((spec, _)) = parse_quoted_str(after.trim_start()) {
                out.push(spec);
            }
            s = after;
        }
    }
}

fn resolve_ts_js_specifier(
    spec: &str,
    from_dir: &str,
    by_scan_rel: &HashMap<String, usize>,
    by_rel: &HashMap<String, usize>,
) -> Option<usize> {
    const EXTS: &[&str] = &["ts", "tsx", "js", "jsx", "mjs", "cjs"];
    let try_base = |base_path: &str| -> Option<usize> {
        let lookup = |p: &str| by_scan_rel.get(p).or_else(|| by_rel.get(p)).copied();
        if let Some(hit) = lookup(base_path) {
            return Some(hit);
        }
        // Handle TS ESM imports that write `./core.js` for `./core.ts`
        let stem = base_path
            .strip_suffix(".js")
            .or_else(|| base_path.strip_suffix(".mjs"))
            .or_else(|| base_path.strip_suffix(".cjs"))
            .or_else(|| base_path.strip_suffix(".jsx"))
            .unwrap_or(base_path);
        for ext in EXTS {
            if let Some(hit) = lookup(&format!("{stem}.{ext}")) {
                return Some(hit);
            }
        }
        for ext in EXTS {
            if let Some(hit) = lookup(&format!("{base_path}/index.{ext}")) {
                return Some(hit);
            }
        }
        None
    };

    if spec.starts_with("./") || spec.starts_with("../") {
        let normalized = normalize_rel_join(from_dir, spec)?;
        return try_base(&normalized);
    }
    if let Some(stripped) = spec.strip_prefix("@/").or_else(|| spec.strip_prefix("~/")) {
        return try_base(stripped).or_else(|| try_base(&format!("src/{stripped}")));
    }
    // Root-relative local import without prefix (e.g., `src/core` or `utils/core`)
    try_base(spec).or_else(|| try_base(&format!("src/{spec}")))
}

// --- Python import extraction ---

fn resolve_python_imports(
    file: &FileEntry,
    by_scan_rel: &HashMap<String, usize>,
    by_rel: &HashMap<String, usize>,
    out: &mut Vec<usize>,
) {
    let dir = parent_rel(&file.scan_rel);
    let mut i = 0usize;
    while i < file.lines.len() {
        let code = strip_line_comment(&file.lines[i], true).trim();
        if let Some(rest) = code.strip_prefix("from ") {
            let mut stmt = rest.to_string();
            let mut j = i;
            if stmt.contains('(') && !stmt.contains(')') {
                while !stmt.contains(')') && j + 1 < file.lines.len() && j - i < 64 {
                    j += 1;
                    stmt.push(' ');
                    stmt.push_str(strip_line_comment(&file.lines[j], true).trim());
                }
            }
            if let Some((mod_part, names_part)) = stmt.split_once(" import ") {
                let mod_part = mod_part.trim();
                let dots = mod_part.bytes().take_while(|&b| b == b'.').count();
                let mod_tail = &mod_part[dots..];
                let names = parse_python_import_names(names_part);
                if dots > 0 {
                    if let Some(anchor) = pop_rel_parents(dir, dots.saturating_sub(1)) {
                        if !mod_tail.is_empty() {
                            let rel_mod = mod_tail.replace('.', "/");
                            let base_target = join_rel(&anchor, &rel_mod);
                            let mut matched_sub = false;
                            for name in &names {
                                let sub = join_rel(&base_target, name);
                                if let Some(dst) = lookup_py_module(&sub, by_scan_rel, by_rel) {
                                    out.push(dst);
                                    matched_sub = true;
                                }
                            }
                            if !matched_sub
                                && let Some(dst) =
                                    lookup_py_module(&base_target, by_scan_rel, by_rel)
                            {
                                out.push(dst);
                            }
                        } else {
                            for name in &names {
                                let target = join_rel(&anchor, name);
                                if let Some(dst) = lookup_py_module(&target, by_scan_rel, by_rel) {
                                    out.push(dst);
                                }
                            }
                        }
                    }
                } else {
                    let rel_mod = mod_tail.replace('.', "/");
                    let mut matched_sub = false;
                    for name in &names {
                        let sub = format!("{rel_mod}/{name}");
                        if let Some(dst) = resolve_py_abs_module(&sub, dir, by_scan_rel, by_rel) {
                            out.push(dst);
                            matched_sub = true;
                        }
                    }
                    if !matched_sub
                        && let Some(dst) = resolve_py_abs_module(&rel_mod, dir, by_scan_rel, by_rel)
                    {
                        out.push(dst);
                    }
                }
            }
            i = j + 1;
            continue;
        }

        if let Some(rest) = code.strip_prefix("import ") {
            for item in rest.split(',') {
                let module = item
                    .split_once(" as ")
                    .map(|(l, _)| l)
                    .unwrap_or(item)
                    .trim();
                if module.is_empty() {
                    continue;
                }
                let rel_mod = module.replace('.', "/");
                if let Some(dst) = resolve_py_abs_module(&rel_mod, dir, by_scan_rel, by_rel) {
                    out.push(dst);
                }
            }
        }
        i += 1;
    }
}

fn parse_python_import_names(raw: &str) -> Vec<String> {
    let cleaned = raw.trim().trim_start_matches('(').trim_end_matches(')');
    cleaned
        .split(',')
        .filter_map(|item| {
            let name = item
                .split_once(" as ")
                .map(|(l, _)| l)
                .unwrap_or(item)
                .trim();
            (is_ident(name)).then(|| name.to_string())
        })
        .collect()
}

fn lookup_py_module(
    rel_mod: &str,
    by_scan_rel: &HashMap<String, usize>,
    by_rel: &HashMap<String, usize>,
) -> Option<usize> {
    let lookup = |p: &str| by_scan_rel.get(p).or_else(|| by_rel.get(p)).copied();
    lookup(&format!("{rel_mod}.py"))
        .or_else(|| lookup(&format!("{rel_mod}/__init__.py")))
        .or_else(|| lookup(&format!("{rel_mod}.pyi")))
}

fn resolve_py_abs_module(
    rel_mod: &str,
    from_dir: &str,
    by_scan_rel: &HashMap<String, usize>,
    by_rel: &HashMap<String, usize>,
) -> Option<usize> {
    if let Some(hit) = lookup_py_module(rel_mod, by_scan_rel, by_rel) {
        return Some(hit);
    }
    if let Some(hit) = lookup_py_module(&format!("src/{rel_mod}"), by_scan_rel, by_rel) {
        return Some(hit);
    }
    // Check sibling/ancestor directories (common in sub-package / multi-lang repos).
    let mut cur = from_dir;
    while !cur.is_empty() {
        let cand = join_rel(cur, rel_mod);
        if let Some(hit) = lookup_py_module(&cand, by_scan_rel, by_rel) {
            return Some(hit);
        }
        cur = parent_rel(cur);
    }
    None
}

// --- Go import extraction ---

fn resolve_go_imports(
    file: &FileEntry,
    module_prefix: Option<&str>,
    go_pkg_files: &HashMap<String, Vec<usize>>,
    out: &mut Vec<usize>,
) {
    let mut specs = Vec::new();
    let mut in_block = false;
    for raw in &file.lines {
        let code = strip_line_comment(raw, false).trim();
        if code.is_empty() || is_block_comment_line(code) {
            continue;
        }
        if in_block {
            if code.starts_with(')') {
                in_block = false;
                continue;
            }
            if let Some(spec) = extract_first_double_quoted(code) {
                specs.push(spec);
            }
            continue;
        }
        if let Some(rest) = code.strip_prefix("import") {
            let r = rest.trim_start();
            if r.starts_with('(') {
                if !r.contains(')') {
                    in_block = true;
                } else if let Some(spec) = extract_first_double_quoted(r) {
                    specs.push(spec);
                }
            } else if rest.starts_with(' ') || rest.starts_with('\t') {
                if let Some(spec) = extract_first_double_quoted(r) {
                    specs.push(spec);
                }
            }
        }
    }

    for spec in specs {
        let rel_dir = if let Some(prefix) = module_prefix {
            if let Some(stripped) = spec.strip_prefix(&format!("{prefix}/")) {
                Some(stripped.to_string())
            } else if spec == prefix {
                Some(String::new())
            } else {
                None
            }
        } else {
            None
        };

        let matched_dir = rel_dir
            .filter(|d| go_pkg_files.contains_key(d))
            .or_else(|| {
                // Fallback suffix match against local package directories when no go.mod matches.
                go_pkg_files
                    .keys()
                    .filter(|d| !d.is_empty())
                    .filter(|d| spec == d.as_str() || spec.ends_with(&format!("/{d}")))
                    .max_by_key(|d| d.len())
                    .cloned()
            });

        if let Some(dir) = matched_dir
            && let Some(pkg_files) = go_pkg_files.get(&dir)
        {
            out.extend(pkg_files.iter().copied());
        }
    }
}

fn extract_first_double_quoted(s: &str) -> Option<String> {
    let start = s.find('"')?;
    let rest = &s[start + 1..];
    let end = rest.find('"')?;
    let val = &rest[..end];
    (!val.is_empty()).then(|| val.to_string())
}

// ---------------------------------------------------------------------------
// Small String / Path Utilities
// ---------------------------------------------------------------------------

fn strip_line_comment(line: &str, hash_comment: bool) -> &str {
    let bytes = line.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if escape {
            escape = false;
            i += 1;
            continue;
        }
        if (in_single || in_double) && b == b'\\' {
            escape = true;
            i += 1;
            continue;
        }
        if !in_double && b == b'\'' {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if !in_single && b == b'"' {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if !in_single && !in_double {
            if hash_comment && b == b'#' {
                return &line[..i];
            }
            if !hash_comment && b == b'/' && bytes.get(i + 1) == Some(&b'/') {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

fn is_block_comment_line(code: &str) -> bool {
    let t = code.trim_start();
    t.starts_with("/*") || t.starts_with('*')
}

fn parse_quoted_str(s: &str) -> Option<(String, &str)> {
    let quote = s.bytes().next()?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let rest = &s[1..];
    let end = rest.find(quote as char)?;
    let val = &rest[..end];
    (!val.is_empty()).then(|| (val.to_string(), &rest[end + 1..]))
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parent_rel(rel: &str) -> &str {
    rel.rsplit_once('/').map(|(p, _)| p).unwrap_or("")
}

fn join_rel(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        name.to_string()
    } else if name.is_empty() {
        dir.to_string()
    } else {
        format!("{dir}/{name}")
    }
}

fn pop_rel_parents(dir: &str, count: usize) -> Option<String> {
    let mut parts: Vec<&str> = dir.split('/').filter(|s| !s.is_empty()).collect();
    if count > parts.len() {
        return None;
    }
    parts.truncate(parts.len() - count);
    Some(parts.join("/"))
}

fn normalize_rel_join(dir: &str, spec: &str) -> Option<String> {
    let mut parts: Vec<&str> = dir.split('/').filter(|s| !s.is_empty()).collect();
    for seg in spec.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            other => parts.push(other),
        }
    }
    Some(parts.join("/"))
}

fn scope_label(root: &Path, base: &Path) -> String {
    match root.strip_prefix(base) {
        Ok(rel) if rel.as_os_str().is_empty() => ".".to_string(),
        Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
        Err(_) => root.to_string_lossy().replace('\\', "/"),
    }
}

fn truncate_snippet(s: &str, cap: usize) -> String {
    if s.chars().count() > cap {
        let cut: String = s.chars().take(cap).collect();
        format!("{cut}…")
    } else {
        s.to_string()
    }
}

fn cap_lines(mut lines: Vec<String>, max_lines: usize) -> String {
    let cap = max_lines.max(1);
    if lines.len() > cap {
        if cap == 1 {
            lines.truncate(1);
        } else {
            let omitted = lines.len() - (cap - 1);
            lines.truncate(cap - 1);
            lines.push(format!(
                "[...{omitted} more lines omitted (max_lines={cap})]"
            ));
        }
    }
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::atomic::{AtomicUsize, Ordering};

    use parking_lot::Mutex;

    use super::*;
    use crate::hands::{Ledger, Spill};

    fn tmp_repo(tag: &str) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ka-codemap-{}-{}-{tag}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn ctx_for(dir: &Path) -> HandContext {
        HandContext {
            extra_dirs: Vec::new(),
            cwd: dir.to_path_buf(),
            ledger: Arc::new(Mutex::new(Ledger::default())),
            spill: Arc::new(Spill::new()),
            snapshots: Arc::new(Mutex::new(crate::hands::snapshots::Snapshots::inert())),
            jobs: Arc::new(crate::hands::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        }
    }

    #[test]
    fn code_map_hand_is_registered_read_only_and_idempotent() {
        let reg = crate::hands::registry();
        let hand = reg
            .iter()
            .find(|h| h.def().name == "code_map")
            .expect("code_map must be registered in hands::registry()");
        let def = hand.def();
        assert_eq!(def.clearance, Clearance::Read);
        assert!(def.read_only, "code_map must be read_only");
        let idempotent = def.read_only && hand.clearance_for(&json!({})) == Clearance::Read;
        assert!(idempotent, "code_map must be idempotent");
    }

    #[tokio::test]
    async fn polyglot_repo_map_ranks_by_in_degree_and_skips_ignored() {
        let dir = tmp_repo("polyglot");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("web")).unwrap();
        std::fs::create_dir_all(dir.join("py")).unwrap();
        std::fs::create_dir_all(dir.join("generated")).unwrap();
        std::fs::create_dir_all(dir.join(".secret")).unwrap();

        // .gitignore ignores generated/ even without git init
        std::fs::write(dir.join(".gitignore"), "generated/\n").unwrap();
        std::fs::write(
            dir.join("generated/ignored.rs"),
            "use crate::core::Engine;\npub fn junk() {}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join(".secret/hidden.rs"),
            "use crate::core::Engine;\npub fn hidden() {}\n",
        )
        .unwrap();

        // Rust core module imported by 3 Rust files -> in-degree 3
        std::fs::write(
            dir.join("src/core.rs"),
            "pub struct Engine {\n    pub count: usize,\n}\n\nimpl Engine {\n    pub fn run(&self) -> usize {\n        self.count + 1\n    }\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/lib.rs"),
            "pub mod core;\npub mod alpha;\npub mod beta;\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/alpha.rs"),
            "use crate::core::Engine;\n\npub fn run_alpha(e: &Engine) -> usize {\n    e.run()\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/beta.rs"),
            "use super::core::{self, Engine};\n\npub fn run_beta() -> usize {\n    let e = Engine { count: 2 };\n    e.run()\n}\n",
        )
        .unwrap();

        // TypeScript hub imported by 2 files -> in-degree 2
        std::fs::write(
            dir.join("web/shared.ts"),
            "export function formatScore(n: number): string {\n  return String(n);\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("web/view.ts"),
            "import { formatScore } from './shared';\nexport function renderView() {\n  return formatScore(1);\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("web/worker.js"),
            "const { formatScore } = require('./shared');\nfunction work() {\n  return formatScore(2);\n}\n",
        )
        .unwrap();

        // Python hub imported by 1 file -> in-degree 1
        std::fs::write(
            dir.join("py/util.py"),
            "def normalize(text):\n    return text.strip()\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("py/app.py"),
            "from util import normalize\n\ndef main():\n    return normalize(' hi ')\n",
        )
        .unwrap();

        let ctx = ctx_for(&dir);
        let out = CodeMapHand::new().execute(&json!({}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);

        // Ignored and hidden files must be excluded
        assert!(
            !out.content.contains("ignored.rs"),
            ".gitignore must be respected:\n{}",
            out.content
        );
        assert!(
            !out.content.contains("hidden.rs"),
            "hidden directories must be skipped:\n{}",
            out.content
        );

        // Fan-in counts across Rust (3), TS (2), Python (1)
        assert!(
            out.content.contains("src/core.rs [in:3 out:0]"),
            "Rust core fan-in should be 3:\n{}",
            out.content
        );
        assert!(
            out.content.contains("web/shared.ts [in:2 out:0]"),
            "TS shared fan-in should be 2:\n{}",
            out.content
        );
        assert!(
            out.content.contains("py/util.py [in:1 out:0]"),
            "Python util fan-in should be 1:\n{}",
            out.content
        );

        // Ranking order: src/core.rs (in:3) < web/shared.ts (in:2) < in:1 modules < leaf files (in:0)
        let pos_core = out.content.find("src/core.rs").unwrap();
        let pos_shared = out.content.find("web/shared.ts").unwrap();
        let pos_util = out.content.find("py/util.py").unwrap();
        let pos_app = out.content.find("py/app.py").unwrap();
        let pos_view = out.content.find("web/view.ts").unwrap();
        let pos_worker = out.content.find("web/worker.js").unwrap();
        assert!(
            pos_core < pos_shared && pos_shared < pos_util,
            "core modules must rank strictly by fan-in:\n{}",
            out.content
        );
        assert!(
            pos_util < pos_app && pos_util < pos_view && pos_util < pos_worker,
            "imported module must rank above in:0 leaf files:\n{}",
            out.content
        );

        // Line cap strictly enforced
        let capped = CodeMapHand::new()
            .execute(&json!({"max_lines": 4}), &ctx)
            .await;
        assert!(!capped.is_error, "{}", capped.content);
        assert_eq!(
            capped.content.lines().count(),
            4,
            "max_lines=4 must produce at most 4 lines:\n{}",
            capped.content
        );
        assert!(
            capped.content.contains("more lines omitted (max_lines=4)"),
            "{}",
            capped.content
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn symbol_blast_radius_lists_definitions_callers_and_importers() {
        let dir = tmp_repo("blast");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("src/core.rs"),
            "pub struct Engine {\n    pub x: u32,\n}\n\nimpl Engine {\n    pub fn run(&self) -> u32 {\n        self.x + 1\n    }\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/a.rs"),
            "use crate::core::Engine;\n\npub fn caller_a(e: &Engine) -> u32 {\n    e.run()\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/b.rs"),
            "use crate::core::Engine;\n\npub fn caller_b() -> u32 {\n    // comment mentioning Engine::run\n    let eng = Engine { x: 7 };\n    eng.run()\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src/unrelated.rs"),
            "pub struct Runner;\nimpl Runner {\n    pub fn run(&self) -> u32 {\n        0\n    }\n}\n",
        )
        .unwrap();

        let ctx = ctx_for(&dir);

        // Qualified method blast-radius
        let out = CodeMapHand::new()
            .execute(&json!({"symbol": "Engine::run"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("Definitions (1):"), "{}", out.content);
        assert!(
            out.content.contains("src/core.rs:6-8  fn Engine::run"),
            "{}",
            out.content
        );
        assert!(
            out.content.contains("src/a.rs:4  [in caller_a]  e.run()"),
            "{}",
            out.content
        );
        assert!(
            out.content.contains("src/b.rs:6  [in caller_b]  eng.run()"),
            "{}",
            out.content
        );
        assert!(
            !out.content.contains("src/b.rs:4"),
            "comment line must not be listed as caller:\n{}",
            out.content
        );
        assert!(
            !out.content.contains("unrelated.rs"),
            "unrelated Runner::run must not leak into Engine::run callers:\n{}",
            out.content
        );
        assert!(
            out.content.contains("Directly Imported By (2):"),
            "{}",
            out.content
        );
        assert!(
            out.content.contains("src/a.rs (imports src/core.rs)"),
            "{}",
            out.content
        );
        assert!(
            out.content.contains("src/b.rs (imports src/core.rs)"),
            "{}",
            out.content
        );

        // Bare type blast-radius
        let bare = CodeMapHand::new()
            .execute(&json!({"symbol": "Engine"}), &ctx)
            .await;
        assert!(!bare.is_error, "{}", bare.content);
        assert!(
            bare.content.contains("src/core.rs:1-3  struct Engine"),
            "{}",
            bare.content
        );
        assert!(bare.content.contains("src/a.rs:1"), "{}", bare.content);
        assert!(bare.content.contains("src/b.rs:5"), "{}", bare.content);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn go_package_imports_compute_fan_in() {
        let dir = tmp_repo("go");
        std::fs::create_dir_all(dir.join("core")).unwrap();
        std::fs::create_dir_all(dir.join("cmd")).unwrap();
        std::fs::write(dir.join("go.mod"), "module example.com/demo\n\ngo 1.22\n").unwrap();
        std::fs::write(
            dir.join("core/core.go"),
            "package core\n\nfunc Compute() int {\n\treturn 42\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("cmd/main.go"),
            "package main\n\nimport (\n\t\"fmt\"\n\t\"example.com/demo/core\"\n)\n\nfunc main() {\n\tfmt.Println(core.Compute())\n}\n",
        )
        .unwrap();

        let ctx = ctx_for(&dir);
        let out = CodeMapHand::new().execute(&json!({}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("core/core.go [in:1 out:0]"),
            "Go package import must resolve:\n{}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn code_map_uses_ready_lsp_document_symbol_and_references() {
        let dir = tmp_repo("lsp");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/core.rs"), "pub struct Widget;\n").unwrap();
        std::fs::write(
            dir.join("src/use_it.rs"),
            "use crate::core::Widget;\npub fn make() -> Widget { Widget }\n",
        )
        .unwrap();

        let fake = dir.join("fake_lsp.py");
        let root = dir.display().to_string().replace('\\', "/");
        std::fs::write(
            &fake,
            format!(
                r#"import sys, json
root = {root:?}
def send(o):
    b = json.dumps(o).encode()
    sys.stdout.buffer.write(("Content-Length: %d\r\n\r\n" % len(b)).encode() + b)
    sys.stdout.buffer.flush()
def reply(msg, result):
    send({{"jsonrpc": "2.0", "id": msg["id"], "result": result}})
while True:
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            sys.exit(0)
        if line in (b"\r\n", b"\n"):
            break
        if line.lower().startswith(b"content-length:"):
            length = int(line.split(b":")[1].strip())
    if length is None:
        continue
    msg = json.loads(sys.stdin.buffer.read(length))
    method = msg.get("method")
    if method == "initialize":
        reply(msg, {{"capabilities": {{}}}})
    elif method == "textDocument/documentSymbol":
        uri = msg["params"]["textDocument"]["uri"]
        if uri.endswith("core.rs"):
            reply(msg, [{{"name": "Widget", "kind": 23,
                          "range": {{"start": {{"line": 0, "character": 0}},
                                    "end": {{"line": 0, "character": 18}}}}}}])
        else:
            reply(msg, [{{"name": "make", "kind": 12,
                          "range": {{"start": {{"line": 1, "character": 0}},
                                    "end": {{"line": 1, "character": 34}}}}}}])
    elif method == "textDocument/references":
        reply(msg, [{{"uri": "file://" + root + "/src/use_it.rs",
                      "range": {{"start": {{"line": 1, "character": 17}}}}}}])
"#
            ),
        )
        .unwrap();

        let mgr = Arc::new(LspManager::new(
            &dir,
            &crate::config::Lsp {
                enable: Some(true),
                commands: Some(
                    [("rust".to_string(), format!("python3 {}", fake.display()))]
                        .into_iter()
                        .collect(),
                ),
                write_through: None,
            },
        ));
        mgr.start_all();
        // Wait briefly for the tiny fake server handshake to complete.
        for _ in 0..40 {
            if mgr.is_ready("rust") {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(mgr.is_ready("rust"), "fake LSP server did not become ready");

        let ctx = ctx_for(&dir);
        let out = CodeMapHand::with_lsp(mgr)
            .execute(&json!({"symbol": "Widget"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("defs: lsp, refs: lsp"),
            "expected LSP-backed definitions and references:\n{}",
            out.content
        );
        assert!(out.content.contains("src/use_it.rs:2"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
