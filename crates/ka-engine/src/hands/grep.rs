//! The grep hand: Rust-regex content search over gitignore-aware walks,
//! with instructive errors for unsupported constructs.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use super::{Hand, HandContext, HandDef, ToolOutput};

/// Maximum matching lines returned per file.
pub const PER_FILE_CAP: usize = 20;
/// Maximum matching lines returned in total.
pub const TOTAL_CAP: usize = 200;
/// Per-line character cap.
pub const LINE_CAP: usize = 512;
/// Maximum files scanned.
pub const FILE_CAP: usize = 10_000;
/// Files larger than this are skipped with a note (whole-file reads).
pub const MAX_SCAN_BYTES: u64 = 8 * 1024 * 1024;
/// Below this many candidate files the walk scans sequentially — thread
/// handoff costs more than it saves.
const PARALLEL_THRESHOLD: usize = 16;
/// Upper bound on scan worker threads.
const MAX_SCAN_WORKERS: usize = 8;

/// The grep tool.
pub struct GrepHand;

impl Hand for GrepHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "grep".to_string(),
            description: "Search file contents with a regular expression (Rust regex syntax: \
                no lookaround/backreferences). Returns `path:line:text` (or context with \
                `path-line-text`), capped. Supports glob filters (basename or repo-relative \
                path like `src/**/*.rs`), case-insensitive/fixed-string/multiline search, \
                context lines, and files_with_matches/count output modes."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regex (or literal with fixed_strings=true) to search for" },
                    "path": { "type": "string", "description": "Root directory or file (default: cwd)" },
                    "glob": { "type": "string", "description": "Only search files matching this glob (basename or relative path containing /)" },
                    "include_hidden": { "type": "boolean", "description": "Include hidden files and directories (default false)" },
                    "case_insensitive": { "type": "boolean", "description": "Case-insensitive match (default false)" },
                    "fixed_strings": { "type": "boolean", "description": "Treat pattern as a literal string, not a regex (default false)" },
                    "multiline": { "type": "boolean", "description": "Allow matches spanning line boundaries (default false)" },
                    "context_lines": { "type": "integer", "description": "Lines of context around each match (default 0)" },
                    "output_mode": { "type": "string", "enum": ["content", "files_with_matches", "count"], "description": "Output format (default content)" }
                },
                "required": ["pattern"]
            }),
            clearance: super::Clearance::Read,
            read_only: true,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
                return ToolOutput::err("grep: missing required 'pattern'");
            };
            let case_insensitive = args
                .get("case_insensitive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let fixed_strings = args
                .get("fixed_strings")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let multiline = args
                .get("multiline")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let include_hidden = args
                .get("include_hidden")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let context_lines = args
                .get("context_lines")
                .and_then(Value::as_u64)
                .map(|n| (n as usize).min(50))
                .unwrap_or(0);
            let output_mode = match args.get("output_mode").and_then(Value::as_str) {
                None | Some("content") => OutputMode::Content,
                Some("files_with_matches") => OutputMode::FilesWithMatches,
                Some("count") => OutputMode::Count,
                Some(other) => {
                    return ToolOutput::err(format!(
                        "grep: unknown output_mode {other:?} (expected content, files_with_matches, or count)"
                    ));
                }
            };
            let pattern = if fixed_strings {
                regex::escape(pattern)
            } else {
                pattern.to_string()
            };
            let mut builder = regex::RegexBuilder::new(&pattern);
            builder.case_insensitive(case_insensitive);
            if multiline {
                builder.multi_line(true).dot_matches_new_line(true);
            }
            let re = match builder.build() {
                Ok(r) => r,
                Err(e) => {
                    return ToolOutput::err(format!(
                        "grep: invalid regex: {e}\nhint: lookarounds ((?=..)) and backreferences (\\1) are not supported; restructure the pattern"
                    ));
                }
            };
            let roots = match args.get("path").and_then(Value::as_str) {
                Some(p) => vec![super::read::resolve(ctx, p)],
                None => ctx.workspace_roots(),
            };
            let glob_filter = match args.get("glob").and_then(Value::as_str) {
                Some(glob) => {
                    let Some(glob_re) = super::glob::glob_regex(glob) else {
                        return ToolOutput::err(format!("grep: invalid glob {glob:?}"));
                    };
                    Some(GlobFilter {
                        re: glob_re,
                        match_path: glob.contains('/'),
                    })
                }
                None => None,
            };
            let opts = ScanOptions {
                context_lines,
                multiline,
                output_mode,
                include_hidden,
                absolute: false,
            };

            // The walk + per-file reads are blocking filesystem work: run
            // them on the blocking pool so the async runtime (ka runs a
            // single-threaded executor) keeps pumping events — TUI redraw,
            // bash previews, interrupts — while a repo-wide search works.
            let joined = tokio::task::spawn_blocking(move || {
                let mut out = String::new();
                for (idx, root) in roots.iter().enumerate() {
                    let mut root_opts = opts;
                    root_opts.absolute = idx > 0;
                    let chunk = search(root, &re, glob_filter.as_ref(), &root_opts);
                    if !chunk.is_empty() {
                        out.push_str(&chunk);
                    }
                }
                out
            })
            .await
            .map_err(|e| format!("grep: scan task failed: {e}"));
            match joined {
                Ok(out) if out.is_empty() => ToolOutput::ok("no matches"),
                Ok(out) => ToolOutput::ok(out),
                Err(msg) => ToolOutput::err(msg),
            }
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Content,
    FilesWithMatches,
    Count,
}

struct GlobFilter {
    re: regex::Regex,
    match_path: bool,
}

#[derive(Clone, Copy)]
struct ScanOptions {
    context_lines: usize,
    multiline: bool,
    output_mode: OutputMode,
    include_hidden: bool,
    /// Render absolute paths instead of paths relative to the scan root
    /// (extra multi-root workspace roots).
    absolute: bool,
}

/// Blocking worker: one full search, returning the rendered output
/// (empty = no matches). Output order is the walk order — deterministic
/// whether the scan ran sequentially or across threads.
fn search(
    root: &std::path::Path,
    re: &regex::Regex,
    glob_filter: Option<&GlobFilter>,
    opts: &ScanOptions,
) -> String {
    if root.is_file() {
        let hits = scan_one(root, root, re, opts);
        return assemble(
            root,
            &[(root.to_path_buf(), hits)],
            false,
            opts.output_mode,
            opts.absolute,
        );
    }

    let (files, truncated) = collect_candidates(root, glob_filter, opts.include_hidden);
    let results = if files.len() < PARALLEL_THRESHOLD {
        scan_sequential(&files, root, re, opts)
    } else {
        scan_parallel(&files, root, re, opts)
    };
    assemble(root, &results, truncated, opts.output_mode, opts.absolute)
}

/// Walk the root collecting candidate files (metadata + gitignore
/// checks only — no contents). Stopping at FILE_CAP with entries left
/// over means the results were capped.
fn collect_candidates(
    root: &std::path::Path,
    glob_filter: Option<&GlobFilter>,
    include_hidden: bool,
) -> (Vec<PathBuf>, bool) {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut truncated = false;
    let walker = ignore::WalkBuilder::new(root)
        .hidden(!include_hidden)
        .git_ignore(true)
        .git_global(true)
        .add_custom_ignore_filename(".kaignore")
        .build();
    for entry in walker.flatten() {
        if files.len() >= FILE_CAP {
            truncated = true;
            break;
        }
        let path = entry.path();
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        if let Some(filter) = glob_filter {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let target = if filter.match_path {
                rel.as_str()
            } else {
                name.as_str()
            };
            if !filter.re.is_match(target) {
                continue;
            }
        }
        files.push(path.to_path_buf());
    }
    (files, truncated)
}

/// In-order scan of every candidate (small searches: thread handoff
/// costs more than it saves).
fn scan_sequential(
    files: &[PathBuf],
    root: &std::path::Path,
    re: &regex::Regex,
    opts: &ScanOptions,
) -> Vec<(PathBuf, FileHits)> {
    files
        .iter()
        .map(|path| (path.clone(), scan_one(path, root, re, opts)))
        .collect()
}

/// Scoped worker threads sharing an index cursor over the candidate
/// list. Results land back in walk order, so assembly is byte-identical
/// to the sequential scan.
fn scan_parallel(
    files: &[PathBuf],
    root: &std::path::Path,
    re: &regex::Regex,
    opts: &ScanOptions,
) -> Vec<(PathBuf, FileHits)> {
    let mut results: Vec<(PathBuf, FileHits)> = Vec::with_capacity(files.len());
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MAX_SCAN_WORKERS)
        .min(files.len())
        .max(1);
    let cursor = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<(usize, FileHits)>();
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let tx = tx.clone();
            let cursor = &cursor;
            scope.spawn(move || {
                loop {
                    let i = cursor.fetch_add(1, Ordering::Relaxed);
                    if i >= files.len() {
                        break;
                    }
                    let hits = scan_one(&files[i], root, re, opts);
                    if tx.send((i, hits)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut slots: Vec<Option<FileHits>> = files.iter().map(|_| None).collect();
        for (i, hits) in rx {
            slots[i] = Some(hits);
        }
        for (path, slot) in files.iter().zip(slots) {
            results.push((path.clone(), slot.unwrap_or_else(FileHits::none)));
        }
    });
    results
}

/// Matching lines of one file. `capped` records that PER_FILE_CAP hits
/// stopped collecting content rows — the marker row does not consume
/// the total budget.
struct FileHits {
    rows: Vec<(usize, String, bool)>,
    match_count: usize,
    capped: bool,
    note: Option<String>,
}

impl FileHits {
    fn none() -> Self {
        Self {
            rows: Vec::new(),
            match_count: 0,
            capped: false,
            note: None,
        }
    }
}

fn cap_line(line: &str) -> String {
    match line.char_indices().nth(LINE_CAP) {
        Some((idx, _)) => line[..idx].to_string(),
        None => line.to_string(),
    }
}

/// Scan one file (binary, unreadable, or over MAX_SCAN_BYTES → note or
/// no hits).
fn scan_one(
    path: &std::path::Path,
    root: &std::path::Path,
    re: &regex::Regex,
    opts: &ScanOptions,
) -> FileHits {
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.len() > MAX_SCAN_BYTES {
            let rel = if opts.absolute {
                path
            } else {
                path.strip_prefix(root).unwrap_or(path)
            };
            return FileHits {
                rows: Vec::new(),
                match_count: 0,
                capped: false,
                note: Some(format!(
                    "{}:[...file is {} bytes, over the {}-byte scan cap; skipped]",
                    rel.display(),
                    meta.len(),
                    MAX_SCAN_BYTES
                )),
            };
        }
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return FileHits::none(); // binary or unreadable: skip silently
    };
    if text.contains('\0') {
        return FileHits::none();
    }
    let mut hits = FileHits::none();
    if opts.multiline {
        for m in re.find_iter(&text) {
            hits.match_count += 1;
            if hits.rows.len() >= PER_FILE_CAP {
                hits.capped = true;
                continue;
            }
            let start_line = 1 + text[..m.start()].bytes().filter(|&b| b == b'\n').count();
            let snippet = m.as_str().replace('\r', "").replace('\n', "\\n");
            hits.rows.push((start_line, cap_line(&snippet), true));
        }
        return hits;
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut matched = vec![false; lines.len()];
    let mut match_lines: Vec<usize> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if re.is_match(line) {
            hits.match_count += 1;
            if match_lines.len() < PER_FILE_CAP {
                matched[i] = true;
                match_lines.push(i);
            } else {
                hits.capped = true;
            }
        }
    }
    if match_lines.is_empty() {
        return hits;
    }
    let context = opts.context_lines;
    let mut include = vec![false; lines.len()];
    for &i in &match_lines {
        let lo = i.saturating_sub(context);
        let hi = (i + context).min(lines.len().saturating_sub(1));
        for slot in include.iter_mut().take(hi + 1).skip(lo) {
            *slot = true;
        }
    }
    for (i, line) in lines.iter().enumerate() {
        if include[i] {
            hits.rows.push((i + 1, cap_line(line), matched[i]));
        }
    }
    hits
}

/// Render scanned files in walk order under the shared TOTAL_CAP budget
/// — the single assembly point for both scan paths.
fn assemble(
    root: &std::path::Path,
    results: &[(PathBuf, FileHits)],
    truncated: bool,
    mode: OutputMode,
    absolute: bool,
) -> String {
    let mut out = String::new();
    let mut total = 0usize;
    for (path, hits) in results {
        let rel = if absolute {
            path
        } else {
            path.strip_prefix(root).unwrap_or(path)
        };
        if let Some(note) = &hits.note {
            if mode == OutputMode::Content && total < TOTAL_CAP {
                out.push_str(note);
                out.push('\n');
                total += 1;
            }
            continue;
        }
        if hits.match_count == 0 {
            continue;
        }
        match mode {
            OutputMode::FilesWithMatches => {
                if total >= TOTAL_CAP {
                    break;
                }
                out.push_str(&format!("{}\n", rel.display()));
                total += 1;
            }
            OutputMode::Count => {
                if total >= TOTAL_CAP {
                    break;
                }
                out.push_str(&format!("{}:{}\n", rel.display(), hits.match_count));
                total += 1;
            }
            OutputMode::Content => {
                let mut emitted_all = true;
                for (line_no, text, is_match) in &hits.rows {
                    if total >= TOTAL_CAP {
                        emitted_all = false;
                        break;
                    }
                    if *is_match {
                        out.push_str(&format!("{}:{}:{}\n", rel.display(), line_no, text));
                    } else {
                        out.push_str(&format!("{}-{}-{}\n", rel.display(), line_no, text));
                    }
                    total += 1;
                }
                if emitted_all && hits.capped {
                    out.push_str(&format!("{}:[...per-file cap]\n", rel.display()));
                }
                if total >= TOTAL_CAP {
                    break;
                }
            }
        }
    }
    if total >= TOTAL_CAP || truncated {
        out.push_str("[...results capped]\n");
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;
    use crate::hands::{Ledger, Spill};

    fn content_opts() -> ScanOptions {
        ScanOptions {
            context_lines: 0,
            multiline: false,
            output_mode: OutputMode::Content,
            include_hidden: false,
            absolute: false,
        }
    }

    fn ctx_for(dir: &std::path::Path) -> HandContext {
        HandContext {
            extra_dirs: Vec::new(),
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
    async fn finds_matches_with_locations() {
        let dir = std::env::temp_dir().join(format!("ka-grep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/a.rs"), "fn one() {}\nfn two() {}\n").unwrap();
        std::fs::write(dir.join("src/b.txt"), "nothing here\n").unwrap();

        let ctx = ctx_for(&dir);
        let out = GrepHand
            .execute(&json!({"pattern": "fn \\w+\\(\\)"}), &ctx)
            .await;
        // Windows prints the native separator
        let text = out.content.replace('\\', "/");
        assert!(text.contains("src/a.rs:1:fn one() {}"), "{}", out.content);
        assert!(text.contains("src/a.rs:2:fn two() {}"), "{}", out.content);
        assert_eq!(out.content.matches("b.txt").count(), 0);

        let out = GrepHand
            .execute(&json!({"pattern": "fn", "glob": "*.txt"}), &ctx)
            .await;
        assert_eq!(out.content.trim(), "no matches");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn grep_skips_oversized_files() {
        let dir = std::env::temp_dir().join(format!("ka-grep-big-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // just over MAX_SCAN_BYTES
        let big = dir.join("big.log");
        let line = "needle in a very long haystack line\n";
        let reps = (MAX_SCAN_BYTES as usize) / line.len() + 2;
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&big).unwrap();
            for _ in 0..reps {
                f.write_all(line.as_bytes()).unwrap();
            }
        }
        assert!(std::fs::metadata(&big).unwrap().len() > MAX_SCAN_BYTES);
        let ctx = ctx_for(&dir);
        let out = GrepHand.execute(&json!({"pattern": "needle"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            out.content.contains("over the") && out.content.contains("scan cap; skipped"),
            "oversize note missing: {}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn instructive_error_on_lookaround() {
        let ctx = ctx_for(std::path::Path::new("/tmp"));
        let out = GrepHand.execute(&json!({"pattern": "(?=foo)"}), &ctx).await;
        assert!(out.is_error);
        assert!(out.content.contains("not supported"), "{}", out.content);
    }

    /// A corpus wide enough to take the PARALLEL scan path must render
    /// byte-identical output to the sequential scan — walk order, caps,
    /// markers — or the tool's output would depend on thread scheduling.
    /// Walk order is readdir order (unsorted, filesystem-dependent), so
    /// every assertion below is order-independent.
    #[test]
    fn parallel_scan_is_byte_identical_to_sequential() {
        let base = std::env::temp_dir().join(format!("ka-grep-par-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        // corpus A: per-file cap, long-line cap, binary skip, miss —
        // match total under TOTAL_CAP so every file lands in budget
        let dir = base.join("a");
        std::fs::create_dir_all(&dir).unwrap();
        for f in 0..30 {
            let mut body = String::new();
            for l in 0..200 {
                body.push_str(&format!("line {f}:{l} ordinary text\n"));
                if l % 100 == 0 {
                    body.push_str("line with NEEDLE ka-par here\n");
                }
            }
            std::fs::write(dir.join(format!("f{f:03}.txt")), body).unwrap();
        }
        let mut capped = String::new();
        for m in 0..PER_FILE_CAP + 5 {
            capped.push_str(&format!("match {m} NEEDLE ka-par\n"));
        }
        std::fs::write(dir.join("capped.txt"), capped).unwrap();
        let long: String = "x".repeat(LINE_CAP + 100);
        std::fs::write(dir.join("long.txt"), format!("NEEDLE {long}\n")).unwrap();
        std::fs::write(dir.join("bin.dat"), [0u8, 159, 146, 150, 0, 7]).unwrap();
        std::fs::write(dir.join("miss.txt"), "nothing at all\n").unwrap();
        // gitignore only applies inside git repos for the `ignore` crate
        std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&base)
            .output()
            .unwrap();

        let re = regex::Regex::new("NEEDLE").unwrap();
        let opts = content_opts();
        let (files, truncated) = collect_candidates(&dir, None, false);
        assert!(
            files.len() > PARALLEL_THRESHOLD,
            "corpus must take the parallel path"
        );
        let seq = assemble(
            &dir,
            &scan_sequential(&files, &dir, &re, &opts),
            truncated,
            opts.output_mode,
            false,
        );
        let par = assemble(
            &dir,
            &scan_parallel(&files, &dir, &re, &opts),
            truncated,
            opts.output_mode,
            false,
        );
        assert_eq!(seq, par, "parallel scan output must be byte-identical");
        assert!(
            seq.contains("capped.txt:20:match 19 NEEDLE ka-par"),
            "{seq}"
        );
        assert!(seq.contains("[...per-file cap]"), "{seq}");
        assert!(!seq.contains("[...results capped]"), "{seq}");
        assert!(!seq.contains("miss.txt"), "{seq}");
        // LINE_CAP: the long line is truncated, not passed through
        let long_row = seq.lines().find(|l| l.starts_with("long.txt:1:")).unwrap();
        let text = long_row.split_once(":1:").unwrap().1;
        assert_eq!(text.chars().count(), LINE_CAP);
        assert!(text.starts_with("NEEDLE "));

        // corpus B: 25 × 10 = 250 hits > TOTAL_CAP — the budget cut is
        // order-independent: exactly TOTAL_CAP rows plus the trailer
        let dir = base.join("b");
        std::fs::create_dir_all(&dir).unwrap();
        for f in 0..25 {
            let mut body = String::new();
            for m in 0..10 {
                body.push_str(&format!("hit {f}:{m} NEEDLE ka-par\n"));
            }
            body.push_str("filler\n");
            std::fs::write(dir.join(format!("g{f:03}.txt")), body).unwrap();
        }
        let (files, truncated) = collect_candidates(&dir, None, false);
        let seq = assemble(
            &dir,
            &scan_sequential(&files, &dir, &re, &opts),
            truncated,
            opts.output_mode,
            false,
        );
        let par = assemble(
            &dir,
            &scan_parallel(&files, &dir, &re, &opts),
            truncated,
            opts.output_mode,
            false,
        );
        assert_eq!(seq, par, "parallel scan output must be byte-identical");
        let rows = seq.lines().filter(|l| l.contains("NEEDLE")).count();
        assert_eq!(rows, TOTAL_CAP, "{seq}");
        assert!(seq.ends_with("[...results capped]\n"), "{seq}");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Throughput benchmark (not a contract): `cargo test --release -p
    /// ka-engine --lib grep_bench -- --ignored --nocapture` prints
    /// sequential vs parallel wall time over the same candidate list.
    #[test]
    #[ignore = "perf benchmark: run explicitly with --release"]
    fn grep_bench_sequential_vs_parallel() {
        let dir = std::env::temp_dir().join(format!("ka-grep-bench-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let body = "plain benchmark filler line\n".repeat(1_200);
        for f in 0..1_800 {
            let mut b = body.clone();
            if f % 10 == 0 {
                b.push_str("the grep_bench needle row\n");
            }
            std::fs::write(dir.join(format!("b{f:04}.txt")), b).unwrap();
        }
        let re = regex::Regex::new("grep_bench needle").unwrap();
        let opts = content_opts();
        let (files, truncated) = collect_candidates(&dir, None, false);
        assert_eq!(files.len(), 1_800);

        let mut seq_times = Vec::new();
        let mut par_times = Vec::new();
        for round in 0..3 {
            let t = std::time::Instant::now();
            let seq = assemble(
                &dir,
                &scan_sequential(&files, &dir, &re, &opts),
                truncated,
                opts.output_mode,
                false,
            );
            seq_times.push(t.elapsed());
            let t = std::time::Instant::now();
            let par = assemble(
                &dir,
                &scan_parallel(&files, &dir, &re, &opts),
                truncated,
                opts.output_mode,
                false,
            );
            par_times.push(t.elapsed());
            assert_eq!(seq, par, "round {round}");
        }
        let seq_best = *seq_times.iter().min().unwrap();
        let par_best = *par_times.iter().min().unwrap();
        println!(
            "grep bench ({} files, {} MB): sequential best {:?}, parallel best {:?} ({:.1}x)",
            files.len(),
            1800 * body.len() / 1_000_000,
            seq_best,
            par_best,
            seq_best.as_secs_f64() / par_best.as_secs_f64(),
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Responsiveness contract: ka runs a single-threaded executor, so
    /// grep's filesystem work MUST run on the blocking pool. If the
    /// scan ever executes inline in the hand future again, it stalls
    /// the whole runtime (TUI redraws, bash previews, interrupts) for
    /// the whole walk — and this test fails with zero ticks.
    #[tokio::test]
    async fn grep_does_not_block_the_runtime() {
        let dir = std::env::temp_dir().join(format!("ka-grep-live-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let filler = "filler line for the grep responsiveness corpus\n".repeat(700);
        for f in 0..1_200 {
            let mut body = filler.clone();
            if f % 400 == 0 {
                body.push_str("the responsiveness NEEDLE row\n");
            }
            std::fs::write(dir.join(format!("n{f:04}.txt")), body).unwrap();
        }
        let ctx = ctx_for(&dir);
        let args = json!({"pattern": "responsiveness NEEDLE"});

        // Calibrate: how long does one full grep take on this machine?
        let t0 = std::time::Instant::now();
        let out = GrepHand.execute(&args, &ctx).await;
        let scan_ms = t0.elapsed().as_millis() as u64;
        assert!(out.content.contains("NEEDLE row"), "{}", out.content);
        assert!(
            scan_ms >= 8,
            "corpus too small to prove non-blocking ({scan_ms} ms) — grow it"
        );

        // Re-run with a timer a fraction of the scan time: ticks must
        // fire WHILE the grep future is still pending. An inline
        // (runtime-blocking) scan lets zero ticks through.
        let (done_tx, mut done_rx) = tokio::sync::oneshot::channel::<()>();
        let ctx2 = ctx_for(&dir);
        let args2 = json!({"pattern": "responsiveness NEEDLE"});
        let task = tokio::spawn(async move {
            let out = GrepHand.execute(&args2, &ctx2).await;
            let _ = done_tx.send(());
            out
        });
        let period_ms = (scan_ms / 8).max(1);
        let mut interval = tokio::time::interval(std::time::Duration::from_millis(period_ms));
        let mut ticks = 0usize;
        let started = std::time::Instant::now();
        let raced = tokio::time::timeout(std::time::Duration::from_secs(60), async {
            loop {
                tokio::select! {
                    biased;
                    _ = &mut done_rx => break,
                    _ = interval.tick() => {
                        ticks += 1;
                        if ticks > 64 { break; }
                    }
                }
            }
        })
        .await;
        assert!(raced.is_ok(), "grep + timer race timed out");
        // the timed scan may run faster than the calibrated one (a warm
        // file cache, an antivirus that scanned the fresh corpus once):
        // judge the ticks against its own duration
        let elapsed_ms = started.elapsed().as_millis() as u64;
        if elapsed_ms >= 4 * period_ms {
            assert!(
                ticks >= 2,
                "runtime starved during grep: {ticks} ticks in a {elapsed_ms} ms scan \
                 (period {period_ms} ms) — the walk is blocking the executor again"
            );
        }
        let out = task.await.unwrap();
        assert!(out.content.contains("NEEDLE row"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The unicode-table trim: `\p{...}` categories/scripts are outside
    /// the compiled feature set, so the pattern must fail INSTRUCTIVELY
    /// (a clean tool error naming the problem) — never silently match.
    #[tokio::test]
    async fn unicode_category_patterns_error_cleanly() {
        let ctx = ctx_for(&std::env::temp_dir());
        let out = GrepHand
            .execute(&json!({"pattern": "\\p{Greek}"}), &ctx)
            .await;
        assert!(out.is_error, "{}", out.content);
        assert!(
            out.content.contains("invalid regex"),
            "the pattern error is surfaced: {}",
            out.content
        );
        // core unicode semantics SURVIVE the trim: perl classes and
        // case-insensitive folding stay Unicode-aware
        let out = GrepHand
            .execute(&json!({"pattern": "(?i)CAFÉ", "path": "*"}), &ctx)
            .await;
        assert!(
            !out.is_error,
            "unicode-perl/case patterns compile: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn search_options_modes_context_and_path_glob() {
        let dir = std::env::temp_dir().join(format!("ka-grep-opts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src/nested")).unwrap();
        std::fs::create_dir_all(dir.join("other")).unwrap();
        std::fs::create_dir_all(dir.join(".hidden")).unwrap();
        std::fs::write(
            dir.join("src/a.rs"),
            "alpha\nneedle one\ncontext before\nneedle two\n",
        )
        .unwrap();
        std::fs::write(dir.join("src/nested/b.rs"), "needle nested\nNeedle Cap\n").unwrap();
        std::fs::write(dir.join("other/x.rs"), "needle outside\n").unwrap();
        std::fs::write(dir.join(".hidden/h.rs"), "needle hidden\n").unwrap();
        std::fs::write(dir.join("src/ignored.rs"), "needle ignored\n").unwrap();
        std::fs::write(dir.join(".kaignore"), "ignored.rs\n").unwrap();
        std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&dir)
            .output()
            .unwrap();
        let ctx = ctx_for(&dir);

        // repo-relative path glob (contains `/`)
        let out = GrepHand
            .execute(&json!({"pattern": "needle", "glob": "src/**/*.rs"}), &ctx)
            .await;
        // Windows prints the native separator
        let text = out.content.replace('\\', "/");
        assert!(text.contains("src/a.rs"), "{}", out.content);
        assert!(text.contains("src/nested/b.rs"), "{}", out.content);
        assert!(!out.content.contains("other/x.rs"), "{}", out.content);
        assert!(
            !out.content.contains("ignored.rs"),
            ".kaignore excluded: {}",
            out.content
        );

        // case-insensitive
        let out = GrepHand
            .execute(
                &json!({"pattern": "needle", "case_insensitive": true}),
                &ctx,
            )
            .await;
        assert!(out.content.contains("Needle Cap"), "{}", out.content);

        // fixed strings
        let out = GrepHand
            .execute(&json!({"pattern": "needle o", "fixed_strings": true}), &ctx)
            .await;
        assert!(out.content.contains("needle one"), "{}", out.content);
        assert!(!out.is_error);

        // multiline
        let out = GrepHand
            .execute(
                &json!({"pattern": "needle one.*needle two", "multiline": true}),
                &ctx,
            )
            .await;
        assert!(out.content.contains("needle one"), "{}", out.content);
        assert!(
            out.content.contains("needle two"),
            "multiline match: {}",
            out.content
        );

        // context lines
        let out = GrepHand
            .execute(&json!({"pattern": "needle one", "context_lines": 1}), &ctx)
            .await;
        let text = out.content.replace('\\', "/");
        assert!(text.contains("src/a.rs-1-alpha"), "{}", out.content);
        assert!(text.contains("src/a.rs:2:needle one"), "{}", out.content);
        assert!(
            text.contains("src/a.rs-3-context before"),
            "{}",
            out.content
        );

        // files_with_matches and count modes
        let out = GrepHand
            .execute(
                &json!({"pattern": "needle", "glob": "src/**/*.rs", "output_mode": "files_with_matches"}),
                &ctx,
            )
            .await;
        assert!(
            out.content.lines().all(|l| !l.contains(':')),
            "{}",
            out.content
        );
        let text = out.content.replace('\\', "/");
        assert!(text.contains("src/a.rs"), "{}", out.content);
        assert!(!text.contains("other/x.rs"), "{}", out.content);

        let out = GrepHand
            .execute(
                &json!({"pattern": "needle", "path": "src/a.rs", "output_mode": "count"}),
                &ctx,
            )
            .await;
        assert!(out.content.contains(":2"), "{}", out.content);

        // include_hidden
        let out = GrepHand
            .execute(&json!({"pattern": "needle hidden"}), &ctx)
            .await;
        assert!(
            !out.content.contains("h.rs"),
            "hidden skipped: {}",
            out.content
        );
        let out = GrepHand
            .execute(
                &json!({"pattern": "needle hidden", "include_hidden": true}),
                &ctx,
            )
            .await;
        assert!(out.content.contains("h.rs"), "{}", out.content);
        assert_eq!(FILE_CAP, 10_000);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
