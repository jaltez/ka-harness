//! Structural AST search and rewrite hands backed by the external
//! `ast-grep` (`sg`) CLI: zero binary bloat, data-driven, clearance gated.
//!
//! `ast_grep` (Read) runs `sg run --pattern … --lang … --json …`.
//! `ast_edit` (Write) discovers the exact affected files with a JSON dry
//! run, enforces `protected::reason`, the active task contract and
//! pre-mutation `/undo` snapshots on every affected file, then applies
//! `--update-all` to those exact files only.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};
use crate::spawn::{config_child_command, run_to_completion, sh_quote};

/// Instructive error when no ast-grep binary is available.
pub const MISSING_BINARY: &str = "ast-grep not found on PATH (set `[tools.ast] binary` to name \
    another install); install via `cargo install ast-grep` or use grep/edit";

/// Output cap before spilling the full text (bytes).
const OUTPUT_CAP: usize = 32 * 1024;
/// Tool subprocess timeout (ms).
const TIMEOUT_MS: u64 = 60_000;

/// Resolve the ast-grep binary: explicit config first, then `ast-grep`
/// on PATH. Bare `sg` is never resolved from PATH: on Debian-family
/// hosts that name is shadow-utils' setuid `newgrp`, not ast-grep.
pub fn resolve_binary(configured: Option<&str>) -> Result<PathBuf, String> {
    if let Some(raw) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        return which(raw)
            .ok_or_else(|| format!("ast-grep binary {raw:?} not found; {MISSING_BINARY}"));
    }
    which("ast-grep").ok_or_else(|| MISSING_BINARY.to_string())
}

/// PATH lookup (no new crates): uses the name verbatim when it carries a
/// path separator, else walks `PATH` in order.
fn which(name: &str) -> Option<PathBuf> {
    let direct = Path::new(name);
    if name.contains('/') || name.contains('\\') {
        return direct.is_file().then(|| direct.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Cap `text`, parking the full output in `ctx.spill` when it exceeds
/// [`OUTPUT_CAP`].
fn cap_output(ctx: &HandContext, text: String) -> (String, Option<String>) {
    if text.len() <= OUTPUT_CAP {
        return (text, None);
    }
    let pointer = ctx.spill.park(&text).ok();
    let head: String = text.chars().take(OUTPUT_CAP / 2).collect();
    let tail: String = text
        .chars()
        .rev()
        .take(OUTPUT_CAP / 2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let elided = text
        .chars()
        .count()
        .saturating_sub(head.chars().count() + tail.chars().count());
    let mut out = format!("{head}\n[…{elided} chars elided…]\n{tail}");
    if let Some(ptr) = &pointer {
        out.push_str(&format!("\n[output capped; full output at {ptr}]"));
    }
    (out, pointer)
}

/// Run the ast-grep binary with the given arguments. The argv is
/// single-quoted into the config-named-child launcher
/// ([`config_child_command`]): the session's `[sandbox]` policy wraps it
/// (fail-closed — a policy this host cannot enforce refuses the call)
/// and it runs on the core environment, never on ka's own environment,
/// so the parent's API keys stay out of a tool subprocess. A timeout
/// sweeps the whole process group ([`run_to_completion`]). The binary
/// path is interpolated as text, so it must be valid UTF-8. Returns
/// stdout on success, or an error carrying stderr.
async fn run_sg(
    binary: &Path,
    cwd: &Path,
    args: &[String],
    ctx: &HandContext,
) -> Result<String, String> {
    let mut quoted = vec![sh_quote(&binary.to_string_lossy())];
    quoted.extend(args.iter().map(|a| sh_quote(a)));
    let cmd = config_child_command(&quoted.join(" "), cwd, &ctx.child_launch())
        .map_err(|e| format!("ast-grep: {e}"))?;
    let output = run_to_completion(
        cmd,
        std::time::Duration::from_millis(TIMEOUT_MS),
        "ast-grep",
    )
    .await?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    if output.status.success() {
        Ok(stdout)
    } else {
        let detail = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        Err(format!(
            "ast-grep failed (exit {}): {detail}",
            output.status.code().unwrap_or(1)
        ))
    }
}

/// `ast_grep`: read-only structural search.
pub struct AstGrepHand {
    binary: Option<String>,
}

impl AstGrepHand {
    /// Auto-detect the binary on PATH.
    pub fn new() -> Self {
        Self { binary: None }
    }

    /// Configure an explicit binary name or path (`[tools.ast] binary`).
    pub fn with_binary(binary: Option<String>) -> Self {
        Self { binary }
    }
}

impl Default for AstGrepHand {
    fn default() -> Self {
        Self::new()
    }
}

impl Hand for AstGrepHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "ast_grep".to_string(),
            description: "Structural AST search via the external ast-grep (`sg`) CLI. \
                Returns matches as `file:line:col: text` (or raw ast-grep JSON with \
                `json: true`). Read-only; use grep/edit if ast-grep is not installed."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "ast-grep structural pattern (e.g. `foo($$$ARGS)`, `fn $NAME() { $$$BODY }`)" },
                    "lang": { "type": "string", "description": "Source language (rust, python, typescript, go, ...)" },
                    "path": { "type": "string", "description": "File or directory to search (default: cwd)" },
                    "json": { "type": "boolean", "description": "Return raw ast-grep JSON instead of compact lines (default false)" }
                },
                "required": ["pattern", "lang"]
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
            if crate::conventions::bare_mode() {
                return ToolOutput::err("ast_grep: unavailable in safe mode");
            }
            let Some(pattern) = args
                .get("pattern")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("ast_grep: missing required 'pattern'");
            };
            let Some(lang) = args
                .get("lang")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("ast_grep: missing required 'lang'");
            };
            let root = args
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|p| super::read::resolve(ctx, p))
                .unwrap_or_else(|| ctx.cwd.clone());
            let raw_json = args.get("json").and_then(Value::as_bool).unwrap_or(false);
            let binary = match resolve_binary(self.binary.as_deref()) {
                Ok(b) => b,
                Err(e) => return ToolOutput::err(e),
            };
            let argv = vec![
                "run".to_string(),
                "--pattern".to_string(),
                pattern.to_string(),
                "--lang".to_string(),
                lang.to_string(),
                "--json".to_string(),
                root.to_string_lossy().into_owned(),
            ];
            let stdout = match run_sg(&binary, &ctx.cwd, &argv, ctx).await {
                Ok(s) => s,
                Err(e) => return ToolOutput::err(e),
            };
            let trimmed = stdout.trim();
            if trimmed.is_empty() || trimmed == "[]" || trimmed == "null" {
                return ToolOutput::ok("no matches");
            }
            let rendered = if raw_json {
                trimmed.to_string()
            } else {
                match serde_json::from_str::<Value>(trimmed) {
                    Ok(Value::Array(items)) if items.is_empty() => {
                        return ToolOutput::ok("no matches");
                    }
                    Ok(Value::Array(items)) => {
                        let mut lines = Vec::with_capacity(items.len());
                        for item in &items {
                            let file = item
                                .get("file")
                                .and_then(Value::as_str)
                                .unwrap_or("<unknown>");
                            let line = item
                                .pointer("/range/start/line")
                                .and_then(Value::as_u64)
                                .map(|n| n + 1)
                                .unwrap_or(0);
                            let col = item
                                .pointer("/range/start/column")
                                .and_then(Value::as_u64)
                                .map(|n| n + 1)
                                .unwrap_or(0);
                            let text = item
                                .get("text")
                                .and_then(Value::as_str)
                                .map(|s| s.replace('\n', " "))
                                .unwrap_or_default();
                            lines.push(format!("{file}:{line}:{col}: {text}"));
                        }
                        format!("{} match(es)\n{}", items.len(), lines.join("\n"))
                    }
                    _ => trimmed.to_string(),
                }
            };
            let (capped, spill) = cap_output(ctx, rendered);
            ToolOutput {
                content: capped,
                is_error: false,
                spill,
                images: Vec::new(),
            }
        })
    }
}

/// `ast_edit`: structural rewrite with dry-run discovery + full safety.
pub struct AstEditHand {
    binary: Option<String>,
}

impl AstEditHand {
    /// Auto-detect the binary on PATH.
    pub fn new() -> Self {
        Self { binary: None }
    }

    /// Configure an explicit binary name or path (`[tools.ast] binary`).
    pub fn with_binary(binary: Option<String>) -> Self {
        Self { binary }
    }
}

impl Default for AstEditHand {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-file match counts from one `sg --json` dry run, keyed by the
/// resolved absolute path in deterministic (sorted) order.
fn discover_matches(stdout: &str, ctx: &HandContext) -> Result<BTreeMap<PathBuf, usize>, String> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(BTreeMap::new());
    }
    let value: Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("ast_edit: ast-grep returned invalid JSON: {e}"))?;
    let Some(items) = value.as_array() else {
        return Err("ast_edit: ast-grep JSON result is not an array".to_string());
    };
    let mut counts: BTreeMap<PathBuf, usize> = BTreeMap::new();
    for item in items {
        let Some(file) = item.get("file").and_then(Value::as_str) else {
            continue;
        };
        let resolved = super::read::resolve(ctx, file);
        let key = super::protected::normalize(&resolved);
        *counts.entry(key).or_insert(0) += 1;
    }
    Ok(counts)
}

/// Workspace-relative path against whichever root contains `file`, so
/// task contracts work with multi-root workspaces too.
fn contract_rel_path(ctx: &HandContext, file: &Path) -> String {
    let resolved = super::protected::canonicalize_deepest(file);
    for root in ctx.workspace_roots() {
        let canon_root = super::protected::canonicalize_deepest(&root);
        if let Ok(rel) = resolved.strip_prefix(&canon_root) {
            return crate::contract::normalize_rel_path(&rel.to_string_lossy());
        }
    }
    crate::contract::workspace_rel_path(&ctx.cwd, &file.to_string_lossy())
}

impl Hand for AstEditHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "ast_edit".to_string(),
            description: "Structural AST rewrite via the external ast-grep (`sg`) CLI. \
                Runs a JSON dry-run first to discover the exact affected files, refuses \
                protected paths and task-contract violations, snapshots every file for \
                `/undo` before rewriting, then applies `--update-all`. Pass \
                `dry_run: true` to list what would change without touching disk."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "ast-grep structural pattern" },
                    "rewrite": { "type": "string", "description": "ast-grep rewrite template (may use $NAME / $$$ARGS)" },
                    "lang": { "type": "string", "description": "Source language (rust, python, typescript, go, ...)" },
                    "path": { "type": "string", "description": "File or directory to rewrite (default: cwd)" },
                    "dry_run": { "type": "boolean", "description": "Only report affected files/matches (default false)" }
                },
                "required": ["pattern", "rewrite", "lang"]
            }),
            clearance: Clearance::Write,
            read_only: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            if crate::conventions::bare_mode() {
                return ToolOutput::err("ast_edit: unavailable in safe mode");
            }
            let Some(pattern) = args
                .get("pattern")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("ast_edit: missing required 'pattern'");
            };
            let Some(rewrite) = args.get("rewrite").and_then(Value::as_str) else {
                return ToolOutput::err("ast_edit: missing required 'rewrite'");
            };
            let Some(lang) = args
                .get("lang")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("ast_edit: missing required 'lang'");
            };
            let dry_run = args
                .get("dry_run")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let root = args
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(|p| super::read::resolve(ctx, p))
                .unwrap_or_else(|| ctx.cwd.clone());
            let binary = match resolve_binary(self.binary.as_deref()) {
                Ok(b) => b,
                Err(e) => return ToolOutput::err(e),
            };
            // Phase 1: dry-run discovery (`--json`) to find exact files/matches.
            let discover_args = vec![
                "run".to_string(),
                "--pattern".to_string(),
                pattern.to_string(),
                "--lang".to_string(),
                lang.to_string(),
                "--json".to_string(),
                root.to_string_lossy().into_owned(),
            ];
            let discovered = match run_sg(&binary, &ctx.cwd, &discover_args, ctx).await {
                Ok(s) => s,
                Err(e) => return ToolOutput::err(e),
            };
            let counts = match discover_matches(&discovered, ctx) {
                Ok(c) => c,
                Err(e) => return ToolOutput::err(e),
            };
            if counts.is_empty() {
                return ToolOutput::ok("ast_edit: no matches; nothing rewritten");
            }
            let total_matches: usize = counts.values().sum();

            // Phase 2: enforce protected paths, task contract, and
            // snapshot every affected file before any rewrite.
            let contract = ctx.ledger.lock().contract();
            for file in counts.keys() {
                let shown = file.to_string_lossy();
                if let Some(why) = super::protected::reason(&ctx.cwd, &shown) {
                    return ToolOutput::err(format!(
                        "ast_edit refused: {shown} is protected ({why})"
                    ));
                }
                if let Some(contract) = &contract {
                    let rel = contract_rel_path(ctx, file);
                    match crate::contract::check_write_path(contract, &rel) {
                        crate::contract::ContractVerdict::Allow => {}
                        crate::contract::ContractVerdict::Deny(reason)
                        | crate::contract::ContractVerdict::Ask(reason) => {
                            return ToolOutput::err(format!("ast_edit refused: {reason}"));
                        }
                    }
                }
            }
            let summary_lines: Vec<String> = counts
                .iter()
                .map(|(path, n)| format!("  {} ({n} match(es))", path.display()))
                .collect();
            if dry_run {
                return ToolOutput::ok(format!(
                    "ast_edit (dry-run): would rewrite {total_matches} match(es) in {} file(s)\n{}",
                    counts.len(),
                    summary_lines.join("\n")
                ));
            }
            for file in counts.keys() {
                if let Err(e) = ctx.snapshots.lock().snapshot(file) {
                    return ToolOutput::err(format!(
                        "ast_edit: snapshot before rewrite failed for {} ({e}); refusing to mutate",
                        file.display()
                    ));
                }
            }

            // Phase 3: apply `--update-all` to the exact discovered files.
            let mut apply_args = vec![
                "run".to_string(),
                "--pattern".to_string(),
                pattern.to_string(),
                "--lang".to_string(),
                lang.to_string(),
                "--rewrite".to_string(),
                rewrite.to_string(),
                "--update-all".to_string(),
            ];
            apply_args.extend(counts.keys().map(|p| p.to_string_lossy().into_owned()));
            if let Err(e) = run_sg(&binary, &ctx.cwd, &apply_args, ctx).await {
                return ToolOutput::err(e);
            }
            for file in counts.keys() {
                ctx.ledger.lock().drop_path(file);
            }
            let mut out = format!(
                "ast_edit: rewrote {total_matches} match(es) in {} file(s)\n{}",
                counts.len(),
                summary_lines.join("\n")
            );
            let (capped, spill) = cap_output(ctx, std::mem::take(&mut out));
            ToolOutput {
                content: capped,
                is_error: false,
                spill,
                images: Vec::new(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;
    use crate::hands::{Ledger, Spill};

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

    #[cfg(unix)]
    fn write_exec_script(path: &Path, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, body).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    fn fake_sg(dir: &Path, fixture: &str) -> PathBuf {
        let fixture_path = dir.join("sg-fixture.json");
        std::fs::write(&fixture_path, fixture).unwrap();
        let script = dir.join("fake-sg");
        write_exec_script(
            &script,
            &format!(
                "#!/bin/sh\n\
                 json=0\napply=0\n\
                 for a in \"$@\"; do\n\
                   [ \"$a\" = \"--json\" ] && json=1\n\
                   [ \"$a\" = \"--update-all\" ] && apply=1\n\
                 done\n\
                 if [ \"$json\" = 1 ]; then cat '{}'; exit 0; fi\n\
                 if [ \"$apply\" = 1 ]; then\n\
                   seen=0\n\
                   for a in \"$@\"; do\n\
                     if [ \"$seen\" = 1 ]; then sed 's/foo()/bar()/g' \"$a\" > \"$a.ka-sed\" && mv \"$a.ka-sed\" \"$a\"; fi\n\
                     [ \"$a\" = \"--update-all\" ] && seen=1\n\
                   done\n\
                   exit 0\n\
                 fi\n\
                 exit 0\n",
                fixture_path.display()
            ),
        );
        script
    }

    #[tokio::test]
    async fn missing_binary_returns_instructive_error() {
        let dir = std::env::temp_dir().join(format!("ka-ast-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = AstGrepHand::with_binary(Some("/definitely/not/ast-grep".to_string()))
            .execute(&json!({"pattern": "foo()", "lang": "rust"}), &ctx)
            .await;
        assert!(out.is_error);
        assert!(out.content.contains("not found"), "{}", out.content);
        assert!(out.content.contains("install"), "{}", out.content);
        assert!(out.content.contains("grep/edit"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_path_auto_detection_is_instructive() {
        let err = resolve_binary(None).err();
        // The test host may or may not have ast-grep installed; when it
        // is missing the message must stay instructive.
        if let Some(err) = err {
            assert!(err.contains("install"), "{err}");
            assert!(err.contains("grep/edit"), "{err}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ast_grep_parses_json_and_raw_modes() {
        let dir = std::env::temp_dir().join(format!("ka-ast-grep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("a.rs");
        std::fs::write(&target, "fn bar() { foo(); }\n").unwrap();
        let fixture = serde_json::to_string(&json!([{
            "file": target,
            "text": "foo()",
            "range": {"start": {"line": 0, "column": 11}, "end": {"line": 0, "column": 16}}
        }]))
        .unwrap();
        let bin = fake_sg(&dir, &fixture);
        let ctx = ctx_for(&dir);
        let hand = AstGrepHand::with_binary(Some(bin.to_string_lossy().into_owned()));
        let out = hand
            .execute(&json!({"pattern": "foo()", "lang": "rust"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("a.rs:1:12"), "{}", out.content);
        assert!(out.content.contains("foo()"), "{}", out.content);

        let raw = hand
            .execute(
                &json!({"pattern": "foo()", "lang": "rust", "json": true}),
                &ctx,
            )
            .await;
        assert!(!raw.is_error, "{}", raw.content);
        assert!(raw.content.contains("\"file\""), "{}", raw.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ast_edit_rewrites_dry_run_protected_contract_and_undo() {
        let dir = std::env::temp_dir().join(format!("ka-ast-edit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("a.rs");
        std::fs::write(&target, "fn bar() { foo(); }\n").unwrap();
        let fixture = serde_json::to_string(&json!([{
            "file": target,
            "text": "foo()",
            "range": {"start": {"line": 0, "column": 11}, "end": {"line": 0, "column": 16}}
        }]))
        .unwrap();
        let bin = fake_sg(&dir, &fixture);
        let bin_str = bin.to_string_lossy().into_owned();
        let mut ctx = ctx_for(&dir);

        // Live snapshot store so /undo can restore the pre-rewrite bytes.
        let data = dir.join("data");
        ka_strand::set_data_dir_override(Some(data));
        let mut snaps = crate::hands::snapshots::Snapshots::open(&dir);
        snaps.set_strand("test-strand");
        ctx.snapshots = Arc::new(Mutex::new(snaps));

        let hand = AstEditHand::with_binary(Some(bin_str.clone()));
        let dry = hand
            .execute(
                &json!({"pattern": "foo()", "rewrite": "bar()", "lang": "rust", "dry_run": true}),
                &ctx,
            )
            .await;
        assert!(!dry.is_error, "{}", dry.content);
        assert!(dry.content.contains("dry-run"), "{}", dry.content);
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "fn bar() { foo(); }\n",
            "dry-run must not mutate"
        );
        assert!(ctx.snapshots.lock().entries().is_empty());

        let applied = hand
            .execute(
                &json!({"pattern": "foo()", "rewrite": "bar()", "lang": "rust"}),
                &ctx,
            )
            .await;
        assert!(!applied.is_error, "{}", applied.content);
        assert!(
            applied.content.contains("rewrote 1 match"),
            "{}",
            applied.content
        );
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "fn bar() { bar(); }\n"
        );
        assert_eq!(
            ctx.snapshots.lock().entries().len(),
            1,
            "pre-rewrite snapshot journaled for /undo"
        );
        let undone = ctx.snapshots.lock().undo().unwrap().unwrap();
        assert_eq!(undone.path, target);
        assert_eq!(
            std::fs::read_to_string(&target).unwrap(),
            "fn bar() { foo(); }\n",
            "undo restores original bytes"
        );

        // Protected path refusal (even before --update-all).
        let git_cfg = dir.join(".git/config");
        let protected_fixture = serde_json::to_string(&json!([{
            "file": git_cfg,
            "text": "foo()",
            "range": {"start": {"line": 0, "column": 0}}
        }]))
        .unwrap();
        std::fs::write(dir.join("sg-protected.json"), &protected_fixture).unwrap();
        let protected_script = dir.join("fake-sg-protected");
        write_exec_script(
            &protected_script,
            &format!(
                "#!/bin/sh\ncat '{}'\n",
                dir.join("sg-protected.json").display()
            ),
        );
        let protected =
            AstEditHand::with_binary(Some(protected_script.to_string_lossy().into_owned()))
                .execute(
                    &json!({"pattern": "foo()", "rewrite": "bar()", "lang": "rust"}),
                    &ctx,
                )
                .await;
        assert!(protected.is_error, "{}", protected.content);
        assert!(
            protected.content.contains("protected"),
            "{}",
            protected.content
        );

        // Task contract forbidden_paths refusal.
        let contract_target = dir.join("src/forbidden.rs");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(&contract_target, "foo()\n").unwrap();
        let contract_fixture = serde_json::to_string(&json!([{
            "file": contract_target,
            "text": "foo()",
            "range": {"start": {"line": 0, "column": 0}}
        }]))
        .unwrap();
        std::fs::write(dir.join("sg-contract.json"), &contract_fixture).unwrap();
        let contract_script = dir.join("fake-sg-contract");
        write_exec_script(
            &contract_script,
            &format!(
                "#!/bin/sh\ncat '{}'\n",
                dir.join("sg-contract.json").display()
            ),
        );
        let contract = crate::contract::TaskContract {
            outcome: "test".into(),
            allowed_paths: vec!["src/**".into()],
            forbidden_paths: vec!["src/forbidden.rs".into()],
            ..Default::default()
        };
        let slot: crate::contract::ContractSlot =
            Arc::new(parking_lot::RwLock::new(Some(contract)));
        ctx.ledger.lock().set_contract_slot(slot);
        let refused =
            AstEditHand::with_binary(Some(contract_script.to_string_lossy().into_owned()))
                .execute(
                    &json!({"pattern": "foo()", "rewrite": "bar()", "lang": "rust"}),
                    &ctx,
                )
                .await;
        assert!(refused.is_error, "{}", refused.content);
        assert!(
            refused.content.contains("forbidden_paths"),
            "{}",
            refused.content
        );
        assert_eq!(
            std::fs::read_to_string(&contract_target).unwrap(),
            "foo()\n"
        );

        ka_strand::set_data_dir_override(None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
