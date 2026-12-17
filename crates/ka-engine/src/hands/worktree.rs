//! First-class `worktree` hand: list/enter/exit/status for model/TUI
//! worktree isolation under `<repo>/.ka/worktrees/<name>`.
//!
//! `enter` creates a managed git worktree (branch `ka/<name>`) and
//! switches the session's active cwd into it (the engine syncs its
//! `HandContext.cwd` from the shared [`WorktreeState`] slot), `exit`
//! returns to the repository root and cleans up clean worktrees (or
//! preserves dirty/kept ones with a merge hint). Disabled in safe mode.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};
use crate::config::WorktreeBaseRef;

/// Where the hand records the session's active worktree.
#[derive(Debug, Clone)]
pub struct ActiveWorktree {
    /// Worktree name (single path component under `.ka/worktrees/`).
    pub name: String,
    /// Absolute worktree path.
    pub path: PathBuf,
    /// Checked-out branch (`ka/<name>`).
    pub branch: String,
    /// Main repository root that owns `.ka/worktrees/`.
    pub repo_root: PathBuf,
    /// Session cwd before entering.
    pub original_cwd: PathBuf,
}

/// Shared per-session worktree state (the engine reads it to update
/// `HandContext.cwd`; the hand reads/writes it across calls).
#[derive(Debug, Default)]
pub struct WorktreeState {
    /// Last known repository root.
    pub repo_root: Option<PathBuf>,
    /// Active worktree, when entered.
    pub active: Option<ActiveWorktree>,
    /// Cwd to fall back to after exiting the worktree.
    pub fallback_cwd: Option<PathBuf>,
    /// Structured marker for the last successful enter/exit, persisted by
    /// the engine as `x.ka.worktree`.
    pub last_marker: Option<Value>,
}

impl WorktreeState {
    /// Current session cwd override: the active worktree while entered,
    /// else the post-exit repository root, else `None` (use `ctx.cwd`).
    pub fn effective_cwd(&self) -> Option<PathBuf> {
        if let Some(active) = &self.active {
            Some(active.path.clone())
        } else {
            self.fallback_cwd.clone()
        }
    }

    /// Marker for the last successful transition, if any.
    pub fn take_marker(&mut self) -> Option<Value> {
        self.last_marker.take()
    }
}

/// Shared worktree-state slot (one per voice, stored in `Tables`).
pub type WorktreeSlot = Arc<parking_lot::Mutex<WorktreeState>>;

/// A fresh shared slot.
pub fn slot() -> WorktreeSlot {
    Arc::new(parking_lot::Mutex::new(WorktreeState::default()))
}

/// The `worktree` hand.
pub struct WorktreeHand {
    slot: WorktreeSlot,
    base_ref: WorktreeBaseRef,
}

impl WorktreeHand {
    /// Fresh hand with its own state and default `head` base ref.
    pub fn new() -> Self {
        Self {
            slot: slot(),
            base_ref: WorktreeBaseRef::Head,
        }
    }

    /// Hand over an engine-owned state slot.
    pub fn from_slot(slot: WorktreeSlot) -> Self {
        Self {
            slot,
            base_ref: WorktreeBaseRef::Head,
        }
    }

    /// Configure `[worktree] base_ref`.
    pub fn with_base_ref(mut self, base_ref: WorktreeBaseRef) -> Self {
        self.base_ref = base_ref;
        self
    }

    /// The shared state slot.
    pub fn slot(&self) -> WorktreeSlot {
        self.slot.clone()
    }
}

impl Default for WorktreeHand {
    fn default() -> Self {
        Self::new()
    }
}

impl Hand for WorktreeHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "worktree".to_string(),
            description: "Manage a managed git worktree under `<repo>/.ka/worktrees/<name>`: \
                `enter` creates one on branch `ka/<name>` and switches the session cwd into \
                it, `exit` returns to the repo root (cleaning up clean worktrees unless \
                `keep: true`; dirty ones are preserved with a merge hint), `status` inspects \
                the active worktree, `list` shows git worktrees. Disabled in safe mode."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": { "type": "string", "enum": ["list", "enter", "exit", "status"], "description": "Worktree action" },
                    "name": { "type": "string", "description": "Worktree name (enter; default generated)" },
                    "base_ref": { "type": "string", "enum": ["head", "fresh"], "description": "Base ref override for enter (default: [worktree] base_ref = head)" },
                    "keep": { "type": "boolean", "description": "exit: preserve the worktree even when clean (default false)" }
                },
                "required": ["action"]
            }),
            clearance: Clearance::Exec,
            read_only: false,
        }
    }

    fn clearance_for(&self, args: &Value) -> Clearance {
        match args.get("action").and_then(Value::as_str) {
            Some("list") | Some("status") | None => Clearance::Read,
            _ => Clearance::Exec,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            if crate::conventions::bare_mode() {
                return ToolOutput::err("worktree: unavailable in safe mode");
            }
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status");
            {
                let mut state = self.slot.lock();
                state.last_marker = None;
            }
            match action {
                "list" => self.list(ctx),
                "status" => self.status(ctx),
                "enter" => self.enter(args, ctx),
                "exit" => self.exit(args, ctx),
                other => ToolOutput::err(format!(
                    "worktree: unknown action {other:?} (expected list, enter, exit, or status)"
                )),
            }
        })
    }
}

impl WorktreeHand {
    fn enter(&self, args: &Value, ctx: &HandContext) -> ToolOutput {
        {
            let state = self.slot.lock();
            if let Some(active) = &state.active {
                return ToolOutput::err(format!(
                    "worktree: already inside worktree {:?} at {}; exit it first",
                    active.name,
                    active.path.display()
                ));
            }
        }
        let repo_root = match repo_root_from(&ctx.cwd) {
            Ok(root) => root,
            Err(e) => return ToolOutput::err(format!("worktree: {e}")),
        };
        let explicit_name = args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let name = match explicit_name {
            Some(name) => {
                if let Err(e) = validate_name(name) {
                    return ToolOutput::err(format!("worktree: {e}"));
                }
                name.to_string()
            }
            None => generated_name(&repo_root),
        };
        let base_ref = match args.get("base_ref").and_then(Value::as_str) {
            None => self.base_ref,
            Some("head") => WorktreeBaseRef::Head,
            Some("fresh") => WorktreeBaseRef::Fresh,
            Some(other) => {
                return ToolOutput::err(format!(
                    "worktree: unknown base_ref {other:?} (expected head or fresh)"
                ));
            }
        };
        let worktrees_dir = repo_root.join(".ka").join("worktrees");
        let dest = worktrees_dir.join(&name);
        if dest.exists() {
            return ToolOutput::err(format!(
                "worktree: {} already exists — pick another name or remove it first",
                dest.display()
            ));
        }
        if let Err(e) = std::fs::create_dir_all(&worktrees_dir) {
            return ToolOutput::err(format!(
                "worktree: cannot create {}: {e}",
                worktrees_dir.display()
            ));
        }
        let branch = format!("ka/{name}");
        let base_commit = match base_ref {
            WorktreeBaseRef::Head => "HEAD".to_string(),
            WorktreeBaseRef::Fresh => match fresh_base(&repo_root) {
                Ok(r) => r,
                Err(e) => return ToolOutput::err(format!("worktree: {e}")),
            },
        };
        let dest_str = dest.to_string_lossy().into_owned();
        if let Err(e) = git(
            &repo_root,
            &["worktree", "add", "-b", &branch, &dest_str, &base_commit],
        ) {
            return ToolOutput::err(format!("worktree: {e}"));
        }
        let marker = json!({
            "action": "enter",
            "name": name,
            "path": dest.to_string_lossy(),
            "branch": branch,
            "repo": repo_root.to_string_lossy(),
            "base_ref": match base_ref {
                WorktreeBaseRef::Head => "head",
                WorktreeBaseRef::Fresh => "fresh",
            },
            "base_commit": base_commit,
        });
        {
            let mut state = self.slot.lock();
            state.repo_root = Some(repo_root.clone());
            state.fallback_cwd = Some(repo_root.clone());
            state.active = Some(ActiveWorktree {
                name: name.clone(),
                path: dest.clone(),
                branch: branch.clone(),
                repo_root: repo_root.clone(),
                original_cwd: ctx.cwd.clone(),
            });
            state.last_marker = Some(marker);
        }
        ToolOutput::ok(format!(
            "entered worktree `{name}` at {} on branch {branch} (base {base_commit})\n\
             active cwd -> {}",
            dest.display(),
            dest.display()
        ))
    }

    fn exit(&self, args: &Value, ctx: &HandContext) -> ToolOutput {
        let active = match self.slot.lock().active.clone() {
            Some(a) => a,
            None => {
                return ToolOutput::err(format!(
                    "worktree: no active worktree (cwd: {})",
                    ctx.cwd.display()
                ));
            }
        };
        let keep = args.get("keep").and_then(Value::as_bool).unwrap_or(false);
        let status =
            git(&active.path, &["status", "--porcelain"]).unwrap_or_else(|e| format!("?? {e}"));
        let dirty_lines: Vec<&str> = status.lines().filter(|l| !l.trim().is_empty()).collect();
        let dirty = !dirty_lines.is_empty();
        if keep || dirty {
            let diff = git(&active.path, &["diff", "--stat"]).unwrap_or_default();
            let mut lines = vec![format!(
                "preserved worktree `{}` at {} (branch {})",
                active.name,
                active.path.display(),
                active.branch
            )];
            if dirty {
                lines.push(format!("dirty changes ({} file(s)):", dirty_lines.len()));
                for line in dirty_lines.iter().take(20) {
                    lines.push(format!("  {line}"));
                }
            } else {
                lines.push("worktree is clean (kept by keep=true)".to_string());
            }
            if !diff.trim().is_empty() {
                lines.extend(diff.lines().map(str::to_string));
            }
            lines.push(format!(
                "merge hint: git -C {} merge --no-ff {}  (or `git -C {} diff {}` to inspect)",
                active.repo_root.display(),
                active.branch,
                active.repo_root.display(),
                active.branch
            ));
            let marker = json!({
                "action": "exit",
                "name": active.name,
                "path": active.path.to_string_lossy(),
                "branch": active.branch,
                "repo": active.repo_root.to_string_lossy(),
                "kept": true,
                "dirty": dirty,
            });
            let mut state = self.slot.lock();
            state.active = None;
            state.repo_root = Some(active.repo_root.clone());
            state.fallback_cwd = Some(active.repo_root.clone());
            state.last_marker = Some(marker);
            return ToolOutput::ok(format!(
                "{}\nexited worktree `{}`; active cwd -> {}",
                lines.join("\n"),
                active.name,
                active.repo_root.display()
            ));
        }
        // Clean and not kept: remove the managed worktree, then delete
        // the branch with a safe `-d` if it is already merged (a branch
        // with unmerged commits is preserved).
        let dest_str = active.path.to_string_lossy().into_owned();
        if let Err(e) = git(&active.repo_root, &["worktree", "remove", "--", &dest_str]) {
            return ToolOutput::err(format!("worktree: {e}"));
        }
        let branch_note = match git(&active.repo_root, &["branch", "-d", "--", &active.branch]) {
            Ok(_) => format!("deleted merged branch {}", active.branch),
            Err(_) => format!(
                "kept branch {} (contains unmerged commits; merge with `git -C {} merge {}`)",
                active.branch,
                active.repo_root.display(),
                active.branch
            ),
        };
        let marker = json!({
            "action": "exit",
            "name": active.name,
            "path": active.path.to_string_lossy(),
            "branch": active.branch,
            "repo": active.repo_root.to_string_lossy(),
            "kept": false,
            "dirty": false,
        });
        {
            let mut state = self.slot.lock();
            state.active = None;
            state.repo_root = Some(active.repo_root.clone());
            state.fallback_cwd = Some(active.repo_root.clone());
            state.last_marker = Some(marker);
        }
        ToolOutput::ok(format!(
            "removed clean worktree `{}` at {}\n{branch_note}\nexited worktree `{}`; active cwd -> {}",
            active.name,
            active.path.display(),
            active.name,
            active.repo_root.display()
        ))
    }

    fn status(&self, ctx: &HandContext) -> ToolOutput {
        let state = self.slot.lock();
        if let Some(active) = &state.active {
            let status = git(&active.path, &["status", "--porcelain"]).unwrap_or_default();
            let changes = status.lines().filter(|l| !l.trim().is_empty()).count();
            return ToolOutput::ok(format!(
                "active worktree: {}\n  path: {}\n  branch: {}\n  repo: {}\n  state: {}",
                active.name,
                active.path.display(),
                active.branch,
                active.repo_root.display(),
                if changes == 0 {
                    "clean".to_string()
                } else {
                    format!("dirty ({changes} change(s))")
                }
            ));
        }
        let repo = state
            .repo_root
            .clone()
            .or_else(|| repo_root_from(&ctx.cwd).ok());
        match repo {
            Some(root) => ToolOutput::ok(format!(
                "no active worktree\n  cwd: {}\n  repo: {}",
                ctx.cwd.display(),
                root.display()
            )),
            None => ToolOutput::ok(format!(
                "no active worktree (not inside a git repository)\n  cwd: {}",
                ctx.cwd.display()
            )),
        }
    }

    fn list(&self, ctx: &HandContext) -> ToolOutput {
        let state = self.slot.lock();
        let active_path = state.active.as_ref().map(|a| a.path.clone());
        let repo = state
            .repo_root
            .clone()
            .or_else(|| repo_root_from(&ctx.cwd).ok());
        drop(state);
        let Some(repo) = repo else {
            return ToolOutput::err(format!(
                "worktree: not inside a git repository ({})",
                ctx.cwd.display()
            ));
        };
        let raw = match git(&repo, &["worktree", "list", "--porcelain"]) {
            Ok(r) => r,
            Err(e) => return ToolOutput::err(format!("worktree: {e}")),
        };
        let entries = parse_porcelain(&raw);
        let mut out = String::new();
        for entry in entries {
            let branch = entry.branch.as_deref().unwrap_or("(detached)");
            let head = entry
                .head
                .as_deref()
                .map(|h| h.chars().take(12).collect::<String>())
                .unwrap_or_default();
            let active_mark = active_path
                .as_ref()
                .is_some_and(|p| same_path(p, &entry.path));
            // git prints forward slashes on every platform: report the
            // native spelling, like every other path ka shows
            let shown = crate::canonicalize(&entry.path).unwrap_or_else(|_| entry.path.clone());
            out.push_str(&format!(
                "{}\t{branch}\t{head}{}\n",
                shown.display(),
                if active_mark { "\t*active" } else { "" }
            ));
        }
        ToolOutput::ok(out.trim_end().to_string())
    }
}

/// One entry of `git worktree list --porcelain`.
#[derive(Debug, Clone)]
struct Entry {
    path: PathBuf,
    head: Option<String>,
    branch: Option<String>,
}

fn parse_porcelain(text: &str) -> Vec<Entry> {
    let mut out: Vec<Entry> = Vec::new();
    for line in text.lines() {
        if let Some(p) = line.strip_prefix("worktree ") {
            out.push(Entry {
                path: PathBuf::from(p),
                head: None,
                branch: None,
            });
        } else if let Some(h) = line.strip_prefix("HEAD ") {
            if let Some(last) = out.last_mut() {
                last.head = Some(h.to_string());
            }
        } else if let Some(b) = line.strip_prefix("branch refs/heads/") {
            if let Some(last) = out.last_mut() {
                last.branch = Some(b.to_string());
            }
        }
    }
    out
}

fn same_path(a: &Path, b: &Path) -> bool {
    let ca = crate::canonicalize(a).ok();
    let cb = crate::canonicalize(b).ok();
    match (ca, cb) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

fn repo_root_from(cwd: &Path) -> Result<PathBuf, String> {
    let out = git(cwd, &["rev-parse", "--show-toplevel"])?;
    let root = out.trim();
    if root.is_empty() {
        return Err(format!("not inside a git repository ({})", cwd.display()));
    }
    // git prints forward slashes on every platform: resolve to the native
    // spelling so the paths ka reports and compares are consistent
    Ok(crate::canonicalize(root).unwrap_or_else(|_| PathBuf::from(root)))
}

fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = std::process::Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .map_err(|e| format!("git: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(format!(
            "git {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// Prefer a fresh remote default branch, then local main/master, then
/// HEAD (unborn/single-branch repositories).
fn fresh_base(repo: &Path) -> Result<String, String> {
    if let Ok(sym) = git(
        repo,
        &["symbolic-ref", "-q", "--short", "refs/remotes/origin/HEAD"],
    ) && !sym.trim().is_empty()
        && git(
            repo,
            &[
                "rev-parse",
                "--verify",
                "--quiet",
                &format!("{}^{{commit}}", sym.trim()),
            ],
        )
        .is_ok()
    {
        return Ok(sym.trim().to_string());
    }
    for candidate in ["origin/main", "origin/master", "main", "master"] {
        if git(
            repo,
            &[
                "rev-parse",
                "--verify",
                "--quiet",
                &format!("{candidate}^{{commit}}"),
            ],
        )
        .is_ok()
        {
            return Ok(candidate.to_string());
        }
    }
    Ok("HEAD".to_string())
}

fn validate_name(name: &str) -> Result<(), String> {
    let ok = !name.is_empty()
        && !name.starts_with('-')
        && name != "."
        && name != ".."
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if ok {
        Ok(())
    } else {
        Err(format!(
            "worktree name {name:?} must be a single path component not starting with '-' \
             (letters, digits, '-', '_', '.')"
        ))
    }
}

fn generated_name(repo: &Path) -> String {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let mut candidate = format!("wt-{millis}");
    let mut n = 1u32;
    while repo.join(".ka/worktrees").join(&candidate).exists() {
        candidate = format!("wt-{millis}-{n}");
        n = n.saturating_add(1);
    }
    candidate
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

    fn git_ok(dir: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_AUTHOR_NAME", "ka")
            .env("GIT_AUTHOR_EMAIL", "ka@localhost")
            .env("GIT_COMMITTER_NAME", "ka")
            .env("GIT_COMMITTER_EMAIL", "ka@localhost")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn temp_repo(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ka-wt-hand-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        git_ok(&dir, &["init", "-q", "-b", "main"]);
        std::fs::write(dir.join("README.md"), "hello\n").unwrap();
        git_ok(&dir, &["add", "."]);
        git_ok(&dir, &["commit", "-q", "-m", "init"]);
        dir
    }

    fn find_hand(registry: &[std::sync::Arc<dyn Hand>]) -> std::sync::Arc<dyn Hand> {
        registry
            .iter()
            .find(|h| h.def().name == "worktree")
            .cloned()
            .unwrap()
    }

    #[tokio::test]
    async fn worktree_enter_status_list_exit_clean_and_dirty() {
        let repo = temp_repo("basic");
        let ctx = ctx_for(&repo);
        let tables = crate::hands::Tables::new();
        let registry = crate::hands::registry_with_pathfinder(
            Arc::new(parking_lot::RwLock::new(
                crate::hands::pathfinder::PathfinderSource::default(),
            )),
            crate::hands::todo::slot(),
            tables.clone(),
        );
        let hand = find_hand(&registry);
        assert_eq!(
            hand.clearance_for(&json!({"action": "status"})),
            Clearance::Read
        );
        assert_eq!(
            hand.clearance_for(&json!({"action": "list"})),
            Clearance::Read
        );
        assert_eq!(
            hand.clearance_for(&json!({"action": "enter"})),
            Clearance::Exec
        );

        let entered = hand
            .execute(&json!({"action": "enter", "name": "feature"}), &ctx)
            .await;
        assert!(!entered.is_error, "{}", entered.content);
        let wt = repo.join(".ka/worktrees/feature");
        assert!(wt.is_dir(), "{}", wt.display());
        assert!(
            entered.content.contains("ka/feature"),
            "{}",
            entered.content
        );
        // canonical on both sides: a temp dir may be spelled short (8.3)
        // by one side and long by git
        assert_eq!(
            tables
                .worktree
                .lock()
                .effective_cwd()
                .and_then(|p| crate::canonicalize(&p).ok()),
            crate::canonicalize(&wt).ok(),
            "shared state points at the worktree"
        );
        let marker = tables.worktree.lock().take_marker().unwrap();
        assert_eq!(marker["action"], "enter");
        assert_eq!(marker["name"], "feature");

        let status = hand.execute(&json!({"action": "status"}), &ctx).await;
        assert!(!status.is_error, "{}", status.content);
        assert!(
            status.content.contains("active worktree: feature"),
            "{}",
            status.content
        );
        // the reported path resolves to the worktree (separator-agnostic)
        let wt_canon = crate::canonicalize(&wt).unwrap_or_else(|_| wt.clone());
        assert!(
            status.content.lines().any(|line| {
                let shown = line.trim().trim_start_matches("path:").trim();
                crate::canonicalize(shown).is_ok_and(|p| p == wt_canon)
            }),
            "{}",
            status.content
        );

        let list = hand.execute(&json!({"action": "list"}), &ctx).await;
        assert!(!list.is_error, "{}", list.content);
        // the listed path resolves to the worktree (separator-agnostic)
        assert!(
            list.content.lines().any(|line| {
                let shown = line.split('\t').next().unwrap_or_default();
                crate::canonicalize(shown).is_ok_and(|p| p == wt_canon)
            }),
            "{}",
            list.content
        );
        assert!(list.content.contains("ka/feature"), "{}", list.content);

        // Dirty worktree is preserved on exit with a merge hint.
        std::fs::write(wt.join("new.txt"), "dirty\n").unwrap();
        let exited = hand.execute(&json!({"action": "exit"}), &ctx).await;
        assert!(!exited.is_error, "{}", exited.content);
        assert!(exited.content.contains("preserved"), "{}", exited.content);
        assert!(exited.content.contains("merge hint"), "{}", exited.content);
        assert!(wt.is_dir(), "dirty worktree must stay");
        assert_eq!(
            tables
                .worktree
                .lock()
                .effective_cwd()
                .and_then(|p| crate::canonicalize(&p).ok()),
            crate::canonicalize(&repo).ok(),
            "exit returns cwd to repo root"
        );
        let marker = tables.worktree.lock().take_marker().unwrap();
        assert_eq!(marker["action"], "exit");
        assert_eq!(marker["dirty"], true);

        // Clean up the preserved worktree so a second clean cycle can run.
        git_ok(
            &repo,
            &["worktree", "remove", "--force", &wt.to_string_lossy()],
        );
        git_ok(&repo, &["branch", "-D", "ka/feature"]);

        let entered = hand
            .execute(&json!({"action": "enter", "name": "clean"}), &ctx)
            .await;
        assert!(!entered.is_error, "{}", entered.content);
        let clean_wt = repo.join(".ka/worktrees/clean");
        assert!(clean_wt.is_dir());
        let exited = hand.execute(&json!({"action": "exit"}), &ctx).await;
        assert!(!exited.is_error, "{}", exited.content);
        assert!(
            exited.content.contains("removed clean worktree"),
            "{}",
            exited.content
        );
        assert!(!clean_wt.exists(), "clean worktree removed on exit");

        let status = hand.execute(&json!({"action": "status"}), &ctx).await;
        assert!(
            status.content.contains("no active worktree"),
            "{}",
            status.content
        );
        let _ = std::fs::remove_dir_all(&repo);
    }

    #[tokio::test]
    async fn worktree_fresh_base_ref_uses_default_branch_and_safe_refusal() {
        let repo = temp_repo("fresh");
        // Create a second branch and check it out; fresh should still
        // start from main.
        git_ok(&repo, &["checkout", "-q", "-b", "side"]);
        std::fs::write(repo.join("side.txt"), "side\n").unwrap();
        git_ok(&repo, &["add", "."]);
        git_ok(&repo, &["commit", "-q", "-m", "side"]);
        let ctx = ctx_for(&repo);
        let hand = WorktreeHand::new();
        let entered = hand
            .execute(
                &json!({"action": "enter", "name": "fresh", "base_ref": "fresh"}),
                &ctx,
            )
            .await;
        assert!(!entered.is_error, "{}", entered.content);
        let wt = repo.join(".ka/worktrees/fresh");
        assert!(
            !wt.join("side.txt").exists(),
            "fresh base should be main, not side"
        );
        assert!(wt.join("README.md").exists());
        let exited = hand.execute(&json!({"action": "exit"}), &ctx).await;
        assert!(!exited.is_error, "{}", exited.content);

        // Invalid names refused.
        let bad = hand
            .execute(&json!({"action": "enter", "name": "--detach"}), &ctx)
            .await;
        assert!(
            bad.is_error && bad.content.contains("worktree name"),
            "{}",
            bad.content
        );
        // Invalid base ref refused.
        let bad_base = hand
            .execute(
                &json!({"action": "enter", "name": "x", "base_ref": "nope"}),
                &ctx,
            )
            .await;
        assert!(
            bad_base.is_error && bad_base.content.contains("base_ref"),
            "{}",
            bad_base.content
        );
        let _ = std::fs::remove_dir_all(&repo);
    }
}
