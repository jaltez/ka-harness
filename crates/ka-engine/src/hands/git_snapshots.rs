//! Whole-working-directory per-turn snapshots backed by a private git
//! store (`[snapshots] mode = "git"`).
//!
//! Unlike per-file `edit`/`write` snapshots, this captures mutations made
//! through `bash` as well. Every snapshot lives in a private git directory
//! under `<data_dir>/git-snapshots/<encoded-cwd>`:
//! - When the working directory is inside a git repo, the private store
//!   links `objects/info/alternates` to the project's object directory so
//!   committed files are never duplicated on disk.
//! - Nothing is ever written to the project's `.git/` directory, index, or
//!   branches.
//! - Runs with `core.fsmonitor=false`, `core.quotePath=false`, and
//!   `commit.gpgsign=false` (and strips ambient `GIT_*` env vars) so repo
//!   hooks/config cannot run.
//! - Untracked files larger than 1 MiB and common build/cache directories
//!   are excluded.
//! - Pre-turn checkpoints run asynchronously via `spawn_blocking` behind a
//!   `tools_gate` channel so the turn's first model call starts immediately
//!   without waiting for git; only tool execution waits for the gate.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use parking_lot::Mutex;

/// Untracked files larger than this are excluded from snapshots.
const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// Common heavy/generated directories always excluded from snapshots.
const ALWAYS_EXCLUDED: &[&str] = &[
    "node_modules/",
    ".venv/",
    "venv/",
    "target/",
    "__pycache__/",
    "*.pyc",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".DS_Store",
];

/// Result of undoing one git turn snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitUndoOutcome {
    /// Snapshot commit restored.
    pub commit: String,
    /// Number of modified/deleted files restored from the snapshot.
    pub restored: usize,
    /// Number of newly created files removed.
    pub removed: usize,
}

/// Session-scoped stack of per-turn git snapshot commits, guarded by a
/// mutex and shared between `Voice` (gates tool execution) and `Engine`
/// (`Command::UndoFile`).
#[derive(Debug)]
pub struct GitSnapshots {
    workdir: PathBuf,
    git_dir: PathBuf,
    strand: String,
    /// Per-strand commit stack `(strand_id, commit_sha)`.
    commits: Vec<(String, String)>,
    /// Disabled reason (e.g. working directly in `$HOME` or `/`).
    disabled: Option<String>,
}

/// Shared handle held by `Voice` and `Engine`.
pub type GitSnapshotSlot = Arc<Mutex<GitSnapshots>>;

impl GitSnapshots {
    /// Create a git-snapshot handle for `workdir`. Refuses `$HOME` and `/`.
    pub fn open(workdir: &Path) -> Self {
        let canonical = workdir
            .canonicalize()
            .unwrap_or_else(|_| workdir.to_path_buf());
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .and_then(|p| p.canonicalize().ok());
        let disabled = if canonical.parent().is_none() || home.as_ref() == Some(&canonical) {
            Some(format!(
                "git snapshots disabled when working directly in {}",
                canonical.display()
            ))
        } else {
            None
        };
        let encoded = encode_dir(&canonical);
        let git_dir = ka_strand::data_dir().join("git-snapshots").join(encoded);
        Self {
            workdir: canonical,
            git_dir,
            strand: String::new(),
            commits: Vec::new(),
            disabled,
        }
    }

    /// Create an explicitly disabled handle (tests, readonly voices).
    pub fn inert() -> Self {
        Self {
            workdir: PathBuf::new(),
            git_dir: PathBuf::new(),
            strand: String::new(),
            commits: Vec::new(),
            disabled: Some("inert".to_string()),
        }
    }

    /// Point at the active strand.
    pub fn set_strand(&mut self, strand: impl Into<String>) {
        self.strand = strand.into();
    }

    /// Whether snapshotting is active.
    pub fn is_enabled(&self) -> bool {
        self.disabled.is_none()
    }

    /// Take a synchronous pre-turn snapshot of `workdir` and push its
    /// commit id onto this strand's undo stack.
    pub fn checkpoint(&mut self, label: &str) -> Result<String, String> {
        if let Some(reason) = &self.disabled {
            return Err(reason.clone());
        }
        self.ensure_initialized()?;
        let large_excluded = self.exclude_large_untracked()?;
        let _ = large_excluded;
        self.git(&["add", "-A", "--", "."])?;
        self.git(&["commit", "-q", "--allow-empty", "--no-verify", "-m", label])?;
        let sha = self.git(&["rev-parse", "HEAD"])?.trim().to_string();
        self.commits.push((self.strand.clone(), sha.clone()));
        Ok(sha)
    }

    /// Pop the latest snapshot for the active strand and restore the
    /// working directory to it (restoring modified/deleted files and
    /// removing newly created files since that snapshot).
    pub fn undo(&mut self) -> Result<Option<GitUndoOutcome>, String> {
        if let Some(reason) = &self.disabled {
            return Err(reason.clone());
        }
        let pos = self.commits.iter().rposition(|(s, _)| s == &self.strand);
        let Some(idx) = pos else {
            return Ok(None);
        };
        let (_, commit) = self.commits.remove(idx);
        // Inspect what changed since `commit`: tracked diffs + new untracked files.
        let tracked_diff = self
            .git(&["diff", "--name-only", &commit, "--"])
            .unwrap_or_default();
        let restored_count = tracked_diff
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count();
        let untracked = self
            .git(&["ls-files", "--others", "--exclude-standard", "-z"])
            .unwrap_or_default();
        let new_files: Vec<String> = untracked
            .split('\0')
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect();

        // Restore files from the snapshot commit into the working tree.
        self.git(&["checkout", &commit, "--", "."])?;
        // Reset the private index back to `commit` so future diffs stay clean.
        let _ = self.git(&["reset", "-q", &commit]);

        let mut removed = 0usize;
        for rel in &new_files {
            // Only delete files that did not exist in `commit`.
            if self
                .git(&["cat-file", "-e", &format!("{commit}:{rel}")])
                .is_err()
            {
                let full = self.workdir.join(rel);
                if (full.is_file() || full.is_symlink()) && std::fs::remove_file(&full).is_ok() {
                    removed += 1;
                }
            }
        }
        Ok(Some(GitUndoOutcome {
            commit,
            restored: restored_count,
            removed,
        }))
    }

    fn ensure_initialized(&self) -> Result<(), String> {
        if self.git_dir.join("HEAD").exists() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.git_dir)
            .map_err(|e| format!("create git snapshot dir: {e}"))?;
        self.git(&["init", "-q"])?;
        let info_dir = self.git_dir.join("info");
        let _ = std::fs::create_dir_all(&info_dir);
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(info_dir.join("exclude"))
        {
            for pattern in ALWAYS_EXCLUDED {
                let _ = writeln!(f, "{pattern}");
            }
        }
        self.link_alternates();
        Ok(())
    }

    /// Borrow the project's `.git/objects` read-only via `objects/info/alternates`.
    fn link_alternates(&self) {
        let mut cmd = Command::new("git");
        strip_git_env(&mut cmd);
        let Ok(out) = cmd
            .args([
                "-c",
                "core.fsmonitor=false",
                "rev-parse",
                "--git-common-dir",
            ])
            .current_dir(&self.workdir)
            .output()
        else {
            return;
        };
        if !out.status.success() {
            return;
        }
        let common = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if common.is_empty() {
            return;
        }
        let common_path = {
            let p = PathBuf::from(&common);
            if p.is_absolute() {
                p
            } else {
                self.workdir.join(p)
            }
        };
        let objects = common_path.join("objects");
        let Ok(objects_canon) = objects.canonicalize() else {
            return;
        };
        let own_objects = self.git_dir.join("objects");
        if own_objects.canonicalize().ok().as_ref() == Some(&objects_canon) {
            return;
        }
        let alt_dir = own_objects.join("info");
        if std::fs::create_dir_all(&alt_dir).is_ok() {
            let _ = std::fs::write(
                alt_dir.join("alternates"),
                format!("{}\n", objects_canon.display()),
            );
        }
    }

    /// Append any untracked files larger than `MAX_FILE_BYTES` to `info/exclude`.
    fn exclude_large_untracked(&self) -> Result<usize, String> {
        let raw = self.git(&["ls-files", "--others", "--exclude-standard", "-z"])?;
        let mut big = Vec::new();
        for rel in raw.split('\0') {
            if rel.is_empty() || rel.ends_with('/') {
                continue;
            }
            if let Ok(meta) = std::fs::metadata(self.workdir.join(rel)) {
                if meta.len() > MAX_FILE_BYTES {
                    big.push(rel.to_string());
                }
            }
        }
        if !big.is_empty() {
            let exclude = self.git_dir.join("info").join("exclude");
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(exclude)
            {
                for rel in &big {
                    let _ = writeln!(f, "/{rel}");
                }
            }
        }
        Ok(big.len())
    }

    fn git(&self, args: &[&str]) -> Result<String, String> {
        let mut cmd = Command::new("git");
        strip_git_env(&mut cmd);
        cmd.args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.quotePath=false",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=ka",
            "-c",
            "user.email=ka@localhost",
        ])
        .arg(format!("--git-dir={}", self.git_dir.display()))
        .arg(format!("--work-tree={}", self.workdir.display()))
        .args(args)
        .current_dir(&self.workdir);
        let out = cmd
            .output()
            .map_err(|e| format!("git snapshot failed to spawn: {e}"))?;
        if !out.status.success() {
            let msg = String::from_utf8_lossy(&out.stderr);
            let msg = msg.trim();
            return Err(if msg.is_empty() {
                format!("git {:?} exited {}", args, out.status)
            } else {
                msg.chars().take(400).collect()
            });
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }
}

/// Spawn a pre-turn git snapshot on the blocking pool and return a
/// one-shot readiness receiver (`tools_gate`). The model call starts
/// immediately while git runs in the background; only tool execution
/// awaits the gate.
pub fn spawn_turn_checkpoint(
    slot: GitSnapshotSlot,
    label: String,
) -> tokio::sync::oneshot::Receiver<()> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::task::spawn_blocking(move || {
        let _ = slot.lock().checkpoint(&label);
        let _ = tx.send(());
    });
    rx
}

fn strip_git_env(cmd: &mut Command) {
    for (k, _) in std::env::vars_os() {
        if k.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(k);
        }
    }
}

fn encode_dir(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in raw.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let name = path
        .file_name()
        .map(|n| {
            n.to_string_lossy()
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' {
                        c
                    } else {
                        '_'
                    }
                })
                .take(24)
                .collect::<String>()
        })
        .unwrap_or_else(|| "root".to_string());
    format!("{name}-{hash:016x}")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn temp_repo(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-gitsnap-{}-{}-{tag}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = |args: &[&str]| {
            let out = Command::new("git")
                .args(args)
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(out.status.success(), "git {args:?} failed");
        };
        run(&["init", "-q"]);
        run(&["config", "user.email", "t@ka"]);
        run(&["config", "user.name", "t"]);
        std::fs::write(dir.join("a.txt"), "v1\n").unwrap();
        run(&["add", "."]);
        run(&["commit", "-q", "-m", "init"]);
        dir
    }

    #[test]
    fn git_snapshot_borrows_alternates_and_undoes_bash_like_mutations() {
        let dir = temp_repo("roundtrip");
        let head_before = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(&dir)
            .output()
            .unwrap();
        let mut snaps = GitSnapshots::open(&dir);
        snaps.set_strand("strand-1");
        let commit = snaps.checkpoint("pre-turn-1").expect("checkpoint succeeds");
        assert_eq!(commit.len(), 40);
        // alternates points at project's .git/objects
        let alt = snaps.git_dir.join("objects/info/alternates");
        assert!(alt.exists(), "alternates file must be linked");

        // Simulate bash modifying an existing file + creating a new file
        std::fs::write(dir.join("a.txt"), "v2-from-bash\n").unwrap();
        std::fs::write(dir.join("created_by_bash.txt"), "extra\n").unwrap();

        let undone = snaps
            .undo()
            .expect("undo succeeds")
            .expect("one snapshot popped");
        assert_eq!(undone.commit, commit);
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "v1\n");
        assert!(
            !dir.join("created_by_bash.txt").exists(),
            "new file created during turn must be removed"
        );
        // Project's own HEAD was never touched
        let head_after = Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert_eq!(head_before.stdout, head_after.stdout);
        let _ = std::fs::remove_dir_all(&snaps.git_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn excludes_files_over_one_mib() {
        let dir = temp_repo("large");
        std::fs::write(dir.join("huge.bin"), vec![0u8; 1_100_000]).unwrap();
        let mut snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn").expect("checkpoint succeeds");
        let exclude = std::fs::read_to_string(snaps.git_dir.join("info/exclude")).unwrap();
        assert!(exclude.contains("/huge.bin"), "large file must be excluded");
        let _ = std::fs::remove_dir_all(&snaps.git_dir);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
