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
//! - Ambient git config never reaches the store: global/system files are
//!   not read, ambient `GIT_*` env vars are stripped, and a private
//!   `info/attributes` overrides the project's `.gitattributes`. No hook,
//!   content filter (LFS included) or EOL conversion runs, and a snapshot
//!   is the exact bytes on disk.
//! - Files the project does not track that are larger than 1 MiB, and
//!   common build/cache directories, are excluded.
//! - Pre-turn checkpoints run asynchronously via `spawn_blocking` behind a
//!   `tools_gate` channel so the turn's first model call starts immediately
//!   without waiting for git; only tool execution waits for the gate.
//! - Retention: every snapshot is a root commit under its own ref. Refs go
//!   beyond the per-strand undo depth or after a week — deleted and
//!   abandoned sessions included — and `git gc` reclaims them.
//! - `/undo` keeps the tree it replaces as a snapshot too, so the user's
//!   own edits since the restored one are never simply lost.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use parking_lot::{Mutex, RwLock};

/// Untracked files larger than this are excluded from snapshots.
const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// Snapshots kept per strand — the `/undo` depth. Older ones are dropped.
const MAX_PER_STRAND: usize = 64;

/// Snapshots and parked pre-undo trees older than this are dropped at the
/// next checkpoint, whichever session left them.
const MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// `git gc --prune=now` reclaims dropped snapshots at most this often.
const GC_INTERVAL: Duration = Duration::from_secs(3600);

const SNAP_REFS: &str = "refs/ka-snapshots/";
const PARKED_REFS: &str = "refs/ka-parked/";

/// Git's "read no global config here".
#[cfg(windows)]
const NULL_FILE: &str = "NUL";
#[cfg(not(windows))]
const NULL_FILE: &str = "/dev/null";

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
    /// The ref of the tree as it stood just before the restore, kept in
    /// the store whenever the restore changed or removed anything.
    pub parked: Option<String>,
    /// Entries the per-file journal held for this strand when the
    /// snapshot was taken: whatever it journaled after that belongs to
    /// the undone turn.
    pub journal_mark: usize,
}

/// What one `/undo` attempt on the git store produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UndoOutcome {
    /// A snapshot was restored.
    Restored(GitUndoOutcome),
    /// The strand has no snapshot to undo.
    NoSnapshot,
    /// The store cannot undo here, for the stated reason.
    Unavailable(String),
}

/// One turn's place on a strand's undo stack.
#[derive(Debug, Clone)]
struct Snapshot {
    strand: String,
    /// `None` when the checkpoint failed. The place is kept all the same,
    /// so `/undo` answers "no snapshot for this turn" (and falls back to
    /// the per-file journal) instead of silently restoring an older one.
    commit: Option<String>,
    /// The ref keeping `commit` reachable — and prunable.
    refname: Option<String>,
    journal_mark: usize,
}

#[derive(Debug)]
struct Store {
    stack: Vec<Snapshot>,
    max_per_strand: usize,
    max_age: Duration,
    last_gc: Option<std::time::Instant>,
}

/// Session-scoped stack of per-turn snapshots, shared between `Voice`
/// (gates tool execution) and `Engine` (`Command::UndoFile`).
#[derive(Debug)]
pub struct GitSnapshots {
    workdir: PathBuf,
    git_dir: PathBuf,
    /// The active strand. Kept outside `store`: switching sessions must
    /// never wait on a checkpoint that is still running.
    strand: RwLock<String>,
    /// Serializes every git invocation on the private store and guards
    /// the undo stack. Checkpoints run on the blocking pool and the
    /// engine runs `undo` there too, so it is never held on the async
    /// runtime thread.
    store: Mutex<Store>,
    /// Disabled reason (working directly in `$HOME` or `/`).
    disabled: Option<String>,
}

/// Shared handle held by `Voice` and `Engine`.
pub type GitSnapshotSlot = Arc<GitSnapshots>;

impl GitSnapshots {
    /// Create a git-snapshot store for `workdir`. Refuses `$HOME` and `/`.
    pub fn open(workdir: &Path) -> Self {
        let canonical = workdir
            .canonicalize()
            .unwrap_or_else(|_| workdir.to_path_buf());
        let home = home_dir();
        let disabled = if canonical.parent().is_none() || home.as_ref() == Some(&canonical) {
            Some(format!(
                "git snapshots disabled when working directly in {}",
                canonical.display()
            ))
        } else {
            None
        };
        let encoded = encode_dir(&canonical);
        let git_dir = store_root(&ka_strand::data_dir()).join(encoded);
        Self::built(canonical, git_dir, disabled)
    }

    /// Create an explicitly disabled store (tests, readonly voices).
    pub fn inert() -> Self {
        Self::built(PathBuf::new(), PathBuf::new(), Some("inert".to_string()))
    }

    fn built(workdir: PathBuf, git_dir: PathBuf, disabled: Option<String>) -> Self {
        Self {
            workdir,
            git_dir,
            strand: RwLock::new(String::new()),
            store: Mutex::new(Store {
                stack: Vec::new(),
                max_per_strand: MAX_PER_STRAND,
                max_age: MAX_AGE,
                last_gc: None,
            }),
            disabled,
        }
    }

    /// Point at the active strand. Never waits on a running checkpoint.
    pub fn set_strand(&self, strand: impl Into<String>) {
        *self.strand.write() = strand.into();
    }

    /// Whether snapshotting is active.
    pub fn is_enabled(&self) -> bool {
        self.disabled.is_none()
    }

    /// The store's private git directory.
    pub fn store_dir(&self) -> &Path {
        &self.git_dir
    }

    /// Rebuild the active strand's undo stack from the store's refs —
    /// for a fresh process (`ka undo`) that has no stack of its own. A
    /// snapshot ref is `<stamp>-<per-file journal mark>`, so nothing the
    /// restore needs is lost with the session. Returns whether the
    /// strand has anything to undo.
    pub fn reopen(&self) -> bool {
        if self.disabled.is_some() {
            return false;
        }
        let strand = self.strand.read().clone();
        let prefix = format!("{SNAP_REFS}{}", ref_prefix(&strand));
        let mut refs: Vec<(u128, usize, String, String)> = self
            .git(&["for-each-ref", "--format=%(objectname) %(refname)", &prefix])
            .map(|out| {
                out.lines()
                    .filter_map(|line| {
                        let (sha, refname) = line.split_once(' ')?;
                        let (stamp, mark) = refname.rsplit('/').next()?.split_once('-')?;
                        Some((
                            stamp.parse().ok()?,
                            mark.parse().unwrap_or(0),
                            refname.to_string(),
                            sha.to_string(),
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
        refs.sort();
        let mut store = self.store.lock();
        store.stack.retain(|s| s.strand != strand);
        store.stack.extend(
            refs.into_iter()
                .map(|(_, journal_mark, refname, commit)| Snapshot {
                    strand: strand.clone(),
                    commit: Some(commit),
                    refname: Some(refname),
                    journal_mark,
                }),
        );
        !store.stack.is_empty()
    }

    /// Take a pre-turn snapshot of `workdir` and push it onto this
    /// strand's undo stack. `journal_mark` is the number of entries the
    /// per-file journal held for the strand at this moment: whatever it
    /// records afterwards belongs to the turn about to run.
    ///
    /// A failed checkpoint still takes the turn's place on the stack (as
    /// "no snapshot"), so `/undo` reports it instead of silently
    /// restoring an older snapshot.
    pub fn checkpoint(&self, label: &str, journal_mark: usize) -> Result<String, String> {
        if let Some(reason) = &self.disabled {
            return Err(reason.clone());
        }
        let strand = self.strand.read().clone();
        let mut store = self.store.lock();
        let result = self.ensure_initialized().and_then(|_| {
            self.exclude_large_untracked()?;
            let (sha, stamp) = self.commit_tree(label)?;
            let refname = format!("{SNAP_REFS}{}{stamp}-{journal_mark}", ref_prefix(&strand));
            self.git(&["update-ref", &refname, &sha])?;
            Ok((sha, refname))
        });
        store.stack.push(match &result {
            Ok((sha, refname)) => Snapshot {
                strand,
                commit: Some(sha.clone()),
                refname: Some(refname.clone()),
                journal_mark,
            },
            Err(_) => Snapshot {
                strand,
                commit: None,
                refname: None,
                journal_mark,
            },
        });
        self.retain(&mut store);
        result.map(|(sha, _)| sha)
    }

    /// Pop the latest snapshot for the active strand and restore the
    /// working directory to it (restoring modified/deleted files and
    /// removing files created since that snapshot). The tree it replaces
    /// is kept as a snapshot of its own first.
    ///
    /// `Ok(None)` = no snapshot for this strand, snapshotting is disabled
    /// here, or this turn's checkpoint failed — the caller falls back to
    /// the per-file journal. A failed restore leaves the snapshot on the
    /// stack for a retry.
    pub fn undo(&self) -> Result<Option<GitUndoOutcome>, String> {
        Ok(match self.undo_detailed()? {
            UndoOutcome::Restored(outcome) => Some(outcome),
            UndoOutcome::NoSnapshot | UndoOutcome::Unavailable(_) => None,
        })
    }

    /// [`undo`](Self::undo), saying *why* nothing was restored: the store
    /// is disabled, the strand has no place on the stack, this turn's
    /// checkpoint failed, or the snapshot's objects are gone. The failed
    /// checkpoint's place (and a pruned snapshot's ref) is consumed; a
    /// place that could not be restored is kept for a retry.
    pub fn undo_detailed(&self) -> Result<UndoOutcome, String> {
        if let Some(reason) = &self.disabled {
            return Ok(UndoOutcome::Unavailable(reason.clone()));
        }
        let strand = self.strand.read().clone();
        let mut store = self.store.lock();
        let Some(idx) = store.stack.iter().rposition(|s| s.strand == strand) else {
            return Ok(UndoOutcome::NoSnapshot);
        };
        let snapshot = store.stack[idx].clone();
        let Some(commit) = snapshot.commit.clone() else {
            // this turn's checkpoint failed: its place is consumed, and
            // the per-file journal answers for it
            store.stack.remove(idx);
            return Ok(UndoOutcome::Unavailable(
                "this turn's checkpoint failed — no git snapshot".to_string(),
            ));
        };
        // Before touching the work tree, prove the snapshot is still
        // self-contained: a store whose objects were pruned would
        // otherwise die midway through the checkout and leave the tree
        // half restored. `--missing=print` names each absent object with
        // a leading `?`; a hard failure (the commit itself is gone) is
        // the same situation.
        let intact = self
            .git(&["rev-list", "--objects", "--missing=print", &commit])
            .and_then(
                |out| match out.lines().find_map(|line| line.strip_prefix('?')) {
                    Some(missing) => Err(missing.to_string()),
                    None => Ok(()),
                },
            );
        if let Err(missing) = intact {
            store.stack.remove(idx);
            self.drop_ref(snapshot.refname.as_deref());
            return Ok(UndoOutcome::Unavailable(format!(
                "the snapshot's git objects were pruned or unreachable — cannot restore ({missing})"
            )));
        }
        // What changed since `commit`: tracked paths it knows (the
        // checkout restores them) and files created since (removed
        // below). Rename detection stays off so a delete+create pair is
        // never folded into one `R` row that hides the created path.
        // `-z` keeps quoted names (newline, quote, backslash) intact.
        let tracked_diff = self
            .git(&[
                "diff",
                "--no-renames",
                "--name-only",
                "-z",
                "--diff-filter=MDT",
                &commit,
                "--",
            ])
            .unwrap_or_default();
        let restored_count = tracked_diff.split('\0').filter(|p| !p.is_empty()).count();
        // Created files: untracked ones, plus paths a LATER snapshot
        // staged into the private index — no longer "others", yet
        // `commit` predates them and the checkout never deletes them.
        let added_tracked = self
            .git(&[
                "diff",
                "--no-renames",
                "--name-only",
                "-z",
                "--diff-filter=A",
                &commit,
                "--",
            ])
            .unwrap_or_default();
        let untracked = self
            .git(&["ls-files", "--others", "--exclude-standard", "-z"])
            .unwrap_or_default();
        let new_files: Vec<String> = untracked
            .split('\0')
            .chain(added_tracked.split('\0'))
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect();

        // Nothing the restore overwrites is simply lost: the current
        // tree is parked first and stays reachable under its own ref.
        // Parking is mandatory — the checkout below consumes the
        // snapshot, so a park that fails must abort before it and leave
        // the stack entry and its ref intact for a retry.
        let parked = if restored_count > 0 || !new_files.is_empty() {
            let (sha, stamp) = self.commit_tree("ka pre-undo")?;
            let refname = format!("{PARKED_REFS}{}{stamp}", ref_prefix(&strand));
            self.git(&["update-ref", &refname, &sha])?;
            Some(refname)
        } else {
            None
        };

        // Restore files from the snapshot commit into the working tree.
        self.git(&["checkout", &commit, "--", "."])?;
        // Put the private index back on `commit` so future diffs stay clean.
        let _ = self.git(&["read-tree", &commit]);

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
        // popped only now: the checkout above may have failed and left
        // the tree half restored — the snapshot stays for a retry
        store.stack.remove(idx);
        self.drop_ref(snapshot.refname.as_deref());
        Ok(UndoOutcome::Restored(GitUndoOutcome {
            commit,
            restored: restored_count,
            removed,
            parked,
            journal_mark: snapshot.journal_mark,
        }))
    }

    /// Whether git snapshots hold `path`, i.e. a restore already put it
    /// back: inside the work tree, not ignored (project `.gitignore`, the
    /// private excludes, the size cap), and not inside a `.git` directory
    /// or a nested repository — git records the latter as one gitlink.
    ///
    /// Containment and ignore rules are decided on the path with its
    /// longest existing prefix resolved, so a symlink pointing out of the
    /// tree never matches; the raw prefix is checked too, for a workdir
    /// recorded non-canonically (symlinked or Windows-verbatim).
    pub fn covers(&self, path: &Path) -> bool {
        let raw_rel = path.strip_prefix(&self.workdir).ok();
        let Some(resolved) = resolve_path(path) else {
            return false;
        };
        let workdir = self
            .workdir
            .canonicalize()
            .unwrap_or_else(|_| self.workdir.clone());
        let Ok(rel) = resolved.strip_prefix(&workdir) else {
            return false;
        };
        if rel.as_os_str().is_empty() {
            return false;
        }
        if raw_rel
            .is_some_and(|raw| raw.as_os_str().is_empty() || raw.components().any(is_git_component))
        {
            return false;
        }
        if rel.components().any(is_git_component) || inside_git_tree(&resolved, &workdir) {
            return false;
        }
        let rel = rel.to_string_lossy();
        // `git check-ignore -q`: 0 = ignored, 1 = not ignored, else unknown
        matches!(self.git_code(&["check-ignore", "-q", "--", &rel]), Some(1))
    }

    /// Retention: bound the undo stack per strand, drop refs older than
    /// `max_age`, and reclaim whatever was dropped.
    fn retain(&self, store: &mut Store) {
        let mut dropped = 0usize;
        // undo depth: the oldest snapshots of each strand beyond the cap
        let mut counts: HashMap<&str, usize> = HashMap::new();
        let mut keep = vec![false; store.stack.len()];
        for i in (0..store.stack.len()).rev() {
            let seen = counts.entry(&store.stack[i].strand).or_insert(0);
            *seen += 1;
            keep[i] = *seen <= store.max_per_strand;
        }
        let mut i = 0;
        while i < store.stack.len() {
            if !keep[i] {
                let snapshot = store.stack.remove(i);
                keep.remove(i);
                dropped += usize::from(self.drop_ref(snapshot.refname.as_deref()));
            } else {
                i += 1;
            }
        }
        // age: every ref (snapshots and parked trees alike) older than
        // max_age — unless the live undo stack still points at it
        let cutoff = now_millis().saturating_sub(store.max_age.as_millis());
        let live: Vec<String> = store
            .stack
            .iter()
            .filter_map(|s| s.refname.clone())
            .collect();
        for (refname, stamp) in self.list_refs() {
            if stamp < cutoff && !live.iter().any(|r| r == &refname) {
                dropped += usize::from(self.drop_ref(Some(&refname)));
            }
        }
        // reclaim, at most once per interval
        if dropped > 0 && store.last_gc.is_none_or(|at| at.elapsed() >= GC_INTERVAL) {
            let _ = self.git(&["-c", "gc.autoDetach=false", "gc", "--prune=now", "--quiet"]);
            store.last_gc = Some(std::time::Instant::now());
        }
    }

    /// Delete one ref; whether there was one to delete.
    fn drop_ref(&self, refname: Option<&str>) -> bool {
        refname.is_some_and(|r| self.git(&["update-ref", "-d", r]).is_ok())
    }

    /// Every snapshot and parked ref in the store: `(refname, stamp ms)`.
    fn list_refs(&self) -> Vec<(String, u128)> {
        self.git(&[
            "for-each-ref",
            "--format=%(refname)",
            SNAP_REFS,
            PARKED_REFS,
        ])
        .map(|out| {
            out.lines()
                .filter_map(|r| {
                    let stamp = r.rsplit('/').next()?.split('-').next()?.parse().ok()?;
                    Some((r.to_string(), stamp))
                })
                .collect()
        })
        .unwrap_or_default()
    }

    /// Stage the work tree and commit it as a root commit: no parent
    /// chain, so a snapshot is reachable only through its own ref and
    /// dropping the ref frees its objects. Returns `(commit, stamp ms)`.
    fn commit_tree(&self, label: &str) -> Result<(String, u128), String> {
        self.git(&["add", "-A", "--", "."])?;
        let tree = self.git(&["write-tree"])?.trim().to_string();
        let commit = self
            .git(&["commit-tree", &tree, "-m", label])?
            .trim()
            .to_string();
        Ok((commit, now_millis()))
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
        // Highest-precedence attributes: the project's `.gitattributes`
        // must never rewrite bytes on `add`/`checkout`.
        let _ = std::fs::write(
            info_dir.join("attributes"),
            "* -text -filter -ident -working-tree-encoding\n",
        );
        self.write_excludes(&[])?;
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

    /// Rewrite `info/exclude` from the current scan: common build
    /// directories always, plus files larger than `MAX_FILE_BYTES` that
    /// the project itself does not track. A committed file is borrowed
    /// from the project's objects; excluding it would silently take it
    /// out of every snapshot, and so out of every undo. The private index
    /// is empty at the first checkpoint ("untracked" there means every
    /// file), so the project's own `ls-files` decides.
    ///
    /// The file is rewritten, never appended to: a snapshot taken while a
    /// file was over the cap must not hide it after it shrinks back.
    fn exclude_large_untracked(&self) -> Result<usize, String> {
        // Scan with last checkpoint's size patterns out of the way, so a
        // file that shrank below the cap is seen again.
        self.write_excludes(&[])?;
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
            let tracked = self.project_tracked()?;
            big.retain(|rel| !tracked.contains(rel));
        }
        self.write_excludes(&big)?;
        Ok(big.len())
    }

    /// Replace `info/exclude` with the always-excluded directories and
    /// the current over-cap files, escaped so git reads every pattern
    /// literally (`data[1].bin` must not hide `data1.bin`).
    fn write_excludes(&self, large: &[String]) -> Result<(), String> {
        let mut body =
            String::from("# generated by ka git snapshots at every checkpoint; do not edit\n");
        for pattern in ALWAYS_EXCLUDED {
            body.push_str(pattern);
            body.push('\n');
        }
        for rel in large {
            body.push('/');
            body.push_str(&escape_ignore(rel));
            body.push('\n');
        }
        let info_dir = self.git_dir.join("info");
        std::fs::create_dir_all(&info_dir)
            .map_err(|e| format!("create git snapshot info dir: {e}"))?;
        std::fs::write(info_dir.join("exclude"), body)
            .map_err(|e| format!("write git snapshot excludes: {e}"))
    }

    /// Paths the project's own index tracks (read-only `git ls-files` in
    /// the work tree). Not being a repository is not an error — nothing is
    /// tracked there — but any other git failure is: failing open would
    /// silently exclude every large untracked file from snapshots.
    fn project_tracked(&self) -> Result<HashSet<String>, String> {
        let mut probe = Command::new("git");
        strip_git_env(&mut probe);
        let out = probe
            .args([
                "-c",
                "core.fsmonitor=false",
                "rev-parse",
                "--is-inside-work-tree",
            ])
            .current_dir(&self.workdir)
            .output()
            .map_err(|e| format!("git rev-parse failed to spawn: {e}"))?;
        if out.status.success() {
            if String::from_utf8_lossy(&out.stdout).trim() != "true" {
                return Ok(HashSet::new());
            }
        } else if String::from_utf8_lossy(&out.stderr)
            .to_lowercase()
            .contains("not a git repository")
        {
            return Ok(HashSet::new());
        } else {
            return Err(format!(
                "git rev-parse --is-inside-work-tree failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let mut cmd = Command::new("git");
        strip_git_env(&mut cmd);
        let out = cmd
            .args(["-c", "core.fsmonitor=false", "ls-files", "-z"])
            .current_dir(&self.workdir)
            .output()
            .map_err(|e| format!("git ls-files failed to spawn: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "git ls-files failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout)
            .split('\0')
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect())
    }

    /// The private-store command: every global option pinned so ambient
    /// config cannot change what a snapshot means.
    fn git_command(&self) -> Command {
        let mut cmd = Command::new("git");
        strip_git_env(&mut cmd);
        // Global and system config stay unread (hooks, filters, autocrlf,
        // LFS drivers, template dirs): snapshots are exact bytes and run
        // no one's code. `-c` overrides still apply.
        cmd.env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", NULL_FILE)
            .args([
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.quotePath=false",
                "-c",
                "core.autocrlf=false",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=ka",
                "-c",
                "user.email=ka@localhost",
            ])
            .arg(format!("--git-dir={}", self.git_dir.display()))
            .arg(format!("--work-tree={}", self.workdir.display()))
            .current_dir(&self.workdir);
        cmd
    }

    fn git(&self, args: &[&str]) -> Result<String, String> {
        let out = self
            .git_command()
            .args(args)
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

    /// Exit code of one private-store command (`None` = did not run).
    fn git_code(&self, args: &[&str]) -> Option<i32> {
        self.git_command().args(args).output().ok()?.status.code()
    }

    /// Chronological list of `(turn_index, commit_sha)` snapshots currently
    /// held for the active strand (excluding failed `None` placeholders).
    pub fn snapshots_for_strand(&self) -> Vec<(usize, String)> {
        let strand = self.strand.read().clone();
        let store = self.store.lock();
        store
            .stack
            .iter()
            .filter(|s| s.strand == strand)
            .enumerate()
            .filter_map(|(idx, s)| s.commit.as_ref().map(|sha| (idx, sha.clone())))
            .collect()
    }

    /// Export one snapshot `commit` from the private store into a fresh
    /// directory `dest` without touching the live working tree or `.git/`.
    pub fn export_snapshot_tree(&self, commit: &str, dest: &Path) -> Result<(), String> {
        if let Some(reason) = &self.disabled {
            return Err(reason.clone());
        }
        std::fs::create_dir_all(dest)
            .map_err(|e| format!("create snapshot export dir {}: {e}", dest.display()))?;
        let out = self
            .git_command()
            .args([
                "--work-tree",
                &dest.to_string_lossy(),
                "checkout",
                "--force",
                commit,
                "--",
                ".",
            ])
            .output()
            .map_err(|e| format!("export snapshot {commit}: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(format!("export snapshot {commit}: {}", err.trim()));
        }
        Ok(())
    }

    /// Short `git diff --stat` between two snapshot commits in the private store.
    pub fn diff_stat_between(&self, from_commit: &str, to_commit: &str) -> Result<String, String> {
        self.git(&["diff", "--stat", from_commit, to_commit])
    }

    /// Binary-search the active strand's chronological snapshots to pinpoint
    /// the first snapshot where `test_cmd` fails, exporting each probe into
    /// an isolated temp directory (never mutating the user's working tree).
    /// Each probe is capped at 120 seconds (use [`Self::bisect_with_timeout`]
    /// for a custom cap).
    pub fn bisect(&self, test_cmd: &str) -> Result<BisectOutcome, String> {
        self.bisect_with_timeout(test_cmd, Duration::from_secs(120))
    }

    /// Like [`Self::bisect`], with an explicit per-probe wall-clock timeout:
    /// a hung test child is killed cleanly and counted as failing rather than
    /// wedging the blocking pool forever.
    pub fn bisect_with_timeout(
        &self,
        test_cmd: &str,
        probe_timeout: Duration,
    ) -> Result<BisectOutcome, String> {
        let snaps = self.snapshots_for_strand();
        if snaps.len() < 2 {
            return Err(format!(
                "bisect needs at least 2 git snapshots for this strand (found {})",
                snaps.len()
            ));
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let probe_root =
            std::env::temp_dir().join(format!("ka-bisect-{}-{stamp}", std::process::id()));
        let run_probe = |commit: &str, step: usize| -> Result<bool, String> {
            let dir = probe_root.join(format!("s{step}"));
            self.export_snapshot_tree(commit, &dir)?;
            let mut child = Command::new("sh")
                .args(["-c", test_cmd])
                .current_dir(&dir)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .map_err(|e| format!("bisect command failed to spawn: {e}"))?;
            let deadline = std::time::Instant::now() + probe_timeout;
            let ok = loop {
                match child.try_wait() {
                    Ok(Some(status)) => break status.success(),
                    Ok(None) => {
                        if std::time::Instant::now() >= deadline {
                            let _ = child.kill();
                            let _ = child.wait();
                            break false;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(e) => {
                        let _ = child.kill();
                        let _ = child.wait();
                        let _ = std::fs::remove_dir_all(&dir);
                        return Err(format!("bisect probe wait failed: {e}"));
                    }
                }
            };
            let _ = std::fs::remove_dir_all(&dir);
            Ok(ok)
        };

        let mut probes = 0usize;
        let first_ok = run_probe(&snaps[0].1, {
            probes += 1;
            probes
        })?;
        if !first_ok {
            let _ = std::fs::remove_dir_all(&probe_root);
            return Ok(BisectOutcome::AlreadyFailing {
                turn_index: snaps[0].0,
                commit: snaps[0].1.clone(),
                probes,
            });
        }
        let last_idx = snaps.len() - 1;
        let last_ok = run_probe(&snaps[last_idx].1, {
            probes += 1;
            probes
        })?;
        if last_ok {
            let _ = std::fs::remove_dir_all(&probe_root);
            return Ok(BisectOutcome::NeverFailed {
                checked: snaps.len(),
                probes,
            });
        }

        // Invariant: snaps[lo] passes, snaps[hi] fails
        let mut lo = 0usize;
        let mut hi = last_idx;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let ok = run_probe(&snaps[mid].1, {
                probes += 1;
                probes
            })?;
            if ok {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let _ = std::fs::remove_dir_all(&probe_root);
        let diff_stat = self
            .diff_stat_between(&snaps[lo].1, &snaps[hi].1)
            .unwrap_or_default();
        Ok(BisectOutcome::FirstFailure {
            last_good_turn: snaps[lo].0,
            first_bad_turn: snaps[hi].0,
            last_good_commit: snaps[lo].1.clone(),
            first_bad_commit: snaps[hi].1.clone(),
            diff_stat,
            probes,
        })
    }
}

/// Result of binary-searching turn snapshots with [`GitSnapshots::bisect`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BisectOutcome {
    /// Even the earliest snapshot failed the command.
    AlreadyFailing {
        turn_index: usize,
        commit: String,
        probes: usize,
    },
    /// Both earliest and latest snapshots passed.
    NeverFailed { checked: usize, probes: usize },
    /// Pinpointed the exact transition from passing to failing.
    FirstFailure {
        last_good_turn: usize,
        first_bad_turn: usize,
        last_good_commit: String,
        first_bad_commit: String,
        diff_stat: String,
        probes: usize,
    },
}

/// Spawn a pre-turn git snapshot on the blocking pool and return a
/// one-shot readiness receiver (`tools_gate`) carrying the checkpoint's
/// result. The model call starts immediately while git runs in the
/// background; only tool execution waits for the gate.
pub fn spawn_turn_checkpoint(
    slot: GitSnapshotSlot,
    label: String,
    journal_mark: usize,
) -> tokio::sync::oneshot::Receiver<Result<String, String>> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    tokio::task::spawn_blocking(move || {
        let _ = tx.send(slot.checkpoint(&label, journal_mark));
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

/// Ref namespace of one strand: a hash, so any strand id is a legal ref
/// component and nothing about it leaks into ref names.
fn ref_prefix(strand: &str) -> String {
    format!("{:016x}/", fnv1a(strand.as_bytes()))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn encode_dir(path: &Path) -> String {
    let hash = fnv1a(path.to_string_lossy().as_bytes());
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

/// One day in the ref stamps' unit (unix milliseconds).
const MS_PER_DAY: u128 = 24 * 60 * 60 * 1000;

/// The directory holding every project's private snapshot store.
pub fn store_root(data_dir: &Path) -> PathBuf {
    data_dir.join("git-snapshots")
}

/// Reclaim stores no live project has touched for `max_age_days`:
/// renamed or deleted projects leave theirs behind, and a session only
/// garbage-collects the store it opened. `data_dir` is the data root
/// (`<data_dir>/git-snapshots` holds the stores). Returns the number of
/// store directories removed; stores with no refs or a stamp it cannot
/// read are left alone, never deleted on uncertainty.
pub fn gc_abandoned_stores(data_dir: &Path, max_age_days: u64) -> usize {
    let cutoff = now_millis().saturating_sub(u128::from(max_age_days) * MS_PER_DAY);
    let Ok(entries) = std::fs::read_dir(store_root(data_dir)) else {
        return 0;
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        let store = entry.path();
        if !store.is_dir() || !store.join("HEAD").exists() {
            continue;
        }
        let Some(newest) = newest_store_stamp(&store) else {
            continue;
        };
        if newest < cutoff && std::fs::remove_dir_all(&store).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Newest ref stamp in one private store, or `None` when the store cannot
/// be read or any ref name is not ours to date.
fn newest_store_stamp(store: &Path) -> Option<u128> {
    let mut cmd = Command::new("git");
    strip_git_env(&mut cmd);
    let out = cmd
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", NULL_FILE)
        .arg(format!("--git-dir={}", store.display()))
        .args(["for-each-ref", "--format=%(refname)"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mut newest = None;
    for refname in String::from_utf8_lossy(&out.stdout).lines() {
        let stamp = refname
            .rsplit('/')
            .next()
            .and_then(|tail| tail.split('-').next())
            .and_then(|stamp| stamp.parse::<u128>().ok())?;
        newest = Some(newest.map_or(stamp, |seen: u128| seen.max(stamp)));
    }
    newest
}

/// The user's home directory, by the data dir's fallback chain: `HOME`,
/// then `USERPROFILE` on Windows (PowerShell sets no `HOME`), canonical.
fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    #[cfg(not(windows))]
    let home = std::env::var_os("HOME");
    PathBuf::from(home?).canonicalize().ok()
}

/// Escape the gitignore metacharacters in one scanned path so the pattern
/// matches the literal name (`data[1].bin` must not hide `data1.bin`).
fn escape_ignore(path: &str) -> String {
    let mut escaped = String::with_capacity(path.len());
    for c in path.chars() {
        if matches!(c, '\\' | '*' | '?' | '[') {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// Resolve `path` without requiring it to exist: canonicalize its deepest
/// existing ancestor and re-append the components that do not exist yet.
fn resolve_path(path: &Path) -> Option<PathBuf> {
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut existing = path;
    loop {
        if let Ok(mut resolved) = existing.canonicalize() {
            for part in missing.iter().rev() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        missing.push(existing.file_name()?.to_os_string());
        existing = existing.parent()?;
    }
}

/// One path component named exactly `.git`.
fn is_git_component(component: Component<'_>) -> bool {
    component.as_os_str() == std::ffi::OsStr::new(".git")
}

/// Whether `path` sits inside a `.git` directory or a nested repository
/// below `workdir` — git records a nested repo as one gitlink, so its
/// contents never round trip.
fn inside_git_tree(path: &Path, workdir: &Path) -> bool {
    let mut dir = path.parent();
    while let Some(d) = dir {
        if d == workdir || !d.starts_with(workdir) {
            break;
        }
        if d.file_name().is_some_and(|n| n == ".git") || d.join(".git").exists() {
            return true;
        }
        dir = d.parent();
    }
    false
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn temp_repo(tag: &str) -> PathBuf {
        // keep the private store out of the real data dir
        let data = std::env::temp_dir().join(format!(
            "ka-gitsnap-data-{}-{}-{tag}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&data);
        ka_strand::set_data_dir_for_tests(data);
        let dir = std::env::temp_dir().join(format!(
            "ka-gitsnap-{}-{}-{tag}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = |args: &[&str]| {
            let out = git_in(&dir, args);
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

    /// A git command with the production isolation applied: ambient
    /// global/system config (gpg signing, hooks) must not reach fixtures.
    fn isolated_git() -> Command {
        let mut cmd = Command::new("git");
        strip_git_env(&mut cmd);
        cmd.env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", NULL_FILE)
            .args(["-c", "commit.gpgsign=false", "-c"])
            .arg(format!("core.hooksPath={NULL_FILE}"));
        cmd
    }

    fn git_in(dir: &Path, args: &[&str]) -> std::process::Output {
        isolated_git().args(args).current_dir(dir).output().unwrap()
    }

    /// Run git against the private store itself.
    fn private_git(snaps: &GitSnapshots, args: &[&str]) -> std::process::Output {
        isolated_git()
            .arg(format!("--git-dir={}", snaps.git_dir.display()))
            .args(args)
            .output()
            .unwrap()
    }

    /// Text of one private ref's content (`<ref>:<path>`).
    fn private_show(snaps: &GitSnapshots, spec: &str) -> String {
        let out = private_git(snaps, &["show", spec]);
        assert!(out.status.success(), "git show {spec}: {}", out.status);
        String::from_utf8(out.stdout).unwrap()
    }

    fn ref_count(snaps: &GitSnapshots, namespace: &str) -> usize {
        let out = private_git(snaps, &["for-each-ref", "--format=%(refname)", namespace]);
        String::from_utf8_lossy(&out.stdout).lines().count()
    }

    /// `git_dir` is `<data>/git-snapshots/<encoded>`: drop the test's
    /// whole data root, then the work tree.
    fn cleanup(snaps: &GitSnapshots, dir: &Path) {
        if let Some(root) = snaps.git_dir.parent().and_then(Path::parent) {
            let _ = std::fs::remove_dir_all(root);
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_disabled_store_has_no_snapshot_to_undo() {
        // `$HOME`, `/` and inert handles answer "no snapshot", so the
        // engine's /undo falls through to the per-file journal
        assert_eq!(GitSnapshots::inert().undo(), Ok(None));
        assert!(matches!(
            GitSnapshots::inert().undo_detailed(),
            Ok(UndoOutcome::Unavailable(_))
        ));
    }

    #[test]
    fn git_snapshot_borrows_alternates_and_undoes_bash_like_mutations() {
        let dir = temp_repo("roundtrip");
        let head_before = git_in(&dir, &["rev-parse", "HEAD"]).stdout;
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("strand-1");
        let commit = snaps
            .checkpoint("pre-turn-1", 0)
            .expect("checkpoint succeeds");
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
        assert_eq!((undone.restored, undone.removed), (1, 1));
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "v1\n");
        assert!(
            !dir.join("created_by_bash.txt").exists(),
            "new file created during turn must be removed"
        );
        // the tree the restore replaced is parked, not lost
        let parked = undone
            .parked
            .expect("a changing restore parks the tree it replaces");
        assert_eq!(
            private_show(&snaps, &format!("{parked}:a.txt")),
            "v2-from-bash\n"
        );
        assert_eq!(ref_count(&snaps, PARKED_REFS), 1);
        // the undone snapshot is consumed along with its ref
        assert_eq!(snaps.undo(), Ok(None));
        assert_eq!(snaps.undo_detailed(), Ok(UndoOutcome::NoSnapshot));
        assert_eq!(
            ref_count(&snaps, SNAP_REFS),
            0,
            "an undone snapshot is unreferenced"
        );
        // Project's own HEAD was never touched
        assert_eq!(git_in(&dir, &["rev-parse", "HEAD"]).stdout, head_before);
        cleanup(&snaps, &dir);
    }

    #[test]
    fn excludes_files_over_one_mib() {
        let dir = temp_repo("large");
        std::fs::write(dir.join("huge.bin"), vec![0u8; 1_100_000]).unwrap();
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        let exclude = std::fs::read_to_string(snaps.git_dir.join("info/exclude")).unwrap();
        assert!(exclude.contains("/huge.bin"), "large file must be excluded");
        cleanup(&snaps, &dir);
    }

    #[test]
    fn a_file_that_shrank_below_the_cap_rejoins_snapshots() {
        let dir = temp_repo("reentry");
        std::fs::write(dir.join("big.bin"), vec![0u8; 1_100_000]).unwrap();
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn-1", 0).expect("checkpoint succeeds");
        assert!(
            std::fs::read_to_string(snaps.git_dir.join("info/exclude"))
                .unwrap()
                .contains("/big.bin")
        );
        // now under the cap: the next checkpoint must stop hiding it
        std::fs::write(dir.join("big.bin"), b"small\n").unwrap();
        snaps.checkpoint("turn-2", 0).expect("checkpoint succeeds");
        assert!(
            !std::fs::read_to_string(snaps.git_dir.join("info/exclude"))
                .unwrap()
                .contains("/big.bin"),
            "exclude is rewritten from the current scan, never appended"
        );
        std::fs::write(dir.join("big.bin"), b"changed\n").unwrap();
        let undone = snaps.undo().unwrap().expect("one snapshot");
        assert_eq!(undone.restored, 1);
        assert_eq!(
            std::fs::read(dir.join("big.bin")).unwrap(),
            b"small\n",
            "a shrunken file is snapshotted again"
        );
        cleanup(&snaps, &dir);
    }

    #[test]
    fn exclude_patterns_escape_gitignore_metacharacters() {
        let dir = temp_repo("escape");
        std::fs::write(dir.join("data[1].bin"), vec![0u8; 1_100_000]).unwrap();
        std::fs::write(dir.join("data1.bin"), b"small\n").unwrap();
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        let exclude = std::fs::read_to_string(snaps.git_dir.join("info/exclude")).unwrap();
        assert!(
            exclude.contains(r"/data\[1].bin"),
            "the bracket is escaped: {exclude}"
        );
        // the escaped pattern matches the literal name only
        assert_eq!(
            snaps.git_code(&["check-ignore", "-q", "--no-index", "--", "data[1].bin"]),
            Some(0)
        );
        assert_eq!(
            snaps.git_code(&["check-ignore", "-q", "--no-index", "--", "data1.bin"]),
            Some(1),
            "data[1].bin must not hide data1.bin"
        );
        cleanup(&snaps, &dir);
    }

    #[test]
    fn second_undo_removes_a_file_an_earlier_turn_created() {
        let dir = temp_repo("twice");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        let first = snaps.checkpoint("turn-1", 0).expect("checkpoint succeeds");
        // turn 1 creates a file and edits another; turn 2 edits again
        std::fs::write(dir.join("made_in_turn_1.txt"), "new\n").unwrap();
        std::fs::write(dir.join("a.txt"), "turn-1\n").unwrap();
        snaps.checkpoint("turn-2", 0).expect("checkpoint succeeds");
        std::fs::write(dir.join("a.txt"), "turn-2\n").unwrap();

        let one = snaps.undo().unwrap().expect("snapshot 2");
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt")).unwrap(),
            "turn-1\n"
        );
        assert!(
            dir.join("made_in_turn_1.txt").exists(),
            "one undo steps back one turn only"
        );
        assert_eq!((one.restored, one.removed), (1, 0));

        let two = snaps.undo().unwrap().expect("snapshot 1");
        assert_eq!(two.commit, first);
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "v1\n");
        assert!(
            !dir.join("made_in_turn_1.txt").exists(),
            "turn-1 staged the file into the private index: a second undo must still remove it"
        );
        assert_eq!((two.restored, two.removed), (1, 1));
        cleanup(&snaps, &dir);
    }

    #[cfg(unix)]
    #[test]
    fn quoted_names_with_newlines_and_backslashes_are_removed() {
        let dir = temp_repo("weird-names");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn-1", 0).expect("checkpoint succeeds");
        let names = ["weird\nname.txt", "q\"uote.txt", "back\\slash.txt"];
        for name in names {
            std::fs::write(dir.join(name), "x\n").unwrap();
        }
        // turn 2 stages them into the private index, so the second undo
        // learns about them through `git diff --name-only`, not ls-files
        snaps.checkpoint("turn-2", 0).expect("checkpoint succeeds");
        snaps.undo().unwrap().expect("turn 2 restored");
        let undone = snaps.undo().unwrap().expect("turn 1 restored");
        assert_eq!(undone.removed, names.len());
        for name in names {
            assert!(
                !dir.join(name).exists(),
                "a created file with a quoted name is removed: {name:?}"
            );
        }
        cleanup(&snaps, &dir);
    }

    #[test]
    fn project_tracked_files_are_snapshotted_however_large() {
        let dir = temp_repo("tracked-large");
        let original = vec![b'x'; 1_100_000];
        std::fs::write(dir.join("big.lock"), &original).unwrap();
        for args in [&["add", "."][..], &["commit", "-q", "-m", "big"][..]] {
            let out = git_in(&dir, args);
            assert!(out.status.success(), "git {args:?} failed");
        }
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        let exclude = std::fs::read_to_string(snaps.git_dir.join("info/exclude")).unwrap();
        assert!(
            !exclude.contains("big.lock"),
            "a project-tracked file is borrowed, never excluded: {exclude}"
        );
        std::fs::write(dir.join("big.lock"), vec![b'y'; 1_100_000]).unwrap();
        let undone = snaps.undo().unwrap().expect("one snapshot");
        assert_eq!(undone.restored, 1);
        assert_eq!(std::fs::read(dir.join("big.lock")).unwrap(), original);
        cleanup(&snaps, &dir);
    }

    #[test]
    fn a_failed_checkpoint_takes_its_turns_place_instead_of_an_older_snapshot() {
        let dir = temp_repo("failed");
        let mut snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        let first = snaps.checkpoint("turn-1", 0).expect("checkpoint succeeds");
        let store_dir = snaps.git_dir.clone();

        // turn 2's checkpoint cannot reach the store: a file sits where
        // the git dir belongs
        std::fs::write(dir.join("blocker"), "not a directory\n").unwrap();
        snaps.git_dir = dir.join("blocker").join("git");
        assert!(
            snaps.checkpoint("turn-2", 0).is_err(),
            "the failure is reported to the caller"
        );
        snaps.git_dir = store_dir;
        std::fs::write(dir.join("a.txt"), "turn-2\n").unwrap();

        // /undo for turn 2 says the checkpoint failed (the engine falls
        // back to the per-file journal) — it never jumps to turn 1's tree
        assert!(matches!(
            snaps.undo_detailed(),
            Ok(UndoOutcome::Unavailable(reason)) if reason.contains("checkpoint failed")
        ));
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt")).unwrap(),
            "turn-2\n"
        );
        // the next /undo does step back to turn 1
        assert_eq!(snaps.undo().unwrap().map(|o| o.commit), Some(first));
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "v1\n");
        cleanup(&snaps, &dir);
    }

    #[test]
    fn a_failed_pre_undo_park_keeps_the_snapshot_and_the_work_tree() {
        let dir = temp_repo("park-fail");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        let commit = snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        std::fs::write(dir.join("a.txt"), "edited\n").unwrap();
        std::fs::write(dir.join("notes.txt"), "keep me\n").unwrap();
        // a nested repository with no commits cannot be staged: parking
        // the tree the restore would overwrite must fail closed
        std::fs::create_dir_all(dir.join("nested")).unwrap();
        assert!(
            git_in(&dir.join("nested"), &["init", "-q"])
                .status
                .success()
        );

        let err = snaps.undo_detailed().expect_err("parking fails closed");
        assert!(
            err.contains("does not have a commit"),
            "the park error is surfaced: {err}"
        );
        // the checkout never ran: nothing was overwritten or consumed
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt")).unwrap(),
            "edited\n"
        );
        assert!(dir.join("notes.txt").exists());
        assert_eq!(snaps.store.lock().stack.len(), 1, "the place survives");
        assert_eq!(ref_count(&snaps, SNAP_REFS), 1, "its ref survives");

        // once the tree can be staged again, the same undo goes through
        std::fs::remove_dir_all(dir.join("nested")).unwrap();
        let UndoOutcome::Restored(undone) = snaps.undo_detailed().expect("retry") else {
            panic!("the retry restores the snapshot");
        };
        assert_eq!(undone.commit, commit);
        assert_eq!(std::fs::read_to_string(dir.join("a.txt")).unwrap(), "v1\n");
        assert!(!dir.join("notes.txt").exists());
        cleanup(&snaps, &dir);
    }

    #[test]
    fn a_pruned_snapshot_is_reported_instead_of_half_restored() {
        let dir = temp_repo("pruned");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        let commit = snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        std::fs::write(dir.join("a.txt"), "turn\n").unwrap();
        // lose the snapshot's commit object
        let object = snaps
            .store_dir()
            .join("objects")
            .join(&commit[..2])
            .join(&commit[2..]);
        std::fs::remove_file(&object).expect("the loose commit object");

        let outcome = snaps.undo_detailed().expect("a reason, not an error");
        assert!(
            matches!(&outcome, UndoOutcome::Unavailable(reason)
                if reason.contains("pruned or unreachable")),
            "{outcome:?}"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt")).unwrap(),
            "turn\n",
            "the work tree is untouched"
        );
        // the broken place is consumed along with its ref
        assert_eq!(snaps.store.lock().stack.len(), 0);
        assert_eq!(ref_count(&snaps, SNAP_REFS), 0);
        cleanup(&snaps, &dir);
    }

    #[test]
    fn snapshots_are_pruned_beyond_the_undo_depth_and_after_max_age() {
        let dir = temp_repo("retention");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        let seed = snaps.checkpoint("seed", 0).expect("checkpoint succeeds");
        {
            let mut store = snaps.store.lock();
            store.max_per_strand = 2;
        }
        // a ref a session left a week ago (its stamp is the ref name)
        let ancient = format!("{SNAP_REFS}{}1000", ref_prefix("s1"));
        let out = private_git(&snaps, &["update-ref", &ancient, &seed]);
        assert!(out.status.success(), "ancient ref written");

        let second = snaps.checkpoint("turn-2", 0).expect("checkpoint succeeds");
        let newest = snaps.checkpoint("turn-3", 0).expect("checkpoint succeeds");

        // depth 2 keeps turns 2 and 3; the ancient ref aged out; seed
        // fell off the stack and lost its ref
        assert_eq!(ref_count(&snaps, SNAP_REFS), 2);
        assert_eq!(snaps.store.lock().stack.len(), 2);
        let undone = snaps.undo().unwrap().expect("snapshot 3");
        assert_eq!(undone.commit, newest);
        assert_eq!(snaps.undo().unwrap().map(|o| o.commit), Some(second));
        cleanup(&snaps, &dir);
    }

    #[test]
    fn project_attributes_never_rewrite_snapshot_bytes() {
        let dir = temp_repo("attributes");
        // the project asks git to convert line endings; a snapshot must
        // be the bytes on disk, and a restore must not obey that either
        std::fs::write(dir.join(".gitattributes"), "*.txt text eol=crlf\n").unwrap();
        std::fs::write(dir.join("lf.txt"), "a\nb\n").unwrap();
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        std::fs::write(dir.join("lf.txt"), "c\nd\ne\n").unwrap();
        let undone = snaps.undo().unwrap().expect("one snapshot");
        assert_eq!(undone.restored, 1);
        assert_eq!(
            std::fs::read(dir.join("lf.txt")).unwrap(),
            b"a\nb\n",
            "bytes come back exactly — no CRLF conversion"
        );
        cleanup(&snaps, &dir);
    }

    #[test]
    fn covers_excludes_ignored_paths_nested_repos_and_files_outside_the_work_tree() {
        let dir = temp_repo("covers");
        std::fs::write(dir.join(".gitignore"), "ignored.txt\n").unwrap();
        std::fs::write(dir.join("kept.txt"), "x\n").unwrap();
        std::fs::write(dir.join("ignored.txt"), "x\n").unwrap();
        std::fs::create_dir_all(dir.join("nested")).unwrap();
        assert!(
            git_in(&dir.join("nested"), &["init", "-q"])
                .status
                .success()
        );
        std::fs::write(dir.join("nested/inner.txt"), "x\n").unwrap();
        let outside = std::env::temp_dir().join(format!(
            "ka-gitsnap-outside-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        std::fs::write(&outside, "x\n").unwrap();

        let snaps = GitSnapshots::open(&dir);
        // a nested repo with no commit cannot be staged: the checkpoint
        // fails closed and says so (the turn keeps its per-file undo)
        assert!(
            snaps.checkpoint("turn", 0).is_err(),
            "a nested repo without commits fails the checkpoint closed"
        );
        assert_eq!(ref_count(&snaps, SNAP_REFS), 0, "no half snapshot is kept");
        assert!(snaps.covers(&dir.join("kept.txt")));
        assert!(
            !snaps.covers(&dir.join("ignored.txt")),
            "gitignored paths never enter a snapshot"
        );
        assert!(
            !snaps.covers(&dir.join("nested/inner.txt")),
            "a nested repository is one gitlink"
        );
        assert!(!snaps.covers(&outside), "nothing outside the work tree");
        let _ = std::fs::remove_file(&outside);
        cleanup(&snaps, &dir);
    }

    #[cfg(unix)]
    #[test]
    fn covers_resolves_symlinks_and_rejects_dot_git_paths() {
        let dir = temp_repo("covers-links");
        let outside = std::env::temp_dir().join(format!(
            "ka-gitsnap-escape-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("leaked.txt"), "x\n").unwrap();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("normal.txt"), "x\n").unwrap();
        std::fs::write(dir.join("sub/inner.txt"), "x\n").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("escape")).unwrap();

        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s1");
        snaps.checkpoint("turn", 0).expect("checkpoint succeeds");
        assert!(snaps.covers(&dir.join("normal.txt")));
        assert!(snaps.covers(&dir.join("sub/inner.txt")));
        assert!(
            !snaps.covers(&dir.join("escape/leaked.txt")),
            "a symlink pointing out of the work tree is not covered"
        );
        assert!(
            !snaps.covers(&dir.join(".git/index")),
            "the project's own .git is never covered"
        );
        let _ = std::fs::remove_dir_all(&outside);
        cleanup(&snaps, &dir);
    }

    #[test]
    fn a_fresh_process_finds_the_strand_snapshots_in_the_store() {
        let dir = temp_repo("reopen");
        let newest = {
            let session = GitSnapshots::open(&dir);
            session.set_strand("s1");
            session
                .checkpoint("turn-1", 0)
                .expect("checkpoint succeeds");
            std::fs::write(dir.join("a.txt"), "turn-1\n").unwrap();
            let newest = session
                .checkpoint("turn-2", 3)
                .expect("checkpoint succeeds");
            std::fs::write(dir.join("a.txt"), "turn-2\n").unwrap();
            newest
        };
        // `ka undo` runs in its own process: no in-memory stack
        let fresh = GitSnapshots::open(&dir);
        assert!(!fresh.reopen(), "nothing before a strand is pointed at");
        fresh.set_strand("s1");
        assert!(fresh.reopen(), "the store still has the strand's snapshots");
        let undone = fresh.undo().unwrap().expect("the newest snapshot");
        assert_eq!(undone.commit, newest);
        assert_eq!(undone.journal_mark, 3, "the journal mark rode the ref name");
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt")).unwrap(),
            "turn-1\n"
        );
        cleanup(&fresh, &dir);
    }

    #[test]
    fn gc_reclaims_only_stores_no_project_has_touched_for_the_window() {
        let dir = temp_repo("gc");
        let data = ka_strand::data_dir();
        let fresh = GitSnapshots::open(&dir);
        fresh.set_strand("s1");
        fresh.checkpoint("now", 0).expect("checkpoint succeeds");

        // a second project's store under the same root, last touched 1970
        let other = std::env::temp_dir().join(format!(
            "ka-gitsnap-gc-other-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&other);
        std::fs::create_dir_all(&other).unwrap();
        let aged_dir = {
            let aged = GitSnapshots::open(&other);
            aged.set_strand("s2");
            let sha = aged.checkpoint("old", 0).expect("checkpoint succeeds");
            let refs = private_git(&aged, &["for-each-ref", "--format=%(refname)"]);
            for refname in String::from_utf8_lossy(&refs.stdout).lines() {
                assert!(
                    private_git(&aged, &["update-ref", "-d", refname])
                        .status
                        .success()
                );
            }
            let ancient = format!("{SNAP_REFS}{}1000", ref_prefix("s2"));
            assert!(
                private_git(&aged, &["update-ref", &ancient, &sha])
                    .status
                    .success()
            );
            aged.store_dir().to_path_buf()
        };

        assert_eq!(gc_abandoned_stores(&data, 30), 1);
        assert!(!aged_dir.exists(), "the untouched store is reclaimed");
        assert!(fresh.store_dir().exists(), "the live store stays");
        cleanup(&fresh, &dir);
        let _ = std::fs::remove_dir_all(&other);
    }

    #[test]
    fn bisect_pinpoints_first_failing_turn_snapshot() {
        let dir = temp_repo("bisect");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s-bisect");

        // Turn 0: good
        std::fs::write(dir.join("val.txt"), "ok\n").unwrap();
        snaps.checkpoint("t0", 0).unwrap();
        // Turn 1: still good
        std::fs::write(dir.join("other.txt"), "x\n").unwrap();
        snaps.checkpoint("t1", 1).unwrap();
        // Turn 2: regression introduced!
        std::fs::write(dir.join("val.txt"), "broken\n").unwrap();
        snaps.checkpoint("t2", 2).unwrap();
        // Turn 3: still broken
        std::fs::write(dir.join("extra.txt"), "y\n").unwrap();
        snaps.checkpoint("t3", 3).unwrap();

        let outcome = snaps.bisect("grep -qx ok val.txt").unwrap();
        match outcome {
            BisectOutcome::FirstFailure {
                last_good_turn,
                first_bad_turn,
                diff_stat,
                ..
            } => {
                assert_eq!(last_good_turn, 1);
                assert_eq!(first_bad_turn, 2);
                assert!(diff_stat.contains("val.txt"), "{diff_stat}");
            }
            other => panic!("expected FirstFailure, got {other:?}"),
        }
        // Live working tree untouched
        assert_eq!(
            std::fs::read_to_string(dir.join("val.txt")).unwrap(),
            "broken\n"
        );
        cleanup(&snaps, &dir);
    }

    #[test]
    fn bisect_timeout_kills_hung_probe_and_treats_it_as_failing() {
        let dir = temp_repo("bisect-timeout");
        let snaps = GitSnapshots::open(&dir);
        snaps.set_strand("s-bisect-timeout");
        std::fs::write(dir.join("flag.txt"), "fast\n").unwrap();
        snaps.checkpoint("t0", 0).unwrap();
        std::fs::write(dir.join("flag.txt"), "hang\n").unwrap();
        snaps.checkpoint("t1", 1).unwrap();

        let started = std::time::Instant::now();
        let outcome = snaps
            .bisect_with_timeout(
                "grep -qx fast flag.txt || sleep 30",
                Duration::from_millis(200),
            )
            .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "hung probe must be killed promptly, took {:?}",
            started.elapsed()
        );
        assert!(matches!(
            outcome,
            BisectOutcome::FirstFailure {
                last_good_turn: 0,
                first_bad_turn: 1,
                ..
            }
        ));
        cleanup(&snaps, &dir);
    }
}
