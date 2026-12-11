//! Read-only git awareness: branch + dirty list via the `git` binary. ka
//! never mutates the repository through this module.

use std::process::Command;

/// Snapshot of repository state.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RepoSnapshot {
    /// Current branch name (`HEAD` when detached, empty when not a repo).
    pub branch: String,
    /// Dirty (modified/untracked) paths, capped at 50.
    pub dirty: Vec<String>,
}

/// Fast filesystem check: true when `$GIT_DIR` is set or any ancestor of
/// `cwd` contains a `.git` entry (directory or worktree/submodule file).
/// Lets non-repo directories skip spawning `git` subprocesses altogether.
pub fn has_git_context(cwd: &std::path::Path) -> bool {
    if std::env::var_os("GIT_DIR").is_some_and(|v| !v.is_empty()) {
        return true;
    }
    cwd.ancestors().any(|dir| dir.join(".git").exists())
}

/// Locate the `.git` directory for `cwd` (handling worktree/submodule
/// `.git` files containing `gitdir: <path>`). Returns `None` when `$GIT_DIR`
/// is set (defer to the `git` binary) or no `.git` ancestor exists.
fn find_git_dir(cwd: &std::path::Path) -> Option<std::path::PathBuf> {
    if std::env::var_os("GIT_DIR").is_some_and(|v| !v.is_empty()) {
        return None;
    }
    for dir in cwd.ancestors() {
        let dot_git = dir.join(".git");
        let Ok(meta) = std::fs::metadata(&dot_git) else {
            continue;
        };
        if meta.is_dir() {
            return Some(dot_git);
        }
        if meta.is_file() {
            let text = std::fs::read_to_string(&dot_git).ok()?;
            let raw = text.lines().next()?.strip_prefix("gitdir:")?.trim();
            let p = std::path::Path::new(raw);
            return Some(if p.is_absolute() {
                p.to_path_buf()
            } else {
                dir.join(p)
            });
        }
    }
    None
}

/// Fast-path branch read straight from `.git/HEAD` without spawning `git`.
/// Returns `None` on unborn branches, packed-only refs, or unusual setups so
/// the caller falls back to `git rev-parse --abbrev-ref HEAD` for 100% parity.
fn fast_head_branch(cwd: &std::path::Path) -> Option<String> {
    let git_dir = find_git_dir(cwd)?;
    let head = std::fs::read_to_string(git_dir.join("HEAD")).ok()?;
    let line = head.trim();
    if let Some(ref_path) = line.strip_prefix("ref:") {
        let ref_path = ref_path.trim();
        let branch = ref_path.strip_prefix("refs/heads/")?;
        // Verify the ref resolves (unborn branch has no ref file and
        // `git rev-parse --abbrev-ref HEAD` fails on it).
        if git_dir.join(ref_path).is_file() {
            return Some(branch.to_string());
        }
        // Worktrees keep shared refs under `commondir`.
        if let Ok(common) = std::fs::read_to_string(git_dir.join("commondir")) {
            let common_rel = common.trim();
            let common_dir = if std::path::Path::new(common_rel).is_absolute() {
                std::path::PathBuf::from(common_rel)
            } else {
                git_dir.join(common_rel)
            };
            if common_dir.join(ref_path).is_file() {
                return Some(branch.to_string());
            }
        }
        return None;
    }
    // Detached HEAD: 40-char SHA-1 or 64-char SHA-256 hex digest.
    if (line.len() == 40 || line.len() == 64) && line.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Some("HEAD".to_string());
    }
    None
}

impl RepoSnapshot {
    /// Capture the snapshot for `cwd`. Non-repo → default (empty).
    pub fn capture(cwd: &std::path::Path) -> Self {
        if !has_git_context(cwd) {
            return Self::default();
        }
        let branch = Self::branch(cwd);
        let dirty = git_output(cwd, &["status", "--porcelain"])
            .map(|s| {
                s.lines()
                    .filter_map(|l| {
                        let path = l.get(3..)?.trim().to_string();
                        (!path.is_empty()).then_some(path)
                    })
                    .take(50)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Self { branch, dirty }
    }

    /// The current branch name (`HEAD` when detached, empty when not a
    /// repo). No status walk, for callers that need the branch alone.
    pub fn branch(cwd: &std::path::Path) -> String {
        if !has_git_context(cwd) {
            return String::new();
        }
        if let Some(branch) = fast_head_branch(cwd) {
            return branch;
        }
        git_output(cwd, &["rev-parse", "--abbrev-ref", "HEAD"])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_default()
    }

    /// One-line summary for the system prompt.
    pub fn summary(&self) -> String {
        if self.branch.is_empty() {
            return "(not a git repository)".to_string();
        }
        format!(
            "git branch {}, {} dirty file(s){}",
            self.branch,
            self.dirty.len(),
            self.dirty
                .first()
                .map(|f| format!(" (e.g. {f})"))
                .unwrap_or_default()
        )
    }
}

fn git_output(cwd: &std::path::Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(cwd)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use std::path::PathBuf;

    fn temp_repo(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ka-git-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for args in [
            ["init", "-q", "-b", "main"].as_slice(),
            ["config", "user.email", "t@t"].as_slice(),
            ["config", "user.name", "t"].as_slice(),
            ["commit", "--allow-empty", "-q", "-m", "x"].as_slice(),
        ] {
            let st = Command::new("git")
                .args(args)
                .current_dir(&dir)
                .output()
                .unwrap()
                .status;
            assert!(st.success(), "git {args:?} failed");
        }
        dir
    }

    #[test]
    fn captures_branch_and_dirty() {
        let dir = temp_repo("basic");
        let snap = RepoSnapshot::capture(&dir);
        assert_eq!(snap.branch, "main");
        assert!(snap.dirty.is_empty(), "{:?}", snap.dirty);

        std::fs::write(dir.join("new.txt"), "hi").unwrap();
        let snap = RepoSnapshot::capture(&dir);
        assert_eq!(snap.dirty, vec!["new.txt".to_string()]);
        assert!(snap.summary().contains("branch main"));
        assert_eq!(RepoSnapshot::branch(&dir), "main", "the branch alone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_repo_is_empty() {
        let dir = std::env::temp_dir().join(format!("ka-git-{}-none", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let snap = RepoSnapshot::capture(&dir);
        assert_eq!(snap.branch, "");
        assert!(snap.dirty.is_empty());
        assert!(snap.summary().contains("not a git repository"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
