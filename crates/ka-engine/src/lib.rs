//! ka engine crate: the turn machine and layered configuration. No I/O
//! beyond the queues; surfaces live elsewhere, wires live in ka-dialect.

pub mod agents;
mod canned;
pub mod checkpoint;
pub mod child_policy;
pub mod classifier;
pub mod config;
pub mod contract;
pub mod conventions;
pub mod dap;
pub mod diff;
mod engine;
pub mod failure_digest;
pub mod features;
mod fshooks;
pub mod hands;
pub mod lsp;
pub mod mcp;
pub mod mcp_cache;
pub mod mcp_oauth;
pub mod mcp_pins;
pub mod metrics;
pub mod output_filter;
pub mod readers;
pub mod skills_lock;
pub mod spawn;
pub mod trust;
pub mod verify;
pub mod voice;
pub mod wire;

pub use config::{Config, ConfigError};
pub use contract::{ContractVerdict, TaskContract};
pub use engine::{
    AUX_CALL_NS, CallLedgerEntry, CassetteMode, EngineHandle, StrandChoice, effective_debug_cfg,
    effective_lsp_cfg, format_call_ledger, lsp_hands, read_waypoint, spawn, spawn_full, spawn_with,
    spawn_with_cassette, spawn_with_speaker,
};
// Contract-test-only spawn (team_contracts.rs is the sole consumer):
// hidden from production builds like `trust::test_support`. The
// `team_contracts` suite declares `required-features = ["test-util"]`.
#[cfg(any(test, feature = "test-util"))]
pub use engine::spawn_with_team_speakers;

use std::path::{Path, PathBuf};

/// `std::fs::canonicalize`, minus Windows' verbatim (`\\?\`) prefix. A
/// verbatim path cannot be a shell word (MSYS `sh` drops its
/// backslashes), rejects `/` and `.` components with "os error 123", and
/// never equals the plain spelling of the same path — so every canonical
/// path ka keeps is simplified to `C:\…`.
pub fn canonicalize(path: impl AsRef<Path>) -> std::io::Result<PathBuf> {
    let resolved = std::fs::canonicalize(path)?;
    Ok(simplify(&resolved))
}

/// Drop a Windows verbatim prefix (`\\?\C:\…` → `C:\…`,
/// `\\?\UNC\server\share\…` → `\\server\share\…`); any other path is
/// returned as it is.
fn simplify(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        let mut components = path.components();
        match components.next() {
            Some(Component::Prefix(prefix)) => match prefix.kind() {
                Prefix::VerbatimDisk(disk) | Prefix::Disk(disk) => {
                    let mut out = PathBuf::from(format!("{}:\\", disk as char));
                    for component in components {
                        out.push(component);
                    }
                    out
                }
                Prefix::VerbatimUNC(server, share) | Prefix::UNC(server, share) => {
                    let mut out = PathBuf::from(r"\\");
                    out.push(server);
                    out.push(share);
                    for component in components {
                        out.push(component);
                    }
                    out
                }
                _ => path.to_path_buf(),
            },
            _ => path.to_path_buf(),
        }
    }
    #[cfg(not(windows))]
    {
        path.to_path_buf()
    }
}

/// Test helper: a path as one single-quoted shell word. A Windows path
/// carries backslashes and spaces that an unquoted word loses.
#[cfg(test)]
pub(crate) fn sh_path(path: &Path) -> String {
    format!("'{}'", path.display().to_string().replace('\'', "'\\''"))
}

/// The project root for ka's project-scope `.ka/` layer and everything
/// ka generates into it: the nearest ancestor of `cwd` (cwd included)
/// carrying a `.git` marker — a directory in a normal clone, a file in a
/// worktree or submodule. The walk mirrors AGENTS.md discovery: it stops
/// at the home directory and at `/`, and without any marker `cwd` itself
/// is the root, so non-git directories keep launch-dir behavior.
pub fn project_root(cwd: &Path) -> PathBuf {
    let home = std::env::var("HOME").map(PathBuf::from).ok();
    project_root_in(cwd, |p| p.join(".git").exists(), home.as_deref())
}

/// [`project_root`] with injectable marker probe and home (tests).
fn project_root_in(cwd: &Path, is_repo: impl Fn(&Path) -> bool, home: Option<&Path>) -> PathBuf {
    // Pre-canonicalize `home` once instead of on every ancestor step.
    // If `cwd` itself is already canonical (`canonicalize(cwd) == cwd`),
    // then every ancestor of `cwd` is also canonical — avoiding O(depth)
    // `canonicalize` syscalls during the walk.
    let canon_home = home.map(|h| crate::canonicalize(h).unwrap_or_else(|_| h.to_path_buf()));
    let cwd_is_canonical =
        home.is_some() && crate::canonicalize(cwd).ok().is_some_and(|c| c == cwd);
    let mut cur = cwd.to_path_buf();
    loop {
        if is_repo(&cur) {
            return cur;
        }
        // bounds: the home directory (a stray ~/.git must not claim
        // every session under $HOME), the filesystem root, and the
        // relative-path degenerate `""`. Unmarked walks fall back to
        // the launch dir itself.
        let at_home = match (home, canon_home.as_deref()) {
            (Some(h), Some(ch)) => {
                cur == h
                    || cur == ch
                    || (!cwd_is_canonical
                        && crate::canonicalize(&cur).ok().is_some_and(|c| c == ch))
            }
            _ => false,
        };
        if cur == Path::new("/") || cur == Path::new("") || at_home {
            return cwd.to_path_buf();
        }
        match cur.parent() {
            Some(parent) => cur = parent.to_path_buf(),
            None => return cwd.to_path_buf(),
        }
    }
}

#[cfg(test)]
mod project_root_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// Fake tree: `repos` are the directories that "carry .git".
    fn root_of(cwd: &str, repos: &[&str], home: Option<&str>) -> PathBuf {
        project_root_in(
            Path::new(cwd),
            |p| repos.iter().any(|r| Path::new(r) == p),
            home.map(Path::new),
        )
    }

    #[test]
    fn nearest_git_marker_wins() {
        let repos = ["/home/u/proj", "/home/u"];
        assert_eq!(
            root_of("/home/u/proj/crates/ka/src", &repos, Some("/home/u")),
            Path::new("/home/u/proj")
        );
    }

    #[test]
    fn cwd_itself_can_be_the_root() {
        let repos = ["/home/u/proj"];
        assert_eq!(
            root_of("/home/u/proj", &repos, Some("/home/u")),
            Path::new("/home/u/proj")
        );
    }

    #[test]
    fn unmarked_walk_falls_back_to_cwd() {
        assert_eq!(
            root_of("/home/u/notes/deep", &[], Some("/home/u")),
            Path::new("/home/u/notes/deep")
        );
    }

    #[test]
    fn home_bounds_the_walk() {
        // a repo marker "above" home is ignored: home is a bound
        assert_eq!(
            root_of("/home/u/notes", &["/repo"], Some("/home/u")),
            Path::new("/home/u/notes")
        );
        // home itself may be the root when marked
        assert_eq!(
            root_of("/home/u/notes", &["/home/u"], Some("/home/u")),
            Path::new("/home/u")
        );
    }

    /// The documented worktree/submodule shape: `.git` as a FILE. Uses
    /// the real probe against a temp tree.
    #[test]
    fn git_file_marker_is_a_root() {
        let dir = std::env::temp_dir().join(format!("ka-gitfile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("deep")).unwrap();
        std::fs::write(dir.join(".git"), "gitdir: /elsewhere/.git\n").unwrap();
        assert_eq!(
            project_root_in(&dir.join("deep"), |p| p.join(".git").exists(), None),
            dir
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
