//! The glob hand: gitignore-aware filename matching, bounded results.

use std::future::Future;
use std::pin::Pin;

use serde_json::{Value, json};

use super::{Hand, HandContext, HandDef, ToolOutput};

/// Maximum matches returned.
pub const MAX_RESULTS: usize = 200;
/// Walk cap: collect up to this many matching paths before sorting by
/// mtime newest-first and slicing to [`MAX_RESULTS`].
pub const WALK_CAP: usize = 10_000;

/// The glob tool.
pub struct GlobHand;

impl Hand for GlobHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "glob".to_string(),
            description: "Find files by glob pattern (e.g. `src/**/*.rs`, brace alternatives \
                `*.{rs,toml}`, character classes `[a-z]`), respecting .gitignore and \
                .kaignore. Results collected across a 10,000-path walk cap, sorted \
                newest-first, then capped at 200."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Glob pattern (*, ?, **, {a,b}, [a-z])" },
                    "path": { "type": "string", "description": "Root directory (default: cwd)" },
                    "include_hidden": { "type": "boolean", "description": "Include hidden files/directories (default false)" }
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
                return ToolOutput::err("glob: missing required 'pattern'");
            };
            let roots = match args.get("path").and_then(Value::as_str) {
                Some(p) => vec![super::read::resolve(ctx, p)],
                None => ctx.workspace_roots(),
            };
            let Some(matcher) = glob_regex(pattern) else {
                return ToolOutput::err(format!("glob: cannot translate pattern {pattern:?}"));
            };
            let include_hidden = args
                .get("include_hidden")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            // Blocking filesystem walk: keep it off the async runtime so
            // a repo-wide glob cannot stall event pumping (ka runs a
            // single-threaded executor).
            let joined =
                tokio::task::spawn_blocking(move || walk_matches(&roots, &matcher, include_hidden))
                    .await
                    .map_err(|e| format!("glob: walk task failed: {e}"));
            match joined {
                Ok(out) if out.is_empty() => ToolOutput::ok("no matches"),
                Ok(out) => ToolOutput::ok(out),
                Err(msg) => ToolOutput::err(msg),
            }
        })
    }
}

/// Blocking worker: walk every root (gitignore-aware, `.kaignore`-aware),
/// collect up to [`WALK_CAP`] matches before sorting newest-first and
/// slicing to [`MAX_RESULTS`]. The primary root renders paths relative to
/// itself; extra workspace roots render absolute paths so results stay
/// unambiguous.
fn walk_matches(
    roots: &[std::path::PathBuf],
    matcher: &regex::Regex,
    include_hidden: bool,
) -> String {
    let mut hits: Vec<(std::time::SystemTime, String)> = Vec::new();
    let mut walk_capped = false;
    for (idx, root) in roots.iter().enumerate() {
        if hits.len() >= WALK_CAP {
            walk_capped = true;
            break;
        }
        let walker = ignore::WalkBuilder::new(root)
            .hidden(!include_hidden)
            .git_ignore(true)
            .git_global(true)
            .add_custom_ignore_filename(".kaignore")
            .build();
        for entry in walker.flatten() {
            let Ok(rel) = entry.path().strip_prefix(root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if rel_str.is_empty() {
                continue;
            }
            if matcher.is_match(&rel_str) {
                let mtime = entry
                    .metadata()
                    .ok()
                    .and_then(|m| m.modified().ok())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                let display = if idx == 0 {
                    rel_str
                } else {
                    entry.path().to_string_lossy().replace('\\', "/")
                };
                hits.push((mtime, display));
                if hits.len() >= WALK_CAP {
                    walk_capped = true;
                    break;
                }
            }
        }
    }
    if hits.is_empty() {
        return String::new();
    }
    hits.sort_by_key(|h| std::cmp::Reverse(h.0));
    let truncated = hits.len() > MAX_RESULTS || walk_capped;
    hits.truncate(MAX_RESULTS);
    let mut out = String::new();
    for (_, rel) in &hits {
        out.push_str(rel);
        out.push('\n');
    }
    if truncated {
        out.push_str("[...capped at 200 matches]\n");
    }
    out
}

/// Translate a glob pattern to a regex for full-path matching, supporting
/// `**`, `?`, brace alternatives `{a,b,c}` (nested), and character
/// classes `[a-z]` / `[!a-z]`.
pub(crate) fn glob_regex(pattern: &str) -> Option<regex::Regex> {
    let body = translate_glob(pattern);
    regex::Regex::new(&format!("(?s)^{body}$")).ok()
}

fn translate_glob(pattern: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut re = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if chars.get(i + 1) == Some(&'*') {
                    i += 2;
                    if chars.get(i) == Some(&'/') {
                        i += 1;
                        re.push_str("(.*/)?");
                    } else {
                        re.push_str(".*");
                    }
                } else {
                    i += 1;
                    re.push_str("[^/]*");
                }
            }
            '?' => {
                i += 1;
                re.push_str("[^/]");
            }
            '{' => {
                if let Some((alts, next)) = brace_alternatives(&chars, i) {
                    re.push_str("(?:");
                    for (idx, alt) in alts.iter().enumerate() {
                        if idx > 0 {
                            re.push('|');
                        }
                        re.push_str(&translate_glob(alt));
                    }
                    re.push(')');
                    i = next;
                } else {
                    re.push_str("\\{");
                    i += 1;
                }
            }
            '[' => {
                if let Some((class, next)) = char_class(&chars, i) {
                    re.push_str(&class);
                    i = next;
                } else {
                    re.push_str("\\[");
                    i += 1;
                }
            }
            '.' | '+' | '(' | ')' | ']' | '}' | '^' | '$' | '|' | '\\' => {
                re.push('\\');
                re.push(chars[i]);
                i += 1;
            }
            c => {
                re.push(c);
                i += 1;
            }
        }
    }
    re
}

fn brace_alternatives(chars: &[char], start: usize) -> Option<(Vec<String>, usize)> {
    let mut depth = 0usize;
    let mut alts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut i = start;
    let mut saw_comma = false;
    while i < chars.len() {
        match chars[i] {
            '{' => {
                depth += 1;
                if depth > 1 {
                    cur.push('{');
                }
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    alts.push(cur);
                    if saw_comma {
                        return Some((alts, i + 1));
                    }
                    return None;
                }
                cur.push('}');
            }
            ',' if depth == 1 => {
                saw_comma = true;
                alts.push(std::mem::take(&mut cur));
            }
            c => cur.push(c),
        }
        i += 1;
    }
    None
}

fn char_class(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut i = start + 1;
    if i >= chars.len() {
        return None;
    }
    let mut out = String::from("[");
    if chars[i] == '!' || chars[i] == '^' {
        out.push('^');
        i += 1;
    }
    let mut closed = false;
    while i < chars.len() {
        let c = chars[i];
        if c == ']' {
            closed = true;
            i += 1;
            break;
        }
        if c == '\\' {
            out.push_str("\\\\");
        } else if c == '[' {
            out.push_str("\\[");
        } else {
            out.push(c);
        }
        i += 1;
    }
    if !closed {
        return None;
    }
    out.push(']');
    Some((out, i))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;
    use crate::hands::{Ledger, Spill};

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

    #[test]
    fn glob_patterns_translate() {
        let r = glob_regex("src/**/*.rs").unwrap();
        assert!(r.is_match("src/a.rs"));
        assert!(r.is_match("src/x/y/a.rs"));
        assert!(!r.is_match("src/a.ts"));
        let r = glob_regex("*.toml").unwrap();
        assert!(r.is_match("Cargo.toml"));
        assert!(
            !r.is_match("sub/Cargo.toml"),
            "single * must not cross directories"
        );
    }

    #[tokio::test]
    async fn respects_gitignore() {
        let dir = std::env::temp_dir().join(format!("ka-glob-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(dir.join(".gitignore"), "target/\n").unwrap();
        std::fs::write(dir.join("src/a.rs"), "x").unwrap();
        std::fs::write(dir.join("target/junk.rs"), "x").unwrap();
        // gitignore only applies inside git repos for the `ignore` crate
        std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&dir)
            .output()
            .unwrap();

        let ctx = ctx_for(&dir);
        let out = GlobHand.execute(&json!({"pattern": "**/*.rs"}), &ctx).await;
        assert!(out.content.contains("src/a.rs"), "{}", out.content);
        assert!(
            !out.content.contains("junk.rs"),
            "gitignore must be respected:\n{}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn brace_expansion_and_character_classes_translate() {
        let r = glob_regex("*.{rs,toml}").unwrap();
        assert!(r.is_match("lib.rs"));
        assert!(r.is_match("Cargo.toml"));
        assert!(!r.is_match("lib.py"));
        let r = glob_regex("src/[a-z].rs").unwrap();
        assert!(r.is_match("src/a.rs"));
        assert!(!r.is_match("src/1.rs"));
        let r = glob_regex("src/[!0-9].rs").unwrap();
        assert!(r.is_match("src/x.rs"));
        assert!(!r.is_match("src/9.rs"));
        let r = glob_regex("src/**/*.{rs,ts}").unwrap();
        assert!(r.is_match("src/a.rs"));
        assert!(r.is_match("src/x/y/b.ts"));
        let r = glob_regex("nested/{a,{b,c}}.txt").unwrap();
        assert!(r.is_match("nested/a.txt"));
        assert!(r.is_match("nested/c.txt"));
        assert!(!r.is_match("nested/d.txt"));
    }

    #[tokio::test]
    async fn include_hidden_and_kaignore_apply() {
        let dir = std::env::temp_dir().join(format!("ka-glob-hidden-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".github/workflows")).unwrap();
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join(".github/workflows/ci.yml"), "name: ci\n").unwrap();
        std::fs::write(dir.join("src/keep.rs"), "x").unwrap();
        std::fs::write(dir.join("src/ignored.rs"), "x").unwrap();
        std::fs::write(dir.join(".kaignore"), "ignored.rs\n").unwrap();
        std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&dir)
            .output()
            .unwrap();

        let ctx = ctx_for(&dir);
        let out = GlobHand
            .execute(&json!({"pattern": "**/*.yml"}), &ctx)
            .await;
        assert!(
            !out.content.contains("ci.yml"),
            "hidden excluded by default: {}",
            out.content
        );
        let out = GlobHand
            .execute(
                &json!({"pattern": "**/*.yml", "include_hidden": true}),
                &ctx,
            )
            .await;
        assert!(
            out.content.contains(".github/workflows/ci.yml"),
            "{}",
            out.content
        );
        let out = GlobHand.execute(&json!({"pattern": "**/*.rs"}), &ctx).await;
        assert!(out.content.contains("src/keep.rs"), "{}", out.content);
        assert!(
            !out.content.contains("ignored.rs"),
            ".kaignore must exclude: {}",
            out.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn sorts_newest_first_before_slicing_to_max_results() {
        let dir = std::env::temp_dir().join(format!("ka-glob-newest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..450 {
            let p = dir.join(format!("f{i:03}.txt"));
            std::fs::write(&p, "x").unwrap();
            let age = std::time::Duration::from_secs(1_000 + i as u64);
            let t = std::time::SystemTime::UNIX_EPOCH + age;
            let _ = filetime_set(&p, t);
        }
        let ctx = ctx_for(&dir);
        let out = GlobHand.execute(&json!({"pattern": "*.txt"}), &ctx).await;
        let lines: Vec<&str> = out.content.lines().collect();
        assert!(
            out.content.contains("[...capped at 200 matches]"),
            "{}",
            out.content
        );
        assert_eq!(
            lines.iter().filter(|l| l.ends_with(".txt")).count(),
            MAX_RESULTS
        );
        // newest mtime (f449) must survive the slice even though 450 files matched
        assert!(out.content.contains("f449.txt"), "newest must be kept");
    }

    fn filetime_set(path: &std::path::Path, t: std::time::SystemTime) -> std::io::Result<()> {
        // No libc dep: use `touch -d @<secs>` on Unix; skip silently elsewhere.
        #[cfg(unix)]
        {
            let secs = t
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            std::process::Command::new("touch")
                .arg("-d")
                .arg(format!("@{secs}"))
                .arg(path)
                .status()?;
        }
        #[cfg(not(unix))]
        let _ = (path, t);
        Ok(())
    }
}
