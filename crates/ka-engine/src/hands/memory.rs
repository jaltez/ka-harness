//! The remember hand: the model stages durable memories for user
//! review (gemini's auto-memory inbox flow). Proposals land in
//! `.ka/memory/inbox.md`; nothing reaches a MEMORY.md until the user
//! accepts it from the TUI (`/memory`). The hand also offers read-only
//! `recall`/`search` over project/user `MEMORY.md` + the inbox, and
//! `forget` to remove a matching memory line. Task state belongs in the
//! todo tool, not here.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};

/// Max staged-note length (chars).
const NOTE_CAP: usize = 500;
/// Max recall matches returned.
const RECALL_CAP: usize = 100;

/// The remember tool (actions: remember | recall | search | forget).
pub struct RememberHand;

fn project_memory_path(cwd: &Path) -> PathBuf {
    crate::project_root(cwd).join("MEMORY.md")
}

fn user_memory_path() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join(".config/ka/MEMORY.md"))
}

fn inbox_path(cwd: &Path) -> PathBuf {
    crate::project_root(cwd).join(".ka/memory/inbox.md")
}

fn normalize_note(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strip the inbox's `- [<epoch>] ` prefix from one line.
fn strip_inbox_prefix(line: &str) -> &str {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix("- [") else {
        return trimmed;
    };
    let Some((stamp, tail)) = rest.split_once("] ") else {
        return trimmed;
    };
    if !stamp.is_empty() && stamp.bytes().all(|b| b.is_ascii_digit()) {
        tail.trim()
    } else {
        trimmed
    }
}

fn atomic_write(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp-{}",
        path.extension().and_then(|e| e.to_str()).unwrap_or("md"),
        std::process::id()
    ));
    std::fs::write(&tmp, content)?;
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn memory_files(ctx: &HandContext) -> Vec<(&'static str, PathBuf, bool)> {
    let mut out = vec![("inbox", inbox_path(&ctx.cwd), true)];
    out.push(("project MEMORY.md", project_memory_path(&ctx.cwd), false));
    if let Some(user) = user_memory_path() {
        out.push(("user MEMORY.md", user, false));
    }
    out
}

fn remember(_ctx: &HandContext, blind_inbox: &Path, raw_note: &str) -> ToolOutput {
    let note = normalize_note(raw_note);
    if note.is_empty() {
        return ToolOutput::err("remember: note is empty");
    }
    let note: String = note.chars().take(NOTE_CAP).collect();
    let inbox = blind_inbox.to_path_buf();
    if let Some(parent) = inbox.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return ToolOutput::err("remember: cannot create .ka/memory/".to_string());
        }
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("- [{stamp}] {note}");
    let body = std::fs::read_to_string(&inbox).unwrap_or_default();
    if body
        .lines()
        .any(|l| normalize_note(strip_inbox_prefix(l)) == note)
    {
        return ToolOutput::ok("already staged".to_string());
    }
    // keep the inbox bounded: newest 50 notes
    let mut lines: Vec<String> = body
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    lines.push(line);
    while lines.len() > 50 {
        lines.remove(0);
    }
    let mut next = lines.join("\n");
    next.push('\n');
    match atomic_write(&inbox, &next) {
        Ok(()) => ToolOutput::ok(format!(
            "staged for review ({}); the user accepts it via /memory — do not write \
             memory files yourself",
            inbox.display()
        )),
        Err(e) => ToolOutput::err(format!("remember: {e}")),
    }
}

fn recall(ctx: &HandContext, query: &str) -> ToolOutput {
    let needle = query.to_lowercase();
    let mut rows: Vec<String> = Vec::new();
    let mut truncated = false;
    for (label, path, is_inbox) in memory_files(ctx) {
        let Ok(body) = std::fs::read_to_string(&path) else {
            continue;
        };
        for (idx, line) in body.lines().enumerate() {
            let text = if is_inbox {
                strip_inbox_prefix(line)
            } else {
                line.trim()
            };
            if text.is_empty() {
                continue;
            }
            if needle.is_empty() || text.to_lowercase().contains(&needle) {
                if rows.len() >= RECALL_CAP {
                    truncated = true;
                    break;
                }
                rows.push(format!("{label}:{}: {line}", idx + 1));
            }
        }
        if truncated {
            break;
        }
    }
    if rows.is_empty() {
        return ToolOutput::ok("no matching memory lines".to_string());
    }
    let mut out = rows.join("\n");
    if truncated {
        out.push_str(&format!("\n[...capped at {RECALL_CAP} matches]\n"));
    }
    ToolOutput::ok(out)
}

fn forget(ctx: &HandContext, query: &str) -> ToolOutput {
    let normalized = normalize_note(query).to_lowercase();
    if normalized.is_empty() {
        return ToolOutput::err("forget: query is empty");
    }
    // exact normalized match first (avoids substring false positives),
    // falling back to substring when no exact line exists
    let exact_only = memory_files(ctx).iter().any(|(_, path, is_inbox)| {
        let Ok(body) = std::fs::read_to_string(path) else {
            return false;
        };
        body.lines().any(|line| {
            let text = if *is_inbox {
                normalize_note(strip_inbox_prefix(line))
            } else {
                normalize_note(line)
            };
            text.to_lowercase() == normalized
        })
    });
    let mut removed_total = 0usize;
    let mut touched: Vec<&'static str> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for (label, path, is_inbox) in memory_files(ctx) {
        let Ok(body) = std::fs::read_to_string(&path) else {
            continue;
        };
        let mut kept: Vec<&str> = Vec::new();
        let mut removed_here = 0usize;
        for line in body.lines() {
            let text = if is_inbox {
                normalize_note(strip_inbox_prefix(line))
            } else {
                normalize_note(line)
            };
            let lowered = text.to_lowercase();
            let hit = if exact_only {
                lowered == normalized
            } else {
                lowered.contains(&normalized)
            };
            if hit {
                removed_here += 1;
            } else {
                kept.push(line);
            }
        }
        if removed_here == 0 {
            continue;
        }
        let mut next = kept.join("\n");
        if !kept.is_empty() && body.ends_with('\n') {
            next.push('\n');
        }
        match atomic_write(&path, &next) {
            Ok(()) => {
                removed_total += removed_here;
                touched.push(label);
            }
            Err(e) => errors.push(format!("{label}: {e}")),
        }
    }
    if removed_total == 0 {
        if !errors.is_empty() {
            return ToolOutput::err(format!("forget: {}", errors.join("; ")));
        }
        return ToolOutput::ok(format!("no memory lines matched {query:?}"));
    }
    let mut out = format!(
        "forgot {removed_total} memory line(s) from {}",
        touched.join(", ")
    );
    if !errors.is_empty() {
        out.push_str(&format!("; errors: {}", errors.join("; ")));
    }
    ToolOutput::ok(out)
}

impl Hand for RememberHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "remember".to_string(),
            description: "Manage durable memories in MEMORY.md + the staged inbox. \
                action=remember (default): stage a one-line note for the user's review in \
                .ka/memory/inbox.md — nothing is written to MEMORY.md until the user accepts \
                it in /memory. action=recall/search: query project/user MEMORY.md and the \
                inbox. action=forget: remove a matching memory line."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["remember", "recall", "search", "forget"],
                        "description": "remember (default), recall/search, or forget"
                    },
                    "note": { "type": "string", "description": "One-line note in plain imperative form (action=remember)" },
                    "query": { "type": "string", "description": "Search/forget text (action=recall/search/forget)" }
                }
            }),
            clearance: Clearance::Write,
            read_only: false,
        }
    }

    fn clearance_for(&self, args: &Value) -> Clearance {
        match args.get("action").and_then(Value::as_str) {
            Some("recall") | Some("search") => Clearance::Read,
            _ => Clearance::Write,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("remember");
            let query = args
                .get("query")
                .and_then(Value::as_str)
                .or_else(|| args.get("note").and_then(Value::as_str))
                .unwrap_or("");
            match action {
                "remember" => {
                    let Some(note) = args.get("note").and_then(Value::as_str) else {
                        return ToolOutput::err("remember: missing required 'note'");
                    };
                    remember(ctx, &inbox_path(&ctx.cwd), note)
                }
                "recall" | "search" => recall(ctx, query),
                "forget" => forget(ctx, query),
                other => ToolOutput::err(format!(
                    "remember: unknown action {other:?} (expected remember, recall, search, or forget)"
                )),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::hands::{Ledger, Spill};

    fn ctx_for(dir: &std::path::Path) -> HandContext {
        HandContext {
            extra_dirs: Vec::new(),
            cwd: dir.to_path_buf(),
            ledger: Arc::new(parking_lot::Mutex::new(Ledger::default())),
            spill: Arc::new(Spill::new()),
            snapshots: Arc::new(parking_lot::Mutex::new(
                crate::hands::snapshots::Snapshots::inert(),
            )),
            jobs: Arc::new(crate::hands::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        }
    }

    #[tokio::test]
    async fn stages_once_and_dedupes() {
        let dir = std::env::temp_dir().join(format!("ka-mem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ctx_for(&dir);
        let out = RememberHand
            .execute(&json!({"note": "prefer parking_lot locks"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        let inbox = std::fs::read_to_string(dir.join(".ka/memory/inbox.md")).unwrap();
        assert!(inbox.contains("prefer parking_lot locks"), "{inbox}");
        assert!(inbox.starts_with("- ["), "stamped: {inbox}");
        // restaging the same note is a no-op
        let out = RememberHand
            .execute(&json!({"note": "prefer parking_lot locks"}), &ctx)
            .await;
        assert!(out.content.contains("already staged"), "{}", out.content);
        // a substring/suffix note is NOT a duplicate
        let out = RememberHand.execute(&json!({"note": "locks"}), &ctx).await;
        assert!(!out.content.contains("already staged"), "{}", out.content);
        let inbox2 = std::fs::read_to_string(dir.join(".ka/memory/inbox.md")).unwrap();
        assert_eq!(inbox2.lines().count(), 2, "{inbox2}");
        // whitespace-only notes are refused
        let out = RememberHand.execute(&json!({"note": "   "}), &ctx).await;
        assert!(out.is_error);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn recall_search_and_forget_cover_memory_and_inbox() {
        let dir = std::env::temp_dir().join(format!("ka-mem-recall-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("MEMORY.md"), "# Memory\nuse boring code\n").unwrap();
        let ctx = ctx_for(&dir);
        RememberHand
            .execute(&json!({"note": "prefer parking_lot locks"}), &ctx)
            .await;
        let out = RememberHand
            .execute(&json!({"action": "recall", "query": "parking_lot"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("inbox"), "{}", out.content);
        assert!(
            out.content.contains("prefer parking_lot locks"),
            "{}",
            out.content
        );
        assert_eq!(
            RememberHand.clearance_for(&json!({"action": "recall", "query": "x"})),
            Clearance::Read
        );
        let out = RememberHand
            .execute(&json!({"action": "search", "query": "boring"}), &ctx)
            .await;
        assert!(out.content.contains("use boring code"), "{}", out.content);
        let out = RememberHand
            .execute(
                &json!({"action": "forget", "query": "prefer parking_lot locks"}),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("forgot 1"), "{}", out.content);
        let inbox = std::fs::read_to_string(dir.join(".ka/memory/inbox.md")).unwrap();
        assert!(!inbox.contains("parking_lot"), "{inbox}");
        let mem = std::fs::read_to_string(dir.join("MEMORY.md")).unwrap();
        assert!(
            mem.contains("use boring code"),
            "unrelated line stays: {mem}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
