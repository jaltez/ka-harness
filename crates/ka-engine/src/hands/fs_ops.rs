//! Dedicated filesystem mutation hands: `delete_file` and `move_file`.
//! Both are Write-tier, protected-path guarded, journaled through the
//! `/undo` snapshot store, and (when a language server is attached)
//! `move_file` notifies `workspace/willRenameFiles` / `didRenameFiles`.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};
use crate::lsp::{self, LspManager};

fn rel(ctx: &HandContext, path: &std::path::Path) -> String {
    match path.strip_prefix(&ctx.cwd) {
        Ok(r) => r.to_string_lossy().replace('\\', "/"),
        Err(_) => path.display().to_string(),
    }
}

/// The `delete_file` hand.
pub struct DeleteFileHand;

impl Hand for DeleteFileHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "delete_file".to_string(),
            description: "Delete one file. Protected paths are refused, the deletion is \
                snapshotted so /undo restores it, and a directory is never removed."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "File to delete" }
                },
                "required": ["path"]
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
            let Some(raw) = args.get("path").and_then(Value::as_str) else {
                return ToolOutput::err("delete_file: missing required 'path'");
            };
            if let Some(why) = super::protected::reason(&ctx.cwd, raw) {
                return ToolOutput::err(format!("delete_file refused: {raw} is protected ({why})"));
            }
            let path = super::protected::normalize(&super::read::resolve(ctx, raw));
            if !path.exists() {
                return ToolOutput::err(format!("delete_file: no file {}", rel(ctx, &path)));
            }
            if !path.is_file() {
                return ToolOutput::err(format!(
                    "delete_file: {} is not a regular file (directories are never removed)",
                    rel(ctx, &path)
                ));
            }
            {
                let ledger = ctx.ledger.lock();
                if ledger.is_tracked(&path) {
                    if let Err(e) = ledger.verify(&path) {
                        return ToolOutput::err(format!("delete_file refused: {e}"));
                    }
                }
            }
            if let Err(e) = ctx.snapshots.lock().snapshot(&path) {
                return ToolOutput::err(format!(
                    "delete_file: snapshot before delete failed ({e}); refusing to mutate"
                ));
            }
            if let Err(e) = std::fs::remove_file(&path) {
                return ToolOutput::err(format!("delete_file {}: {e}", rel(ctx, &path)));
            }
            ctx.ledger.lock().drop_path(&path);
            ToolOutput::ok(format!("deleted {}", rel(ctx, &path)))
        })
    }
}

/// The `move_file` hand.
pub struct MoveFileHand {
    lsp: Option<Arc<LspManager>>,
}

impl MoveFileHand {
    /// Without an attached language-server manager.
    pub fn new() -> Self {
        Self { lsp: None }
    }

    /// With the session's language-server manager (notifies file-rename
    /// hooks when a server is ready).
    pub fn with_lsp(lsp: Arc<LspManager>) -> Self {
        Self { lsp: Some(lsp) }
    }
}

impl Default for MoveFileHand {
    fn default() -> Self {
        Self::new()
    }
}

impl Hand for MoveFileHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "move_file".to_string(),
            description: "Move or rename one file. Protected paths on both endpoints are \
                refused, the move is snapshotted so /undo restores it, and the target must not \
                exist. When a language server is active, workspace/willRenameFiles and \
                didRenameFiles are sent."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "from": { "type": "string", "description": "Existing file path" },
                    "to": { "type": "string", "description": "New file path (must not exist)" }
                },
                "required": ["from", "to"]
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
            let (Some(from_raw), Some(to_raw)) = (
                args.get("from").and_then(Value::as_str),
                args.get("to").and_then(Value::as_str),
            ) else {
                return ToolOutput::err("move_file: need 'from' and 'to'");
            };
            for (label, raw) in [("from", from_raw), ("to", to_raw)] {
                if let Some(why) = super::protected::reason(&ctx.cwd, raw) {
                    return ToolOutput::err(format!(
                        "move_file refused: {label} {raw} is protected ({why})"
                    ));
                }
            }
            let from = super::protected::normalize(&super::read::resolve(ctx, from_raw));
            let to = super::protected::normalize(&super::read::resolve(ctx, to_raw));
            if !from.is_file() {
                return ToolOutput::err(format!("move_file: no file {}", rel(ctx, &from)));
            }
            if to.exists() {
                return ToolOutput::err(format!(
                    "move_file: {} already exists; refusing to overwrite",
                    rel(ctx, &to)
                ));
            }
            {
                let ledger = ctx.ledger.lock();
                if ledger.is_tracked(&from) {
                    if let Err(e) = ledger.verify(&from) {
                        return ToolOutput::err(format!("move_file refused: {e}"));
                    }
                }
            }
            let old_uri = lsp::uri_for(&from);
            let new_uri = lsp::uri_for(&to);
            let params = json!({
                "files": [{ "oldUri": old_uri, "newUri": new_uri }]
            });
            if let Some(mgr) = &self.lsp {
                for lang in mgr.configured_languages() {
                    if !mgr.is_ready(&lang) {
                        continue;
                    }
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_secs(2),
                        mgr.request(&lang, "workspace/willRenameFiles", params.clone()),
                    )
                    .await;
                }
            }
            if let Err(e) = ctx.snapshots.lock().snapshot(&from) {
                return ToolOutput::err(format!(
                    "move_file: snapshot before move failed ({e}); refusing to mutate"
                ));
            }
            if let Err(e) = ctx.snapshots.lock().snapshot(&to) {
                return ToolOutput::err(format!(
                    "move_file: snapshot of destination failed ({e}); refusing to mutate"
                ));
            }
            if let Some(parent) = to.parent() {
                if !parent.exists() {
                    if let Err(e) = std::fs::create_dir_all(parent) {
                        return ToolOutput::err(format!("move_file: {e}"));
                    }
                }
            }
            if let Err(e) = std::fs::rename(&from, &to) {
                return ToolOutput::err(format!("move_file: {e}"));
            }
            {
                let mut ledger = ctx.ledger.lock();
                ledger.drop_path(&from);
                if let Ok(meta) = std::fs::metadata(&to) {
                    ledger.mint(&to, &meta);
                }
            }
            if let Some(mgr) = &self.lsp {
                mgr.close_document(&from).await;
                for lang in mgr.configured_languages() {
                    let _ = mgr
                        .notify(&lang, "workspace/didRenameFiles", params.clone())
                        .await;
                }
            }
            ToolOutput::ok(format!("moved {} → {}", rel(ctx, &from), rel(ctx, &to)))
        })
    }
}

/// Convenience for direct callers that need the resolved target path.
#[allow(dead_code)]
fn resolve_path(ctx: &HandContext, raw: &str) -> PathBuf {
    super::protected::normalize(&super::read::resolve(ctx, raw))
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

    struct DataDirGuard;
    impl Drop for DataDirGuard {
        fn drop(&mut self) {
            ka_strand::set_data_dir_override(None);
        }
    }

    #[tokio::test]
    async fn delete_file_removes_and_protects() {
        let dir = std::env::temp_dir().join(format!("ka-fsops-del-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("bye.txt");
        std::fs::write(&f, "data").unwrap();
        let ctx = ctx_for(&dir);
        ctx.ledger.lock().mint(&f, &std::fs::metadata(&f).unwrap());
        let out = DeleteFileHand
            .execute(&json!({"path": "bye.txt"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(!f.exists());
        assert!(!ctx.ledger.lock().is_tracked(&f));

        let protected = DeleteFileHand
            .execute(&json!({"path": ".git/config"}), &ctx)
            .await;
        assert!(protected.is_error, "{}", protected.content);
        assert!(
            protected.content.contains("protected"),
            "{}",
            protected.content
        );
        let missing = DeleteFileHand
            .execute(&json!({"path": "nope.txt"}), &ctx)
            .await;
        assert!(missing.is_error);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn move_file_renames_refuses_existing_and_protects() {
        let dir = std::env::temp_dir().join(format!("ka-fsops-move-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let from = dir.join("from.txt");
        let to = dir.join("sub/to.txt");
        std::fs::write(&from, "payload").unwrap();
        let ctx = ctx_for(&dir);
        let out = MoveFileHand::new()
            .execute(&json!({"from": "from.txt", "to": "sub/to.txt"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(!from.exists());
        assert_eq!(std::fs::read_to_string(&to).unwrap(), "payload");
        assert!(ctx.ledger.lock().is_tracked(&to));

        std::fs::write(&from, "second").unwrap();
        std::fs::write(dir.join("exists.txt"), "x").unwrap();
        let refused = MoveFileHand::new()
            .execute(&json!({"from": "from.txt", "to": "exists.txt"}), &ctx)
            .await;
        assert!(refused.is_error, "{}", refused.content);
        assert!(
            refused.content.contains("already exists"),
            "{}",
            refused.content
        );
        let protected = MoveFileHand::new()
            .execute(
                &json!({"from": "from.txt", "to": ".git/hooks/pre-commit"}),
                &ctx,
            )
            .await;
        assert!(protected.is_error, "{}", protected.content);
        assert!(
            protected.content.contains("protected"),
            "{}",
            protected.content
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn delete_and_move_snapshot_for_undo() {
        let base = std::env::temp_dir().join(format!("ka-fsops-snap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("work");
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = DataDirGuard;
        ka_strand::set_data_dir_override(Some(base.join("data")));
        let mut snaps = crate::hands::snapshots::Snapshots::open(&dir);
        snaps.set_strand("s1");
        let snaps = Arc::new(parking_lot::Mutex::new(snaps));
        let ctx = HandContext {
            snapshots: snaps.clone(),
            ..ctx_for(&dir)
        };

        let f = dir.join("victim.txt");
        std::fs::write(&f, "original").unwrap();
        let out = DeleteFileHand
            .execute(&json!({"path": "victim.txt"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(!f.exists());
        assert!(!snaps.lock().entries().is_empty());
        let entry = snaps.lock().undo().unwrap();
        assert!(entry.is_some());
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "original");

        let moved = dir.join("m.txt");
        std::fs::write(&moved, "move-me").unwrap();
        let out = MoveFileHand::new()
            .execute(&json!({"from": "m.txt", "to": "m2.txt"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(!moved.exists());
        assert_eq!(
            std::fs::read_to_string(dir.join("m2.txt")).unwrap(),
            "move-me"
        );
        assert!(snaps.lock().undo().unwrap().is_some());
        assert!(!dir.join("m2.txt").exists());
        assert!(snaps.lock().undo().unwrap().is_some());
        assert_eq!(std::fs::read_to_string(&moved).unwrap(), "move-me");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn move_file_notifies_lsp_will_and_did_rename() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("ka-fsops-lsp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("lsp.log");
        let fake = dir.join("fake.py");
        let body = format!(
            r#"import sys, json
log = open({log:?}, "a")
def send(o):
    b = json.dumps(o).encode()
    sys.stdout.buffer.write(("Content-Length: %d\r\n\r\n" % len(b)).encode() + b)
    sys.stdout.buffer.flush()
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
    if method:
        log.write(method + "\n")
        log.flush()
    if method == "initialize":
        send({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"capabilities": {{}}}}}})
    elif method == "shutdown":
        send({{"jsonrpc": "2.0", "id": msg["id"], "result": None}})
    elif method == "workspace/willRenameFiles":
        send({{"jsonrpc": "2.0", "id": msg["id"], "result": {{"changes": {{}}}}}})
    elif msg.get("id") is not None:
        send({{"jsonrpc": "2.0", "id": msg["id"], "result": None}})
"#,
            log = log.display().to_string()
        );
        std::fs::write(&fake, body).unwrap();
        let mut perms = std::fs::metadata(&fake).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&fake, perms).unwrap();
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
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while !mgr.is_ready("rust") && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(mgr.is_ready("rust"), "fake LSP ready");
        std::fs::write(dir.join("a.rs"), "fn a() {}\n").unwrap();
        let ctx = ctx_for(&dir);
        let out = MoveFileHand::with_lsp(mgr.clone())
            .execute(&json!({"from": "a.rs", "to": "b.rs"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(dir.join("b.rs").exists());
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        let mut seen = String::new();
        while tokio::time::Instant::now() < deadline {
            seen = std::fs::read_to_string(&log).unwrap_or_default();
            if seen.contains("workspace/willRenameFiles")
                && seen.contains("workspace/didRenameFiles")
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(seen.contains("workspace/willRenameFiles"), "{seen}");
        assert!(seen.contains("workspace/didRenameFiles"), "{seen}");
        mgr.close().await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
