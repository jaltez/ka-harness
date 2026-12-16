//! Optional past-session search hand. The engine crate stays free of
//! index/storage concerns: a surface built with full-text indexing (the
//! `ka` binary's `index` feature) injects a [`HistoryIndex`] implementation
//! via [`Tables::with_history_index`](super::Tables::with_history_index) or
//! [`install_global`], and the registry then exposes `history_search`.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, OnceLock};

use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};

/// Maximum hits returned per call.
pub const MAX_HITS: usize = 50;

/// One past-session search hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryHit {
    /// Strand/session id.
    pub session: String,
    /// Message timestamp (RFC 3339 from the strand header era).
    pub ts: String,
    /// `user` or `assistant`.
    pub role: String,
    /// Snippet around the match.
    pub snippet: String,
}

/// A search backend over past strands' message text. Implemented by a
/// surface layer (e.g. `ka-harness` over `ka-index`'s FTS5 database).
pub trait HistoryIndex: Send + Sync {
    /// Search past sessions relevant to `cwd` (the caller's working
    /// directory) for `query`, returning at most `limit` ranked hits.
    fn search(&self, cwd: &Path, query: &str, limit: usize) -> Result<Vec<HistoryHit>, String>;
}

static GLOBAL_INDEX: OnceLock<Arc<dyn HistoryIndex>> = OnceLock::new();

/// Install the process-wide default history index (first install wins).
/// `ka-harness` calls this at startup when built with `--features index`.
pub fn install_global(index: Arc<dyn HistoryIndex>) {
    let _ = GLOBAL_INDEX.set(index);
}

/// The process-wide default index, if one was installed.
pub fn global_index() -> Option<Arc<dyn HistoryIndex>> {
    GLOBAL_INDEX.get().cloned()
}

/// The `history_search` hand: search past sessions for this workspace.
pub struct HistorySearchHand {
    index: Arc<dyn HistoryIndex>,
}

impl HistorySearchHand {
    /// Build over an index backend.
    pub fn new(index: Arc<dyn HistoryIndex>) -> Self {
        Self { index }
    }
}

impl Hand for HistorySearchHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "history_search".to_string(),
            description: "Search past ka sessions in this directory for earlier discussions, \
                decisions, and code snippets (full-text when the index is built). Returns \
                session id, timestamp, role, and a matched snippet per hit."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Text to search for" },
                    "limit": { "type": "integer", "description": "Max results (default 20, max 50)" }
                },
                "required": ["query"]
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
            let Some(query) = args.get("query").and_then(Value::as_str) else {
                return ToolOutput::err("history_search: missing required 'query'");
            };
            if query.trim().is_empty() {
                return ToolOutput::err("history_search: 'query' must not be empty");
            }
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|l| (l as usize).clamp(1, MAX_HITS))
                .unwrap_or(20);
            let index = self.index.clone();
            let cwd = ctx.cwd.clone();
            let query = query.to_string();
            let joined = tokio::task::spawn_blocking(move || index.search(&cwd, &query, limit))
                .await
                .map_err(|e| format!("history_search: task failed: {e}"));
            match joined {
                Err(e) => ToolOutput::err(e),
                Ok(Err(e)) => ToolOutput::err(format!("history_search: {e}")),
                Ok(Ok(hits)) if hits.is_empty() => ToolOutput::ok("no matching past sessions"),
                Ok(Ok(hits)) => {
                    let out = hits
                        .into_iter()
                        .map(|h| format!("{}\t{}\t[{}] {}", h.session, h.ts, h.role, h.snippet))
                        .collect::<Vec<_>>()
                        .join("\n");
                    ToolOutput::ok(out)
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::sync::Arc;

    use super::*;
    use crate::hands::{Ledger, Spill, Tables, pathfinder, registry_with_pathfinder, todo};

    struct FakeIndex;

    impl HistoryIndex for FakeIndex {
        fn search(
            &self,
            _cwd: &Path,
            query: &str,
            limit: usize,
        ) -> Result<Vec<HistoryHit>, String> {
            if query == "broken" {
                return Err("index exploded".to_string());
            }
            Ok(vec![HistoryHit {
                session: "s1".into(),
                ts: "2026-01-01".into(),
                role: "user".into(),
                snippet: format!("{query} snippet"),
            }]
            .into_iter()
            .take(limit)
            .collect())
        }
    }

    fn ctx_for(dir: &Path) -> HandContext {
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
    async fn hand_formats_hits_and_reports_errors() {
        let hand = HistorySearchHand::new(Arc::new(FakeIndex));
        assert_eq!(hand.def().name, "history_search");
        assert_eq!(hand.def().clearance, Clearance::Read);
        let ctx = ctx_for(Path::new("/tmp"));
        let out = hand
            .execute(&serde_json::json!({"query": "spill"}), &ctx)
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, "s1\t2026-01-01\t[user] spill snippet");
        let err = hand
            .execute(&serde_json::json!({"query": "broken"}), &ctx)
            .await;
        assert!(err.is_error, "{}", err.content);
        assert!(err.content.contains("index exploded"), "{}", err.content);
        let missing = hand.execute(&serde_json::json!({}), &ctx).await;
        assert!(missing.is_error);
        let empty = hand
            .execute(&serde_json::json!({"query": "  "}), &ctx)
            .await;
        assert!(empty.is_error);
    }

    #[test]
    fn registry_emits_history_search_only_when_index_injected() {
        let plain = registry_with_pathfinder(
            Arc::new(parking_lot::RwLock::new(
                pathfinder::PathfinderSource::default(),
            )),
            todo::slot(),
            Tables::new(),
        );
        assert!(
            !plain.iter().any(|h| h.def().name == "history_search"),
            "no index => hand hidden"
        );
        let tables = Tables::new().with_history_index(Arc::new(FakeIndex));
        let registry = registry_with_pathfinder(
            Arc::new(parking_lot::RwLock::new(
                pathfinder::PathfinderSource::default(),
            )),
            todo::slot(),
            tables,
        );
        assert!(
            registry.iter().any(|h| h.def().name == "history_search"),
            "injected index => hand registered"
        );
    }
}
