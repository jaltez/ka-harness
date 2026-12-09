//! The `context` hand: append-only model-driven working-memory editing.
//!
//! When `[context] model_edit = true` (default in the `minimal` posture),
//! the model can inspect its own conversation context (`inspect`), drop
//! stale turns or tool outputs (`drop`), or replace verbose results with
//! concise summaries (`replace`).
//!
//! Safety invariants:
//! - Read-only clearance: never touches the filesystem or spawns processes.
//! - Pair preservation: dropping an `assistant` message with tool calls
//!   automatically includes its paired `tool` message (and vice versa), so
//!   the wire never sees an orphaned `tool_use` / `tool_result`.
//! - Append-only persistence: the engine translates committed edits to
//!   persisted history into `ka_strand::Record::ContextEdit` records,
//!   leaving the underlying JSONL strand immutable and replayable.
//! - Automatic rollback: if the provider rejects the edited history on the
//!   very next request, the voice restores the pre-edit snapshot and feeds
//!   the error back to the model.

use std::collections::BTreeSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};

/// One message entry exposed to the model by `context(action="inspect")`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextEntryView {
    /// Zero-based index into the voice's history snapshot.
    pub index: usize,
    /// `"user"` | `"assistant"` | `"tool"`.
    pub role: &'static str,
    /// Rough token estimate for this entry.
    pub tokens: u64,
    /// True when this is an `assistant` message carrying tool calls.
    pub has_calls: bool,
    /// True when this is a `tool` message carrying tool results.
    pub has_results: bool,
    /// Short single-line summary (role detail + truncated preview).
    pub summary: String,
}

/// A validated edit queued by `ContextHand` for the voice to apply at the
/// end of the current tool step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextOp {
    /// Drop these sorted, unique, pair-complete history indices.
    Drop(Vec<usize>),
    /// Replace message `index`'s content (or tool results' content for a
    /// `tool` message) with a concise summary.
    Replace {
        /// History index to rewrite.
        index: usize,
        /// Replacement text.
        replacement: String,
    },
}

/// Shared state between `Voice` (publishes snapshot before each step,
/// drains queued ops after the step) and `ContextHand`.
#[derive(Debug, Default)]
pub struct ContextState {
    /// Editable entries snapshot (excludes the current step's in-flight
    /// assistant call message so the model cannot amputate the active call).
    pub entries: Vec<ContextEntryView>,
    /// Validated edits queued during the current step.
    pub pending: Vec<ContextOp>,
}

/// Shared handle held by `Voice` (via `Tables`) and `ContextHand`.
pub type ContextSlot = Arc<Mutex<ContextState>>;

/// The model-facing `context` hand.
pub struct ContextHand {
    slot: ContextSlot,
}

impl ContextHand {
    /// Construct backed by the session's shared [`ContextSlot`].
    pub fn new(slot: ContextSlot) -> Self {
        Self { slot }
    }
}

impl Hand for ContextHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "context".to_string(),
            description: "Inspect, shorten, or drop stale messages from your own conversation \
                context to save tokens and stay focused. Tool call/result pairs are kept intact \
                automatically."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["inspect", "drop", "replace"],
                        "description": "inspect: list messages with token sizes; drop: remove stale indices or start..=end range; replace: replace one message with a concise summary"
                    },
                    "indices": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "description": "Message indices to drop (action=drop)"
                    },
                    "start": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Inclusive start index of a range to drop (action=drop)"
                    },
                    "end": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Inclusive end index of a range to drop (action=drop)"
                    },
                    "index": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Message index to replace (action=replace)"
                    },
                    "replacement": {
                        "type": "string",
                        "description": "Concise summary replacing the message content (action=replace)"
                    }
                },
                "required": ["action"]
            }),
            clearance: Clearance::Read,
            read_only: true,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        _ctx: &'a HandContext,
    ) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            let Some(action) = args.get("action").and_then(Value::as_str) else {
                return ToolOutput::err(
                    "context: missing required 'action' (inspect|drop|replace)",
                );
            };
            let mut state = self.slot.lock();
            match action {
                "inspect" => ToolOutput::ok(render_inspect(&state.entries)),
                "drop" => exec_drop(&mut state, args),
                "replace" => exec_replace(&mut state, args),
                other => ToolOutput::err(format!(
                    "context: unknown action {other:?} (expected inspect|drop|replace)"
                )),
            }
        })
    }
}

fn render_inspect(entries: &[ContextEntryView]) -> String {
    if entries.is_empty() {
        return "context: no prior messages to edit yet".to_string();
    }
    let total: u64 = entries.iter().map(|e| e.tokens).sum();
    let mut out = format!(
        "Context entries ({} messages, ~{} tokens):\n",
        entries.len(),
        total
    );
    for e in entries {
        out.push_str(&format!(
            "#{:<3} [{:<9}] ~{:>6} tok  {}\n",
            e.index, e.role, e.tokens, e.summary
        ));
    }
    out
}

fn exec_drop(state: &mut ContextState, args: &Value) -> ToolOutput {
    let n = state.entries.len();
    if n == 0 {
        return ToolOutput::err("context drop: no prior messages available to drop");
    }
    let mut wanted: BTreeSet<usize> = BTreeSet::new();
    if let Some(arr) = args.get("indices").and_then(Value::as_array) {
        for v in arr {
            let Some(i) = v.as_u64().map(|u| u as usize) else {
                return ToolOutput::err(
                    "context drop: 'indices' entries must be non-negative integers",
                );
            };
            if i >= n {
                return ToolOutput::err(format!(
                    "context drop: index {i} out of range (valid: 0..{})",
                    n.saturating_sub(1)
                ));
            }
            wanted.insert(i);
        }
    }
    match (
        args.get("start").and_then(Value::as_u64),
        args.get("end").and_then(Value::as_u64),
    ) {
        (Some(s), Some(e)) => {
            let (s, e) = (s as usize, e as usize);
            if s > e || e >= n {
                return ToolOutput::err(format!(
                    "context drop: invalid range {s}..={e} (valid: 0..{})",
                    n.saturating_sub(1)
                ));
            }
            for i in s..=e {
                wanted.insert(i);
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            return ToolOutput::err("context drop: specify both 'start' and 'end' for a range");
        }
        (None, None) => {}
    }
    if wanted.is_empty() {
        return ToolOutput::err("context drop: pass 'indices' or 'start'+'end'");
    }

    // Expand to preserve assistant(calls) <-> tool(results) adjacency pairs.
    let mut expanded = wanted.clone();
    for &i in &wanted {
        if state.entries[i].has_calls && i + 1 < n && state.entries[i + 1].has_results {
            expanded.insert(i + 1);
        }
        if state.entries[i].has_results && i > 0 && state.entries[i - 1].has_calls {
            expanded.insert(i - 1);
        }
    }
    if expanded.len() >= n {
        return ToolOutput::err(
            "context drop: cannot drop every message; keep at least one message in context",
        );
    }

    let indices: Vec<usize> = expanded.into_iter().collect();
    let freed: u64 = indices.iter().map(|&i| state.entries[i].tokens).sum();
    let label: Vec<String> = indices.iter().map(|i| format!("#{i}")).collect();
    state.pending.push(ContextOp::Drop(indices));
    ToolOutput::ok(format!(
        "scheduled drop of {} (~{freed} tokens freed after this step)",
        label.join(", ")
    ))
}

fn exec_replace(state: &mut ContextState, args: &Value) -> ToolOutput {
    let n = state.entries.len();
    let Some(index) = args
        .get("index")
        .and_then(Value::as_u64)
        .map(|u| u as usize)
    else {
        return ToolOutput::err("context replace: missing required 'index'");
    };
    if index >= n {
        return ToolOutput::err(format!(
            "context replace: index {index} out of range (valid: 0..{})",
            n.saturating_sub(1)
        ));
    }
    let Some(replacement) = args.get("replacement").and_then(Value::as_str) else {
        return ToolOutput::err("context replace: missing required 'replacement'");
    };
    if replacement.trim().is_empty() {
        return ToolOutput::err("context replace: 'replacement' must not be empty");
    }
    let before = state.entries[index].tokens;
    let after = (replacement.chars().count() as u64 / 4).max(1);
    state.pending.push(ContextOp::Replace {
        index,
        replacement: replacement.to_string(),
    });
    ToolOutput::ok(format!(
        "scheduled replace of #{index} (~{before} → ~{after} tokens after this step)"
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn sample_entries() -> Vec<ContextEntryView> {
        vec![
            ContextEntryView {
                index: 0,
                role: "user",
                tokens: 50,
                has_calls: false,
                has_results: false,
                summary: "Fix the parser".into(),
            },
            ContextEntryView {
                index: 1,
                role: "assistant",
                tokens: 80,
                has_calls: true,
                has_results: false,
                summary: "(calls: read) Let me check...".into(),
            },
            ContextEntryView {
                index: 2,
                role: "tool",
                tokens: 9_000,
                has_calls: false,
                has_results: true,
                summary: "(1 result) huge file output...".into(),
            },
        ]
    }

    #[test]
    fn drop_expands_tool_call_pair_automatically() {
        let mut state = ContextState {
            entries: sample_entries(),
            pending: Vec::new(),
        };
        let out = exec_drop(&mut state, &json!({"indices": [2]}));
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(state.pending, vec![ContextOp::Drop(vec![1, 2])]);
        assert!(out.content.contains("#1, #2"));
    }

    #[test]
    fn drop_refuses_emptying_whole_context() {
        let mut state = ContextState {
            entries: sample_entries(),
            pending: Vec::new(),
        };
        let out = exec_drop(&mut state, &json!({"start": 0, "end": 2}));
        assert!(out.is_error);
        assert!(state.pending.is_empty());
    }

    #[test]
    fn replace_validates_and_queues_op() {
        let mut state = ContextState {
            entries: sample_entries(),
            pending: Vec::new(),
        };
        let out = exec_replace(
            &mut state,
            &json!({"index": 2, "replacement": "Read parser.rs (lines 1-400): found bug at line 88."}),
        );
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(
            state.pending,
            vec![ContextOp::Replace {
                index: 2,
                replacement: "Read parser.rs (lines 1-400): found bug at line 88.".into(),
            }]
        );
    }

    #[test]
    fn inspect_lists_entries_and_totals() {
        let text = render_inspect(&sample_entries());
        assert!(text.contains("3 messages, ~9130 tokens"));
        assert!(text.contains("#2"));
        assert!(text.contains("huge file output"));
    }
}
