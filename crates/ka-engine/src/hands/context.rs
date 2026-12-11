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
//! - User words stay the user's: `replace` never rewrites a `user`
//!   message, and the live prompt / operator steers (rows not yet
//!   persisted) cannot be dropped — the strand would have no original
//!   to keep.
//! - Append-only persistence: the engine translates committed edits to
//!   persisted history into `ka_strand::Record::ContextEdit` records,
//!   leaving the underlying JSONL strand immutable and replayable.
//! - Automatic rollback: if the provider rejects the edited history on the
//!   very next request, the voice restores the pre-edit state and tells
//!   the model — on the wire only, never in the strand — that the edit
//!   did not take effect.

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
    /// Rows in `entries[..persisted_len]` are already in the strand; an
    /// unpersisted `user` row is the live prompt or an operator steer.
    pub persisted_len: usize,
    /// Prompt-cache watermark: highest history index covered by the active
    /// provider KV cache prefix (`None` when uncached or unknown). Editing
    /// any index `<= cached_through` invalidates the cached prefix.
    pub cached_through: Option<usize>,
    /// Approximate tokens currently cached in the provider prefix.
    pub cached_tokens: u64,
    /// Optional model input price ($ per million tokens) for estimating
    /// cache-bust re-prefill cost in `inspect` / `drop` / `replace`.
    pub input_price_per_m: Option<f64>,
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
                        "description": "inspect: list messages with token sizes; drop: remove stale indices or start..=end range; replace: replace one assistant or tool message with a concise summary (never a user message)"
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
                    "cache_safe": {
                        "type": "boolean",
                        "description": "When true (action=drop), automatically skip indices inside the cached prefix so the provider KV cache stays hot"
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
                "inspect" => ToolOutput::ok(render_inspect(&state)),
                "drop" => exec_drop(&mut state, args),
                "replace" => exec_replace(&mut state, args),
                other => ToolOutput::err(format!(
                    "context: unknown action {other:?} (expected inspect|drop|replace)"
                )),
            }
        })
    }
}

/// Rows `inspect` lists at most. Past the cap only the biggest entries
/// are shown: the tool exists to save tokens, and the small rows are not
/// where the tokens are.
const INSPECT_MAX_ROWS: usize = 64;

fn render_inspect(state: &ContextState) -> String {
    let entries = &state.entries;
    if entries.is_empty() {
        return "context: no prior messages to edit yet".to_string();
    }
    let total: u64 = entries.iter().map(|e| e.tokens).sum();
    let mut out = format!(
        "Context entries ({} messages, ~{} tokens):\n",
        entries.len(),
        total
    );
    if let Some(pin) = state.cached_through {
        let cost_note = state
            .input_price_per_m
            .filter(|&p| p > 0.0 && state.cached_tokens > 0)
            .map(|p| {
                format!(
                    " (~${:.3} re-prefill)",
                    (state.cached_tokens as f64) * p / 1_000_000.0
                )
            })
            .unwrap_or_default();
        out.push_str(&format!(
            "Cache firewall: prefix cached through #{pin} (~{} tok){cost_note} — \
             [C]=cached [.] =uncached; editing <=#{pin} busts KV cache (pass cache_safe:true on drop to preserve)\n",
            state.cached_tokens
        ));
    }
    let shown: Vec<&ContextEntryView> = if entries.len() <= INSPECT_MAX_ROWS {
        entries.iter().collect()
    } else {
        let mut ranked: Vec<&ContextEntryView> = entries.iter().collect();
        ranked.sort_by_key(|e| std::cmp::Reverse(e.tokens));
        ranked.truncate(INSPECT_MAX_ROWS);
        let hidden_tokens: u64 = total - ranked.iter().map(|e| e.tokens).sum::<u64>();
        out.push_str(&format!(
            "(showing the {INSPECT_MAX_ROWS} largest of {} entries; the other {} hold ~{} \
             tokens)\n",
            entries.len(),
            entries.len() - INSPECT_MAX_ROWS,
            hidden_tokens
        ));
        ranked.sort_by_key(|e| e.index);
        ranked
    };
    for e in shown {
        let cache_flag = match state.cached_through {
            Some(pin) if e.index <= pin => "[C] ",
            Some(_) => "[.] ",
            None => "",
        };
        out.push_str(&format!(
            "{cache_flag}#{:<3} [{:<9}] ~{:>6} tok  {}\n",
            e.index, e.role, e.tokens, e.summary
        ));
    }
    out.push_str(
        "(indices are this request's view — re-inspect after any edit, drop or compaction)\n",
    );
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

    if let Some(i) = wanted
        .iter()
        .copied()
        .find(|&i| state.entries[i].role == "user" && i >= state.persisted_len)
    {
        return ToolOutput::err(format!(
            "context drop: #{i} is the live prompt or an operator steer — it cannot be dropped"
        ));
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
    let cache_safe = args
        .get("cache_safe")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut skipped_cached = 0usize;
    if cache_safe {
        if let Some(pin) = state.cached_through {
            let before = expanded.len();
            expanded.retain(|&i| i > pin);
            // Re-check pair integrity on the boundary: never orphan a tool
            // result whose paired assistant call was inside the cached prefix.
            let mut boundary_drop = Vec::new();
            for &i in &expanded {
                if state.entries[i].has_results
                    && i > 0
                    && state.entries[i - 1].has_calls
                    && !expanded.contains(&(i - 1))
                {
                    boundary_drop.push(i);
                }
            }
            for i in boundary_drop {
                expanded.remove(&i);
            }
            skipped_cached = before.saturating_sub(expanded.len());
            if expanded.is_empty() {
                return ToolOutput::ok(format!(
                    "cache_safe: skipped {skipped_cached} cached message(s) (prefix pinned through #{pin}); nothing dropped"
                ));
            }
        }
    }

    if expanded.len() >= n {
        return ToolOutput::err(
            "context drop: cannot drop every message; keep at least one message in context",
        );
    }

    let indices: Vec<usize> = expanded.into_iter().collect();
    let freed: u64 = indices.iter().map(|&i| state.entries[i].tokens).sum();
    let busted_cache = state
        .cached_through
        .filter(|&pin| indices.iter().any(|&i| i <= pin));
    // the tool exists to save tokens: never echo an unbounded index list
    let mut shown = indices
        .iter()
        .take(16)
        .map(|i| format!("#{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    if indices.len() > 16 {
        shown.push_str(&format!(" … and {} more", indices.len() - 16));
    }
    state.pending.push(ContextOp::Drop(indices));
    let mut msg = format!(
        "scheduled drop of {} (~{freed} tokens freed after this step)",
        shown
    );
    if skipped_cached > 0 {
        msg.push_str(&format!(" (cache_safe skipped {skipped_cached} cached)"));
    }
    if let Some(pin) = busted_cache {
        msg.push_str(&format!(
            "\nnote: crossed cached prefix <=#{pin} (~{} cached tokens will re-prefill on next turn)",
            state.cached_tokens
        ));
    }
    ToolOutput::ok(msg)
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

    if state.entries[index].role == "user" {
        return ToolOutput::err(
            "context replace: user messages are never rewritten — drop a stale turn instead",
        );
    }
    let Some(replacement) = args.get("replacement").and_then(Value::as_str) else {
        return ToolOutput::err("context replace: missing required 'replacement'");
    };
    if replacement.trim().is_empty() {
        return ToolOutput::err("context replace: 'replacement' must not be empty");
    }
    let before = state.entries[index].tokens;
    let after = (replacement.chars().count() as u64 / 4).max(1);
    let busted = state.cached_through.filter(|&pin| index <= pin);
    state.pending.push(ContextOp::Replace {
        index,
        replacement: replacement.to_string(),
    });
    let mut msg =
        format!("scheduled replace of #{index} (~{before} → ~{after} tokens after this step)");
    if let Some(pin) = busted {
        msg.push_str(&format!(
            "\nnote: crossed cached prefix <=#{pin} (~{} cached tokens will re-prefill on next turn)",
            state.cached_tokens
        ));
    }
    ToolOutput::ok(msg)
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
            ..Default::default()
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
            ..Default::default()
        };
        let out = exec_drop(&mut state, &json!({"start": 0, "end": 2}));
        assert!(out.is_error);
        assert!(state.pending.is_empty());
    }

    #[test]
    fn replace_validates_and_queues_op() {
        let mut state = ContextState {
            entries: sample_entries(),
            ..Default::default()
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
        let text = render_inspect(&ContextState {
            entries: sample_entries(),
            ..Default::default()
        });
        assert!(text.contains("3 messages, ~9130 tokens"));
        assert!(text.contains("#2"));
        assert!(text.contains("huge file output"));
        assert!(
            text.contains("re-inspect"),
            "stale-index warning rides the view: {text}"
        );
    }

    #[test]
    fn drop_confirmation_is_bounded() {
        // a token-saving tool must not echo an unbounded index list
        let entries: Vec<ContextEntryView> = (0..40)
            .map(|index| ContextEntryView {
                index,
                role: "tool",
                tokens: 1,
                has_calls: false,
                has_results: false,
                summary: String::new(),
            })
            .collect();
        let mut state = ContextState {
            entries,
            ..Default::default()
        };
        let out = exec_drop(&mut state, &json!({"start": 0, "end": 38}));
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("… and 23 more"), "{}", out.content);
        assert!(out.content.len() < 400, "bounded: {}", out.content.len());
    }

    #[test]
    fn replace_never_rewrites_a_user_message() {
        let mut state = ContextState {
            persisted_len: 1,
            ..Default::default()
        };
        state.entries = sample_entries();
        let out = exec_replace(
            &mut state,
            &json!({"index": 0, "replacement": "summarized"}),
        );
        assert!(out.is_error, "user words are not the model's to rewrite");
        assert!(state.pending.is_empty());
    }

    #[test]
    fn drop_spares_the_live_prompt_but_may_drop_a_persisted_user_turn() {
        let mut entries = sample_entries();
        entries.push(ContextEntryView {
            index: 3,
            role: "user",
            tokens: 50,
            has_calls: false,
            has_results: false,
            summary: "the live prompt".into(),
        });
        let mut state = ContextState {
            entries,
            persisted_len: 3,
            ..Default::default()
        };
        let out = exec_drop(&mut state, &json!({"indices": [3]}));
        assert!(out.is_error, "{}", out.content);
        assert!(state.pending.is_empty());
        // a range that sweeps it up is refused too
        let out = exec_drop(&mut state, &json!({"start": 2, "end": 3}));
        assert!(out.is_error, "{}", out.content);
        // the persisted user turn is a stale turn like any other
        let out = exec_drop(&mut state, &json!({"indices": [0]}));
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(state.pending, vec![ContextOp::Drop(vec![0])]);
    }

    #[test]
    fn inspect_lists_the_largest_entries_once_the_history_is_long() {
        let entries: Vec<ContextEntryView> = (0..100)
            .map(|index| ContextEntryView {
                index,
                role: "tool",
                tokens: 100 * index as u64,
                has_calls: false,
                has_results: true,
                summary: format!("row {index}"),
            })
            .collect();
        let state = ContextState {
            entries,
            persisted_len: 100,
            ..Default::default()
        };
        let text = render_inspect(&state);
        let rows = text.lines().filter(|l| l.starts_with('#')).count();
        assert_eq!(rows, INSPECT_MAX_ROWS, "the listing is bounded");
        assert!(
            text.contains("showing the 64 largest of 100 entries"),
            "{text}"
        );
        assert!(text.contains("#99 "), "the biggest row is listed");
        assert!(
            !text.contains("#0 "),
            "the smallest rows are the ones left out"
        );
    }

    #[test]
    fn cache_firewall_inspect_and_cache_safe_drop() {
        let mut state = ContextState {
            entries: sample_entries(),
            persisted_len: 3,
            cached_through: Some(1),
            cached_tokens: 40_000,
            input_price_per_m: Some(3.0),
            pending: Vec::new(),
        };
        let inspected = render_inspect(&state);
        assert!(inspected.contains("Cache firewall: prefix cached through #1"));
        assert!(inspected.contains("$0.120 re-prefill"));
        assert!(inspected.contains("[C] #0"));
        assert!(inspected.contains("[C] #1"));
        assert!(inspected.contains("[.] #2"));

        let out = exec_drop(
            &mut state,
            &json!({"start": 0, "end": 2, "cache_safe": true}),
        );
        assert!(!out.is_error);
        assert!(
            out.content.contains("cache_safe: skipped"),
            "{}",
            out.content
        );
        assert!(state.pending.is_empty());

        let warn = exec_replace(&mut state, &json!({"index": 1, "replacement": "brief"}));
        assert!(!warn.is_error);
        assert!(
            warn.content.contains("crossed cached prefix <=#1"),
            "{}",
            warn.content
        );
    }
}
