//! Harness-tax auditor: a deterministic, zero-model pass over a
//! strand's records that shows what the harness made the model re-read,
//! and which knobs would shrink it.
//!
//! Every agent re-sends a fixed prefix (system prompt, tool
//! definitions) and the accumulated context on every model call; that
//! re-send is the *harness tax* (Pan et al., *HarnessTax: How Much Does
//! the Harness Matter for Coding Agents?*, arXiv:2612.05657). This
//! module measures it from what a strand already records — no model
//! call, no new record — in that paper's terms: the prompt tokens the
//! model read, split into first-sight content (the user's prompts, the
//! tool output, and the model's own earlier output) against everything
//! billed again.
//!
//! Pure and record-only on purpose: `ka audit` (CLI) and `/tax` (TUI,
//! through the engine) run the one analyzer, so both surfaces always
//! agree on the numbers. What a strand does not carry is not guessed:
//! the prefix itself (system prompt + tool schemas) and child-voice
//! (subagent) usage leave no records of their own — the first shows up
//! only as re-sent tokens, the second only as a call count.

use std::collections::{BTreeMap, HashMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::{Record, Role};

/// Hands that spawn a nested voice or a separately billed helper: a
/// child agent with its own prompt prefix and its own context, or the
/// `code` hand's classifier round.
const SUBAGENT_TOOLS: [&str; 6] = [
    "delegate",
    "team",
    "pathfinder",
    "tan",
    "external_agent",
    "code",
];

/// Tool label for a result whose call id matches no recorded call.
const UNMATCHED_CALL: &str = "(unmatched)";

/// An assistant step under this many chars that issued no tool call
/// counts as a no-action step.
const NO_ACTION_CHARS: usize = 120;

/// Chars per token for the strand-side estimates (tool output, user
/// prompts); usage records carry exact counts for the model side.
const CHARS_PER_TOKEN: u64 = 4;

/// How many tools the bloated-output ranking keeps.
const TOP_BLOATED: usize = 5;

// Recommendation thresholds. A flag fires only past every one of its
// bounds, so a short or clean session reports none.
/// Cache: strictly more turns than this, under a 50% hit rate.
const CACHE_MIN_TURNS: usize = 5;
const CACHE_LOW_HIT_PCT: f64 = 50.0;
/// `bash` output past this many bytes.
const BASH_HEAVY_BYTES: usize = 40 * 1024;
/// At least this many MCP calls.
const MCP_MIN_CALLS: usize = 3;
/// At least this many retry loops.
const LOOPS_MIN: usize = 2;
/// At least this many subagent calls.
const SUBAGENT_MIN_CALLS: usize = 3;
/// No-action steps: at least this many, and at least this share (%, of
/// the assistant steps).
const NO_ACTION_MIN_STEPS: usize = 3;
const NO_ACTION_MIN_PCT: f64 = 25.0;
/// Tool errors: at least this many, and at least this share (%, of the
/// tool calls).
const ERRORS_MIN: usize = 3;
const ERRORS_MIN_PCT: f64 = 20.0;

/// Cache churn: strictly more than this share (%, of the cache tokens)
/// written rather than read, over more turns than [`CACHE_MIN_TURNS`].
const CACHE_CHURN_MAX_PCT: f64 = 50.0;

/// Every metric the audit derives, shared by one strand's report and by
/// the fold over several strands. Counts are plain sums; the `_pct`
/// fields, `top_bloated_tools`, and `recommendations` are functions of
/// the counts (see [`AuditMetrics::finalize`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AuditMetrics {
    /// User prompts the strand records — the unit every other surface
    /// calls a turn (`/rewind`, `ka replay`). A prompt a later rewind
    /// retracted still counts: it was billed.
    pub turns: usize,
    /// Assistant messages: one per model step (tool-call round or reply).
    pub assistant_steps: usize,
    /// Summed over the strand's usage records.
    pub total_cost_usd: f64,
    /// Prompt tokens read uncached (full price). Every wire reports
    /// `input` cache-exclusive, so the three prompt fields never
    /// overlap.
    pub total_input_tokens: u64,
    /// Tokens the model generated (text, reasoning, call arguments).
    pub total_output_tokens: u64,
    /// Prompt tokens served from the provider cache.
    pub total_cache_read: u64,
    /// Prompt tokens written into the provider cache.
    pub total_cache_write: u64,
    /// [`AuditMetrics::total_cache_read`] as a share (0–100) of
    /// [`AuditMetrics::prompt_tokens`]; 0 with no usage records.
    pub cache_hit_pct: f64,
    /// Recorded tool calls.
    pub tool_calls_total: usize,
    /// Tool results that reported an error.
    pub tool_errors: usize,
    /// Calls per tool name.
    pub tool_calls_by_name: BTreeMap<String, usize>,
    /// Errored results per tool name.
    pub tool_errors_by_name: BTreeMap<String, usize>,
    /// UTF-8 bytes of tool result text the model read.
    pub tool_output_bytes: usize,
    /// [`AuditMetrics::tool_output_bytes`] per tool name (tools that
    /// produced text only) — what the ranking and the fold read.
    pub tool_output_bytes_by_name: BTreeMap<String, usize>,
    /// Tool result text in tokens (chars / 4).
    pub est_tool_output_tokens: u64,
    /// The [`TOP_BLOATED`] tools by output bytes, largest first (ties
    /// by name).
    pub top_bloated_tools: Vec<(String, usize)>,
    /// Assistant steps with no tool call and under
    /// [`NO_ACTION_CHARS`] of text.
    pub no_action_steps: usize,
    /// Runs of back-to-back calls that repeat their predecessor — the
    /// same tool with the same arguments, or a second error in a row.
    /// A run counts once however long it is.
    pub retry_loops: usize,
    /// Digest (compaction) records.
    pub digest_count: usize,
    /// Calls to a [`SUBAGENT_TOOLS`] hand.
    pub subagent_calls: usize,
    /// Auxiliary model calls the harness made on its own (titles,
    /// digests, recaps, classifiers, commit subjects…), summed from the
    /// `x.ka.aux_call` records. Additive on the wire.
    #[serde(default)]
    pub aux_calls: usize,
    /// USD spent by those auxiliary calls (the usage records above are
    /// primary turns only).
    #[serde(default)]
    pub aux_cost_usd: f64,
    /// Uncached input tokens of the auxiliary calls.
    #[serde(default)]
    pub aux_input_tokens: u64,
    /// Output tokens of the auxiliary calls.
    #[serde(default)]
    pub aux_output_tokens: u64,
    /// Prompt-cache read tokens of the auxiliary calls.
    #[serde(default)]
    pub aux_cache_read: u64,
    /// Tool-argument repairs the harness applied (`x.ka.tool_repair`):
    /// a malformed call the model had to make again.
    #[serde(default)]
    pub tool_repairs: usize,
    /// Post-edit verification runs recorded (`x.ka.verify_run`).
    #[serde(default)]
    pub verify_runs: usize,
    /// Of those, the ones that failed.
    #[serde(default)]
    pub verify_failures: usize,
    /// Tool calls a crash or an abort cut off, resolved by recovery
    /// (`x.ka.tool_intent` phase `aborted`).
    #[serde(default)]
    pub tool_intents_aborted: usize,
    /// Tool calls whose `started` intent never closed — the session
    /// died while they ran.
    #[serde(default)]
    pub tool_intents_crashed: usize,
    /// User prompt text in tokens (chars / 4).
    pub est_user_tokens: u64,
    /// Estimated share (0–100) of the prompt tokens that were NOT
    /// first-sight content — the fixed prefix and the accumulated
    /// context, billed again on every step:
    /// `prompt − (user + tool output + model output)`, clamped at 0
    /// (the text sizes are chars/4 estimates and can overrun). 0 with
    /// no usage records.
    pub est_scaffold_tax_pct: f64,
    /// [`AuditMetrics::total_cache_write`] as a share (0–100) of the
    /// cache tokens; the rest was read back. High churn means the
    /// prompt cache is rewritten faster than it pays off. 0 with no
    /// cache traffic. Additive on the wire.
    #[serde(default)]
    pub cache_churn_pct: f64,
    /// Data-driven flags, each naming the knobs that address it. Empty
    /// when nothing crossed a threshold.
    pub recommendations: Vec<String>,
}

/// One strand's audit.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    /// The strand's header id (or the label the caller supplied).
    pub strand_id: String,
    /// The breakdown. Flattened on the wire: the JSON object carries
    /// the metrics beside `strand_id`.
    #[serde(flatten)]
    pub metrics: AuditMetrics,
}

/// Several strands audited as one (see [`aggregate`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AuditAggregate {
    /// How many strands were folded in.
    pub strands: usize,
    /// Their totals, with the shares, ranking, and flags recomputed
    /// over the sums. Flattened on the wire like
    /// [`AuditReport::metrics`].
    #[serde(flatten)]
    pub metrics: AuditMetrics,
}

/// One recorded tool call, paired with the result that answered it.
struct Slot<'a> {
    tool: &'a str,
    args: Option<&'a serde_json::Value>,
    is_error: bool,
    bytes: usize,
}

impl AuditMetrics {
    /// Every prompt token the model read: uncached input plus both
    /// cache legs.
    pub fn prompt_tokens(&self) -> u64 {
        self.total_input_tokens
            .saturating_add(self.total_cache_read)
            .saturating_add(self.total_cache_write)
    }

    /// First-sight content: what had to enter the context once — the
    /// user's prompts, the tool output, and the model's own output
    /// (which re-enters the next prompt as earlier responses).
    fn first_sight_tokens(&self) -> u64 {
        self.est_user_tokens
            .saturating_add(self.est_tool_output_tokens)
            .saturating_add(self.total_output_tokens)
    }

    /// MCP calls, and the distinct MCP tools behind them.
    fn mcp(&self) -> (usize, usize) {
        let mut calls = 0;
        let mut tools = 0;
        for (name, count) in &self.tool_calls_by_name {
            if is_mcp_tool(name) {
                calls += count;
                tools += 1;
            }
        }
        (calls, tools)
    }

    fn calls_of(&self, tool: &str) -> usize {
        self.tool_calls_by_name.get(tool).copied().unwrap_or(0)
    }

    /// Recompute every derived field (shares, ranking, flags) from the
    /// counts — after a record walk, and again after a fold.
    fn finalize(&mut self) {
        let prompt = self.prompt_tokens();
        self.cache_hit_pct = pct(self.total_cache_read, prompt);
        let cache_traffic = self.total_cache_read.saturating_add(self.total_cache_write);
        self.cache_churn_pct = pct(self.total_cache_write, cache_traffic);
        let billed_again = prompt.saturating_sub(self.first_sight_tokens());
        self.est_scaffold_tax_pct = pct(billed_again, prompt);
        self.top_bloated_tools = ranked(&self.tool_output_bytes_by_name, TOP_BLOATED);
        self.recommendations = self.flags();
    }

    /// Add `other`'s counts onto `self`. Derived fields are left for
    /// [`AuditMetrics::finalize`].
    fn absorb(&mut self, other: &AuditMetrics) {
        self.turns += other.turns;
        self.assistant_steps += other.assistant_steps;
        self.total_cost_usd += other.total_cost_usd;
        self.total_input_tokens = self
            .total_input_tokens
            .saturating_add(other.total_input_tokens);
        self.total_output_tokens = self
            .total_output_tokens
            .saturating_add(other.total_output_tokens);
        self.total_cache_read = self.total_cache_read.saturating_add(other.total_cache_read);
        self.total_cache_write = self
            .total_cache_write
            .saturating_add(other.total_cache_write);
        self.tool_calls_total += other.tool_calls_total;
        self.tool_errors += other.tool_errors;
        self.tool_output_bytes += other.tool_output_bytes;
        self.est_tool_output_tokens = self
            .est_tool_output_tokens
            .saturating_add(other.est_tool_output_tokens);
        self.est_user_tokens = self.est_user_tokens.saturating_add(other.est_user_tokens);
        self.no_action_steps += other.no_action_steps;
        self.retry_loops += other.retry_loops;
        self.digest_count += other.digest_count;
        self.subagent_calls += other.subagent_calls;
        self.aux_calls += other.aux_calls;
        self.aux_cost_usd += other.aux_cost_usd;
        self.aux_input_tokens = self.aux_input_tokens.saturating_add(other.aux_input_tokens);
        self.aux_output_tokens = self
            .aux_output_tokens
            .saturating_add(other.aux_output_tokens);
        self.aux_cache_read = self.aux_cache_read.saturating_add(other.aux_cache_read);
        self.tool_repairs += other.tool_repairs;
        self.verify_runs += other.verify_runs;
        self.verify_failures += other.verify_failures;
        self.tool_intents_aborted += other.tool_intents_aborted;
        self.tool_intents_crashed += other.tool_intents_crashed;
        for (tool, calls) in &other.tool_calls_by_name {
            add(&mut self.tool_calls_by_name, tool, *calls);
        }
        for (tool, errors) in &other.tool_errors_by_name {
            add(&mut self.tool_errors_by_name, tool, *errors);
        }
        for (tool, bytes) in &other.tool_output_bytes_by_name {
            add(&mut self.tool_output_bytes_by_name, tool, *bytes);
        }
    }

    /// The flags: one per threshold the metrics cross, in the order the
    /// report lists them.
    fn flags(&self) -> Vec<String> {
        let mut out = Vec::new();
        let prompt = self.prompt_tokens();

        if self.turns > CACHE_MIN_TURNS && prompt > 0 && self.cache_hit_pct < CACHE_LOW_HIT_PCT {
            out.push(format!(
                "cache hit {:.1}% over {} turns — {} tok read uncached, at full price. \
                 `[context] cache_firewall` (on by default) keeps the prompt prefix \
                 cache-stable; `[context] cache_warming = \"idle\"` refreshes the provider \
                 cache between spaced-out turns",
                self.cache_hit_pct,
                self.turns,
                thousands(self.total_input_tokens),
            ));
        }

        if self.turns > CACHE_MIN_TURNS
            && self.total_cache_write > 0
            && self.cache_churn_pct > CACHE_CHURN_MAX_PCT
        {
            out.push(format!(
                "cache churn {:.1}% — {} tok written into the cache against {} read: the prompt \
                 prefix is rewritten faster than it pays off. `[context] cache_firewall` (on by \
                 default) keeps it cache-stable; `[context] cache_warming = \"idle\"` refreshes \
                 it between spaced-out turns",
                self.cache_churn_pct,
                thousands(self.total_cache_write),
                thousands(self.total_cache_read),
            ));
        }

        let bash_bytes = self
            .tool_output_bytes_by_name
            .get("bash")
            .copied()
            .unwrap_or(0);
        if bash_bytes > BASH_HEAVY_BYTES {
            out.push(format!(
                "bash put {} into context over {} — `[tools.bash] output_filter` (on by \
                 default) compacts passing commands; the raw text stays on spill://",
                fmt_bytes(bash_bytes as u64),
                tally(self.calls_of("bash"), "call"),
            ));
        }

        let (mcp_calls, mcp_tools) = self.mcp();
        if mcp_calls >= MCP_MIN_CALLS {
            out.push(format!(
                "{mcp_calls} MCP calls across {} — every server tool schema rides the prompt \
                 prefix on each step. `[tools.mcp] discovery = \"lazy\"` folds them into one \
                 `mcp_call` hand; `\"cli\"` (the `posture = \"minimal\"` default) drops them",
                tally(mcp_tools, "tool"),
            ));
        }

        if self.retry_loops >= LOOPS_MIN {
            out.push(format!(
                "{} — identical back-to-back calls or error streaks, each re-sending the \
                 whole context for nothing new. Fix the failing input, or arm \
                 `[routing.escalate] on = [\"doom_loop\"]`",
                tally(self.retry_loops, "retry loop"),
            ));
        }

        if self.subagent_calls >= SUBAGENT_MIN_CALLS {
            out.push(format!(
                "{} (delegate/team/pathfinder/tan/external_agent/code) — each child pays its \
                 own prompt prefix and re-reads files on its own; HarnessTax measured \
                 subagents lifting cost 3.0× with no success-rate gain. Their tokens are \
                 not recorded in this strand's usage",
                tally(self.subagent_calls, "subagent call"),
            ));
        }

        if self.no_action_steps >= NO_ACTION_MIN_STEPS
            && pct(self.no_action_steps as u64, self.assistant_steps as u64) >= NO_ACTION_MIN_PCT
        {
            out.push(format!(
                "{} of {} made no tool call and said under {NO_ACTION_CHARS} chars — each \
                 still re-read the whole context. `[pokes] max` (default 3) continues a \
                 turn that stops with todos pending",
                self.no_action_steps,
                tally(self.assistant_steps, "assistant step"),
            ));
        }

        if self.tool_errors >= ERRORS_MIN
            && pct(self.tool_errors as u64, self.tool_calls_total as u64) >= ERRORS_MIN_PCT
        {
            out.push(format!(
                "{} of {} errored ({}) — a failed call costs the same context re-read as a \
                 good one. Check the erroring tools' arguments and permissions \
                 (`/permissions`)",
                self.tool_errors,
                tally(self.tool_calls_total, "call"),
                self.error_tools(),
            ));
        }

        out
    }

    /// The tools with errors, most first: `edit 4 · bash 1`.
    fn error_tools(&self) -> String {
        dotted(
            ranked(&self.tool_errors_by_name, TOP_BLOATED)
                .into_iter()
                .map(|(tool, errors)| format!("{tool} {errors}")),
        )
    }
}

/// Audit one strand's records.
///
/// `strand_id` labels a slice that does not open with a
/// [`Record::Header`]; a header's own id always wins. Walks the records
/// once, in file order, reading everything ever appended — what a
/// rewind retracted was still billed. Mutates nothing.
pub fn analyze_records(strand_id: &str, records: &[Record]) -> AuditReport {
    let mut m = AuditMetrics::default();
    // Every call in strand order; the result fills the slot of the call
    // it answers (the oldest unanswered call with that id — providers
    // do reuse ids across turns).
    let mut slots: Vec<Slot<'_>> = Vec::new();
    let mut pending: HashMap<&str, VecDeque<usize>> = HashMap::new();
    // tool intents opened but never closed: the session died mid-call
    let mut open_intents: Vec<&str> = Vec::new();
    let (mut user_chars, mut tool_chars) = (0usize, 0usize);

    for record in records {
        match record {
            Record::Digest { .. } => {
                m.digest_count += 1;
                open_intents.clear();
            }
            Record::Boundary { .. } | Record::Rewind { .. } => open_intents.clear(),
            Record::Custom { ns, data, .. } => match ns.as_str() {
                crate::AUX_CALL_NS => fold_aux_call(&mut m, data),
                crate::TOOL_REPAIR_NS => m.tool_repairs += 1,
                crate::VERIFY_RUN_NS => fold_verify_run(&mut m, data),
                crate::NS_TOOL_INTENT => fold_tool_intent(&mut m, data, &mut open_intents),
                _ => {}
            },
            Record::Usage {
                cost,
                input,
                output,
                cache_read,
                cache_write,
                ..
            } => {
                m.total_cost_usd += *cost;
                m.total_input_tokens = m.total_input_tokens.saturating_add(*input);
                m.total_output_tokens = m.total_output_tokens.saturating_add(*output);
                m.total_cache_read = m.total_cache_read.saturating_add(*cache_read);
                m.total_cache_write = m.total_cache_write.saturating_add(*cache_write);
            }
            Record::Message {
                role,
                content,
                calls,
                results,
                ..
            } => match role {
                Role::User => {
                    m.turns += 1;
                    user_chars += content.chars().count();
                }
                Role::Assistant => {
                    m.assistant_steps += 1;
                    if calls.is_empty() && content.chars().count() < NO_ACTION_CHARS {
                        m.no_action_steps += 1;
                    }
                    for call in calls {
                        m.tool_calls_total += 1;
                        add(&mut m.tool_calls_by_name, &call.tool, 1);
                        if SUBAGENT_TOOLS.contains(&call.tool.as_str()) {
                            m.subagent_calls += 1;
                        }
                        pending
                            .entry(call.id.as_str())
                            .or_default()
                            .push_back(slots.len());
                        slots.push(Slot {
                            tool: call.tool.as_str(),
                            args: Some(&call.arguments),
                            is_error: false,
                            bytes: 0,
                        });
                    }
                }
                Role::Tool => {
                    // a landed result closes its call's intent, the way
                    // `unfinished_tool_intents` reads it
                    open_intents.retain(|id| !results.iter().any(|r| r.call_id == *id));
                    for result in results {
                        let answered = pending
                            .get_mut(result.call_id.as_str())
                            .and_then(|queue| queue.pop_front());
                        let idx = match answered {
                            Some(idx) => idx,
                            None => {
                                slots.push(Slot {
                                    tool: UNMATCHED_CALL,
                                    args: None,
                                    is_error: false,
                                    bytes: 0,
                                });
                                slots.len() - 1
                            }
                        };
                        let slot = &mut slots[idx];
                        slot.is_error = result.is_error;
                        slot.bytes = result.content.len();
                        tool_chars += result.content.chars().count();
                    }
                }
                Role::System => {}
            },
            _ => {}
        }
    }

    m.tool_intents_crashed = open_intents.len();

    for slot in &slots {
        if slot.bytes > 0 {
            m.tool_output_bytes += slot.bytes;
            add(&mut m.tool_output_bytes_by_name, slot.tool, slot.bytes);
        }
        if slot.is_error {
            m.tool_errors += 1;
            add(&mut m.tool_errors_by_name, slot.tool, 1);
        }
    }

    // a loop opens on a repeating pair that follows a non-repeating one
    let mut in_loop = false;
    for pair in slots.windows(2) {
        let repeat = repeats(&pair[0], &pair[1]);
        if repeat && !in_loop {
            m.retry_loops += 1;
        }
        in_loop = repeat;
    }

    m.est_tool_output_tokens = tool_chars as u64 / CHARS_PER_TOKEN;
    m.est_user_tokens = user_chars as u64 / CHARS_PER_TOKEN;
    m.finalize();

    let strand_id = match records.first() {
        Some(Record::Header { id, .. }) => id.0.clone(),
        _ => strand_id.to_string(),
    };
    AuditReport {
        strand_id,
        metrics: m,
    }
}

/// Sum one `x.ka.aux_call` record (a `CallLedgerEntry`: kind, model,
/// tokens, cost) onto the auxiliary totals.
fn fold_aux_call(m: &mut AuditMetrics, data: &serde_json::Value) {
    let count = |key: &str| {
        data.get(key)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0)
    };
    m.aux_calls += 1;
    m.aux_input_tokens = m.aux_input_tokens.saturating_add(count("input_tokens"));
    m.aux_output_tokens = m.aux_output_tokens.saturating_add(count("output_tokens"));
    m.aux_cache_read = m.aux_cache_read.saturating_add(count("cache_read"));
    if let Some(cost) = data.get("cost_usd").and_then(serde_json::Value::as_f64)
        && cost.is_finite()
    {
        m.aux_cost_usd += cost;
    }
}

/// Count one `x.ka.verify_run` record; `ok` is the producer's field,
/// `passed`/`exit_code` the legacy spellings (the receipt reads the
/// same ladder).
fn fold_verify_run(m: &mut AuditMetrics, data: &serde_json::Value) {
    m.verify_runs += 1;
    let passed = data
        .get("ok")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| data.get("passed").and_then(serde_json::Value::as_bool))
        .or_else(|| {
            data.get("exit_code")
                .and_then(serde_json::Value::as_i64)
                .map(|code| code == 0)
        })
        .unwrap_or(false);
    if !passed {
        m.verify_failures += 1;
    }
}

/// Fold one `x.ka.tool_intent` record: `aborted` counts outright; a
/// `started` intent joins the open set until a `finished` record or a
/// matching tool result closes it — whatever stays open crashed.
fn fold_tool_intent<'a>(
    m: &mut AuditMetrics,
    data: &'a serde_json::Value,
    open: &mut Vec<&'a str>,
) {
    let phase = data
        .get("phase")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let id = data
        .get("call_id")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    match phase {
        "aborted" => {
            m.tool_intents_aborted += 1;
            open.retain(|open_id| *open_id != id);
        }
        "started" => {
            if !id.is_empty() && !open.contains(&id) {
                open.push(id);
            }
        }
        "finished" => open.retain(|open_id| *open_id != id),
        _ => {}
    }
}

/// Whether `next` repeats `prev`: the same tool with the same
/// arguments, or a second error in a row.
fn repeats(prev: &Slot<'_>, next: &Slot<'_>) -> bool {
    (prev.is_error && next.is_error)
        || (prev.tool == next.tool
            && matches!((prev.args, next.args), (Some(a), Some(b)) if a == b))
}

/// Fold several reports into one: counts add, per-tool maps merge, and
/// the shares, ranking, and flags are recomputed over the totals — a
/// flag that no single strand crossed on its own can surface here.
pub fn aggregate(reports: &[AuditReport]) -> AuditAggregate {
    let mut metrics = AuditMetrics::default();
    for report in reports {
        metrics.absorb(&report.metrics);
    }
    metrics.finalize();
    AuditAggregate {
        strands: reports.len(),
        metrics,
    }
}

/// The card's width: every row wraps inside it, so a flag never runs
/// off the edge of an 80-column terminal.
const CARD_WIDTH: usize = 78;

/// Where a row's value starts: a two-space indent, a 12-column label,
/// one space.
const VALUE_COLUMN: usize = 15;

/// What every flag opens with, so wrapped flags never run together.
const FLAG_BULLET: &str = "· ";

/// The text card for one strand: a title line, then one row per metric
/// with the flags last (the first on the `flags` row, the rest under
/// it), every row wrapped inside [`CARD_WIDTH`]. No trailing newline.
pub fn format_report(report: &AuditReport) -> String {
    let mut out = format!("Harness Tax · {}", report.strand_id);
    for line in render(&report.metrics) {
        out.push('\n');
        out.push_str(&line);
    }
    out
}

/// The text card for a fold over several strands, on the body
/// [`format_report`] renders.
pub fn format_aggregate(aggregate: &AuditAggregate) -> String {
    let mut out = format!("Harness Tax · {}", tally(aggregate.strands, "strand"));
    for line in render(&aggregate.metrics) {
        out.push('\n');
        out.push_str(&line);
    }
    out
}

/// The card body under the title: [`rows`] laid out as `label value`, a
/// row that outgrows the card continuing under its value.
fn render(m: &AuditMetrics) -> Vec<String> {
    if m.turns == 0 && m.assistant_steps == 0 {
        return vec!["  nothing to audit yet — no turns recorded".to_string()];
    }
    let mut lines = Vec::new();
    for (label, value) in rows(m) {
        // a flag opens with its bullet, and wraps hanging under the text
        // (counted in columns: one for `·`, one for its space — not bytes)
        let bullet = value
            .starts_with(FLAG_BULLET)
            .then_some(FLAG_BULLET.chars().count());
        let room = CARD_WIDTH - VALUE_COLUMN - bullet.unwrap_or(0);
        for (i, part) in wrap(&value, room).into_iter().enumerate() {
            lines.push(if i == 0 {
                format!("  {label:<12} {part}")
            } else {
                format!("{}{part}", " ".repeat(VALUE_COLUMN + bullet.unwrap_or(0)))
            });
        }
    }
    lines
}

/// The card's rows in order: `(label, value)`, every flag opening with
/// [`FLAG_BULLET`] — the first on the `flags` row, the rest under an
/// empty label, so wrapped flags never run together.
fn rows(m: &AuditMetrics) -> Vec<(&'static str, String)> {
    let prompt = m.prompt_tokens();
    let has_usage = prompt > 0 || m.total_output_tokens > 0;
    let mut rows = vec![
        (
            "turns",
            dotted([
                tally(m.turns, "user turn"),
                tally(m.assistant_steps, "assistant step"),
                tally(m.digest_count, "digest"),
            ]),
        ),
        (
            "cost",
            if m.aux_calls > 0 {
                format!(
                    "${:.4} + ${:.4} aux over {}",
                    m.total_cost_usd,
                    m.aux_cost_usd,
                    tally(m.aux_calls, "harness call")
                )
            } else {
                format!("${:.4}", m.total_cost_usd)
            },
        ),
        ("prompt", format!("{} tok", thousands(prompt))),
        (
            "",
            dotted([
                format!("input {}", thousands(m.total_input_tokens)),
                format!("cache read {}", thousands(m.total_cache_read)),
                format!(
                    "cache write {} (churn {:.1}%)",
                    thousands(m.total_cache_write),
                    m.cache_churn_pct
                ),
            ]),
        ),
        (
            "cache hit",
            if has_usage {
                format!("{:.1}% of the prompt read from cache", m.cache_hit_pct)
            } else {
                "— no usage records in this strand".to_string()
            },
        ),
        (
            "scaffold tax",
            if has_usage {
                format!(
                    "~{:.1}% of the prompt was re-sent, not first-sight content",
                    m.est_scaffold_tax_pct
                )
            } else {
                "—".to_string()
            },
        ),
        (
            "tools",
            if m.tool_calls_total == 0 {
                "none".to_string()
            } else {
                format!(
                    "{} · {} errored · {} output (~{} tok)",
                    tally(m.tool_calls_total, "call"),
                    m.tool_errors,
                    fmt_bytes(m.tool_output_bytes as u64),
                    thousands(m.est_tool_output_tokens)
                )
            },
        ),
        ("top output", top_output(m)),
        ("friction", friction(m)),
        (
            "net new",
            format!(
                "user ~{} · tool output ~{} · model output {} tok",
                thousands(m.est_user_tokens),
                thousands(m.est_tool_output_tokens),
                thousands(m.total_output_tokens)
            ),
        ),
    ];

    match m.recommendations.split_first() {
        Some((first, rest)) => {
            rows.push(("flags", format!("{FLAG_BULLET}{first}")));
            rows.extend(rest.iter().map(|flag| ("", format!("{FLAG_BULLET}{flag}"))));
        }
        None => rows.push(("flags", "none".to_string())),
    }
    rows
}

/// The `top output` row: `bash 120.3 kB · read 40.1 kB`, or `—` with
/// nothing ranked.
fn top_output(m: &AuditMetrics) -> String {
    if m.top_bloated_tools.is_empty() {
        "—".to_string()
    } else {
        dotted(
            m.top_bloated_tools
                .iter()
                .map(|(tool, bytes)| format!("{tool} {}", fmt_bytes(*bytes as u64))),
        )
    }
}

/// The `friction` row: the non-zero rework counters, or `none`.
fn friction(m: &AuditMetrics) -> String {
    let mut parts = Vec::new();
    if m.retry_loops > 0 {
        parts.push(tally(m.retry_loops, "retry loop"));
    }
    if m.no_action_steps > 0 {
        parts.push(tally(m.no_action_steps, "no-action step"));
    }
    if m.subagent_calls > 0 {
        parts.push(tally(m.subagent_calls, "subagent call"));
    }
    if m.tool_repairs > 0 {
        parts.push(tally(m.tool_repairs, "tool repair"));
    }
    if m.tool_intents_aborted > 0 {
        parts.push(tally(m.tool_intents_aborted, "aborted tool call"));
    }
    if m.tool_intents_crashed > 0 {
        parts.push(tally(m.tool_intents_crashed, "crashed tool call"));
    }
    if m.verify_failures > 0 {
        parts.push(format!(
            "{} of {} verifications failed",
            m.verify_failures, m.verify_runs
        ));
    }
    if parts.is_empty() {
        "none".to_string()
    } else {
        dotted(parts)
    }
}

/// Greedy word wrap at `width` chars: words fill a line until the next
/// would overflow it, and a word longer than a line is cut at the edge.
fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines: Vec<String> = Vec::new();
    let (mut line, mut used) = (String::new(), 0usize);
    for word in text.split_whitespace() {
        if used > 0 && used + 1 + word.chars().count() > width {
            lines.push(std::mem::take(&mut line));
            used = 0;
        }
        if used > 0 {
            line.push(' ');
            used += 1;
        }
        for ch in word.chars() {
            if used == width {
                lines.push(std::mem::take(&mut line));
                used = 0;
            }
            line.push(ch);
            used += 1;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    lines
}

/// `a · b · c`.
fn dotted(parts: impl IntoIterator<Item = String>) -> String {
    parts.into_iter().collect::<Vec<_>>().join(" · ")
}

/// The `limit` largest entries of `map` by value (ties by name), past
/// zero only.
fn ranked(map: &BTreeMap<String, usize>, limit: usize) -> Vec<(String, usize)> {
    let mut entries: Vec<(&String, &usize)> = map.iter().collect();
    entries.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    entries
        .into_iter()
        .take(limit)
        .filter(|(_, value)| **value > 0)
        .map(|(key, value)| (key.clone(), *value))
        .collect()
}

/// Add `delta` to `key`'s count, entering the key on first sight.
fn add(map: &mut BTreeMap<String, usize>, key: &str, delta: usize) {
    if let Some(count) = map.get_mut(key) {
        *count += delta;
    } else {
        map.insert(key.to_string(), delta);
    }
}

/// Whether a tool name belongs to an MCP server: ka's wire names are
/// `<server>__<tool>` (no built-in hand carries a double underscore),
/// the lazy-discovery stand-ins are `mcp_call` and `mcp`, and imported
/// sessions keep their source's `mcp__<server>__<tool>` spelling.
fn is_mcp_tool(name: &str) -> bool {
    name.contains("__") || name == "mcp_call" || name == "mcp"
}

/// `part / whole` as a percentage, rounded to two decimals (so the JSON
/// carries `49.67`, not `49.668874171852095`); 0 when `whole` is 0.
fn pct(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        (part as f64 / whole as f64 * 10_000.0).round() / 100.0
    }
}

/// `3 calls`, `1 call`.
fn tally(n: usize, unit: &str) -> String {
    if n == 1 {
        format!("1 {unit}")
    } else {
        format!("{n} {unit}s")
    }
}

/// `1234567` → `1,234,567`.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut start = digits.len();
    while start > 3 {
        start -= 3;
    }
    let mut out = digits[..start].to_string();
    while start < digits.len() {
        out.push(',');
        out.push_str(&digits[start..start + 3]);
        start += 3;
    }
    out
}

/// Human-readable byte size (`12.3 kB`, `1.2 MB`) — the spelling the
/// engine's own notes use.
fn fmt_bytes(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1_000_000.0 {
        format!("{:.1} MB", b / 1_000_000.0)
    } else if b >= 1_000.0 {
        format!("{:.1} kB", b / 1_000.0)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::{
        AUX_CALL_NS, NS_TOOL_INTENT, StoredCall, StoredResult, TOOL_REPAIR_NS, VERIFY_RUN_NS,
    };
    use serde_json::json;

    const RID: &str = "r";

    // ---- strand fixtures, in the order the engine writes them ----

    fn header(id: &str) -> Record {
        Record::Header {
            id: ka_protocol::StrandId(id.into()),
            ts: "2026-12-13T00:00:00Z".into(),
            cwd: "/p".into(),
            version: 1,
            repo: None,
            parent: None,
        }
    }

    /// A turn's usage record — which the engine appends BEFORE the
    /// turn's messages (`persist_delta(…, Some(usage))`).
    fn usage(cost: f64, input: u64, output: u64, cache_read: u64, cache_write: u64) -> Record {
        Record::Usage {
            id: ka_protocol::RecordId(RID.into()),
            cost,
            input,
            output,
            cache_read,
            cache_write,
        }
    }

    fn message(
        role: Role,
        text: &str,
        calls: Vec<StoredCall>,
        results: Vec<StoredResult>,
    ) -> Record {
        Record::Message {
            id: ka_protocol::RecordId(RID.into()),
            role,
            content: text.into(),
            calls,
            results,
            thinking: None,
            images: Vec::new(),
        }
    }

    fn user(text: &str) -> Record {
        message(Role::User, text, Vec::new(), Vec::new())
    }

    fn assistant(text: &str, calls: Vec<StoredCall>) -> Record {
        message(Role::Assistant, text, calls, Vec::new())
    }

    fn tool(results: Vec<StoredResult>) -> Record {
        message(Role::Tool, "", Vec::new(), results)
    }

    fn call(id: &str, tool: &str, arguments: serde_json::Value) -> StoredCall {
        StoredCall {
            id: id.into(),
            tool: tool.into(),
            arguments,
        }
    }

    fn result(call_id: &str, content: &str, is_error: bool) -> StoredResult {
        StoredResult {
            call_id: call_id.into(),
            content: content.into(),
            is_error,
            images: Vec::new(),
        }
    }

    fn ok(call_id: &str, content: &str) -> StoredResult {
        result(call_id, content, false)
    }

    fn failed(call_id: &str, content: &str) -> StoredResult {
        result(call_id, content, true)
    }

    /// One heavy bash step, one read step, a short reply; then a second
    /// turn that is a single short reply. The engine's own shape:
    /// usage ahead of each turn's messages.
    fn sample() -> Vec<Record> {
        vec![
            header("sabc1"),
            usage(0.01, 5000, 100, 0, 10000),
            user("run the tests"),
            assistant(
                "",
                vec![call("c1", "bash", json!({"command": "cargo test"}))],
            ),
            tool(vec![ok("c1", &"x".repeat(100_000))]),
            assistant("", vec![call("c2", "read", json!({"path": "a.rs"}))]),
            tool(vec![ok("c2", &"y".repeat(4000))]),
            assistant("done", vec![]),
            usage(0.005, 200, 50, 15000, 0),
            user("thanks"),
            assistant("anytime", vec![]),
        ]
    }

    fn audit(records: &[Record]) -> AuditReport {
        analyze_records("", records)
    }

    fn flags_of(metrics: &AuditMetrics) -> Vec<String> {
        let mut m = metrics.clone();
        m.finalize();
        m.recommendations
    }

    // ---- the walk ----

    #[test]
    fn empty_strand_audits_to_zeroes() {
        for records in [vec![], vec![header("s1")]] {
            let report = audit(&records);
            assert_eq!(report.metrics, AuditMetrics::default(), "{records:?}");
            assert!(report.metrics.recommendations.is_empty());
            let text = format_report(&report);
            assert!(text.starts_with("Harness Tax · "), "{text}");
            assert!(
                text.ends_with("nothing to audit yet — no turns recorded"),
                "{text}"
            );
        }
        // a headerless slice takes the caller's label …
        assert_eq!(analyze_records("given", &[user("hi")]).strand_id, "given");
        // … but a header's own id wins over it
        assert_eq!(analyze_records("given", &sample()).strand_id, "sabc1");
    }

    #[test]
    fn sample_strand_sums_usage_tools_and_text() {
        let m = audit(&sample()).metrics;
        assert_eq!(m.turns, 2);
        assert_eq!(m.assistant_steps, 4);
        // "done" and "anytime": no call, under 120 chars. The two
        // tool-calling steps carry calls and never count.
        assert_eq!(m.no_action_steps, 2);
        assert!(
            (m.total_cost_usd - 0.015).abs() < 1e-9,
            "{:?}",
            m.total_cost_usd
        );
        assert_eq!(m.total_input_tokens, 5200);
        assert_eq!(m.total_output_tokens, 150);
        assert_eq!(m.total_cache_read, 15000);
        assert_eq!(m.total_cache_write, 10000);
        assert_eq!(m.prompt_tokens(), 30200);
        // 15000 / 30200, rounded to two decimals
        assert_eq!(m.cache_hit_pct, 49.67);
        // 10000 of the 25000 cache tokens were written rather than read
        assert_eq!(m.cache_churn_pct, 40.0);
        // 104,000 bytes of tool text = 26,000 tok; 19 user chars = 4 tok
        assert_eq!(m.tool_calls_total, 2);
        assert_eq!(m.tool_errors, 0);
        assert_eq!(
            m.tool_calls_by_name,
            BTreeMap::from([("bash".into(), 1), ("read".into(), 1)])
        );
        assert_eq!(m.tool_output_bytes, 104_000);
        assert_eq!(m.est_tool_output_tokens, 26_000);
        assert_eq!(m.est_user_tokens, 4);
        // tax = 30,200 − (150 + 26,000 + 4) = 4,046 → 13.4%
        assert_eq!(m.est_scaffold_tax_pct, 13.4);
        assert_eq!(m.retry_loops, 0);
        assert_eq!(m.digest_count, 0);
        assert_eq!(m.subagent_calls, 0);
        assert_eq!(
            m.top_bloated_tools,
            vec![("bash".into(), 100_000), ("read".into(), 4000)]
        );
    }

    #[test]
    fn cache_hit_is_the_cache_read_share_of_the_whole_prompt() {
        // both cache legs sit in the denominator next to uncached input
        let m = audit(&[usage(0.0, 1000, 0, 3000, 1000)]).metrics;
        assert_eq!(m.prompt_tokens(), 5000);
        assert_eq!(m.cache_hit_pct, 60.0);
        // nothing read: no division, no flag
        let m = audit(&[header("s"), user("hi")]).metrics;
        assert_eq!((m.cache_hit_pct, m.est_scaffold_tax_pct), (0.0, 0.0));
        let text = format_report(&audit(&[header("s"), user("hi")]));
        assert!(text.contains("— no usage records in this strand"), "{text}");
        assert!(text.contains("  scaffold tax —\n"), "{text}");
    }

    #[test]
    fn scaffold_tax_clamps_when_the_text_estimate_overruns_the_usage() {
        // a turn whose usage record never landed: more first-sight text
        // than prompt tokens must not go negative
        let records = [
            header("s"),
            user("hi"),
            assistant("", vec![call("c1", "read", json!({"path": "a"}))]),
            tool(vec![ok("c1", &"z".repeat(4000))]),
        ];
        assert_eq!(audit(&records).metrics.est_scaffold_tax_pct, 0.0);
        // a digest drops nothing from the sums — those tokens were read
        let mut digested = sample();
        digested.push(Record::Digest {
            id: ka_protocol::RecordId(RID.into()),
            summary: "earlier".into(),
            kept_from: ka_protocol::RecordId(RID.into()),
        });
        let m = audit(&digested).metrics;
        assert_eq!(m.digest_count, 1);
        assert_eq!(m.prompt_tokens(), 30200);
    }

    #[test]
    fn output_bytes_rank_per_tool_with_ties_by_name() {
        let records = [
            header("s"),
            assistant(
                "",
                vec![
                    call("c1", "zeta", json!({})),
                    call("c2", "alpha", json!({})),
                    call("c3", "beta", json!({})),
                    call("c4", "empty", json!({})),
                ],
            ),
            tool(vec![
                ok("c1", &"a".repeat(30)),
                ok("c2", &"b".repeat(30)),
                ok("c3", &"c".repeat(60)),
                ok("c4", ""),
            ]),
        ];
        let m = audit(&records).metrics;
        // 60 B > 30 B, then the tie falls back to the name
        assert_eq!(
            m.top_bloated_tools,
            vec![
                ("beta".into(), 60),
                ("alpha".into(), 30),
                ("zeta".into(), 30)
            ]
        );
        // a tool whose result carried no text is not a contributor
        assert!(!m.tool_output_bytes_by_name.contains_key("empty"));
        assert_eq!(m.tool_output_bytes, 120);
        // the ranking is capped
        let mut wide = vec![header("s")];
        let mut calls = Vec::new();
        let mut results = Vec::new();
        for i in 0..8 {
            calls.push(call(&format!("c{i}"), &format!("t{i}"), json!({})));
            results.push(ok(&format!("c{i}"), &"x".repeat(i + 1)));
        }
        wide.push(assistant("", calls));
        wide.push(tool(results));
        let ranked = audit(&wide).metrics.top_bloated_tools;
        assert_eq!(ranked.len(), TOP_BLOATED);
        assert_eq!(ranked[0], ("t7".into(), 8));
        assert_eq!(ranked[TOP_BLOATED - 1], ("t3".into(), 4));
    }

    fn loops(records: &[Record]) -> usize {
        audit(records).metrics.retry_loops
    }

    /// `count` rounds of one tool call, each answered by `ok` right
    /// after it — the way a live turn interleaves them.
    fn rounds(name: &str, args: &[&str]) -> Vec<Record> {
        let mut v = vec![header("s")];
        for (i, arg) in args.iter().enumerate() {
            let id = format!("c{i}");
            v.push(assistant("", vec![call(&id, name, json!({"path": arg}))]));
            v.push(tool(vec![ok(&id, "text")]));
        }
        v
    }

    #[test]
    fn retry_loops_count_identical_back_to_back_calls_once() {
        // one run, however long; a single call is no loop
        assert_eq!(loops(&rounds("read", &["a"])), 0);
        assert_eq!(loops(&rounds("read", &["a", "a"])), 1);
        assert_eq!(loops(&rounds("read", &["a", "a", "a"])), 1);
        // two separate runs
        assert_eq!(loops(&rounds("read", &["a", "a", "b", "b"])), 2);
        // A B A is not a loop — only back-to-back repeats count
        assert_eq!(loops(&rounds("read", &["a", "b", "a"])), 0);
        // the same arguments under another tool: no loop either
        let mut other = vec![header("s")];
        other.push(assistant(
            "",
            vec![
                call("c1", "read", json!({"path": "a"})),
                call("c2", "grep", json!({"path": "a"})),
            ],
        ));
        assert_eq!(loops(&other), 0);
    }

    #[test]
    fn retry_loops_count_error_streaks_without_double_counting_repeats() {
        // err err | ok | err err → two loops, though no call repeats
        let mut streaks = vec![header("s")];
        let mut calls = Vec::new();
        let mut results = Vec::new();
        for (i, is_error) in [true, true, false, true, true].into_iter().enumerate() {
            let id = format!("c{i}");
            calls.push(call(&id, "bash", json!({"command": format!("cmd{i}")})));
            results.push(result(&id, "out", is_error));
        }
        streaks.push(assistant("", calls));
        streaks.push(tool(results));
        let m = audit(&streaks).metrics;
        assert_eq!(m.retry_loops, 2);
        assert_eq!(m.tool_errors, 4);
        // the same three failing calls with identical arguments: ONE
        // loop, not one for the repeats plus one for the errors
        let mut both = vec![header("s")];
        both.push(assistant(
            "",
            vec![
                call("c1", "bash", json!({"command": "make"})),
                call("c2", "bash", json!({"command": "make"})),
                call("c3", "bash", json!({"command": "make"})),
            ],
        ));
        both.push(tool(vec![
            failed("c1", "x"),
            failed("c2", "x"),
            failed("c3", "x"),
        ]));
        let m = audit(&both).metrics;
        assert_eq!(m.retry_loops, 1);
        assert_eq!(m.tool_errors_by_name["bash"], 3);
    }

    /// The extension records the engine writes beside the transcript:
    /// auxiliary model calls (tokens and USD), tool-argument repairs,
    /// verification runs, and the tool intents a crash or abort cut off.
    #[test]
    fn custom_records_fold_into_aux_repair_verify_and_intent_counters() {
        let custom = |ns: &str, data: serde_json::Value| Record::Custom {
            id: ka_protocol::RecordId(RID.into()),
            ns: ns.into(),
            data,
        };
        let intent = |call_id: &str, phase: &str| {
            custom(NS_TOOL_INTENT, json!({"call_id": call_id, "phase": phase}))
        };
        let records = [
            header("s"),
            // two harness calls: a title and a digest
            custom(
                AUX_CALL_NS,
                json!({"kind": "title", "model": "m", "input_tokens": 900, "output_tokens": 12,
                       "cache_read": 100, "cost_usd": 0.002, "ts_ms": 1}),
            ),
            custom(
                AUX_CALL_NS,
                json!({"kind": "digest", "model": "m", "input_tokens": 100, "output_tokens": 500,
                       "cache_read": 0, "cost_usd": 0.003, "ts_ms": 2}),
            ),
            // a malformed call the harness repaired, then a rerun
            custom(TOOL_REPAIR_NS, json!({"tool": "edit", "repairs": ["old"]})),
            // three verifications: two pass (producer + legacy field), one fails
            custom(VERIFY_RUN_NS, json!({"command": "cargo test", "ok": true})),
            custom(
                VERIFY_RUN_NS,
                json!({"command": "make test", "exit_code": 0}),
            ),
            custom(VERIFY_RUN_NS, json!({"command": "pytest", "ok": false})),
            // one call aborted by a crash recovery, one closed cleanly,
            // and one that was still running when the session died
            intent("c-aborted", "started"),
            intent("c-aborted", "aborted"),
            intent("c-finished", "started"),
            intent("c-finished", "finished"),
            intent("c-result", "started"),
            intent("c-crashed", "started"),
            assistant("", vec![call("c-result", "bash", json!({"command": "ls"}))]),
            tool(vec![ok("c-result", "a")]),
        ];
        let m = audit(&records).metrics;
        assert_eq!(m.aux_calls, 2);
        assert!((m.aux_cost_usd - 0.005).abs() < 1e-9, "{}", m.aux_cost_usd);
        assert_eq!(m.aux_input_tokens, 1_000);
        assert_eq!(m.aux_output_tokens, 512);
        assert_eq!(m.aux_cache_read, 100);
        // the auxiliary spend never mixes into the turn usage
        assert_eq!(m.total_cost_usd, 0.0);
        assert_eq!(m.tool_repairs, 1);
        assert_eq!((m.verify_runs, m.verify_failures), (3, 1));
        assert_eq!(m.tool_intents_aborted, 1);
        // `c-result` closed through its tool result; `c-crashed` never did
        assert_eq!(m.tool_intents_crashed, 1);
        // the card shows the harness spend and the friction
        let text = format_report(&AuditReport {
            strand_id: "s".into(),
            metrics: m.clone(),
        });
        assert!(
            text.contains("$0.0000 + $0.0050 aux over 2 harness calls"),
            "{text}"
        );
        assert!(
            text.contains("1 tool repair · 1 aborted tool call · 1 crashed tool call"),
            "{text}"
        );
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(flat.contains("· 1 of 3 verifications failed"), "{text}");

        // a rewind or digest drops the open intents: nothing before it crashed
        let mut rewound = records.to_vec();
        rewound.push(Record::Rewind {
            id: ka_protocol::RecordId(RID.into()),
            kept_from: ka_protocol::RecordId(RID.into()),
        });
        let m = audit(&rewound).metrics;
        assert_eq!(m.tool_intents_crashed, 0);
        assert_eq!(m.tool_intents_aborted, 1, "an explicit abort still counts");

        // the fold sums the new counters like every other count
        let one = audit(&records);
        let twice = aggregate(&[one.clone(), one]).metrics;
        assert_eq!(twice.aux_calls, 4);
        assert_eq!(twice.tool_repairs, 2);
        assert_eq!(twice.verify_failures, 2);
        assert_eq!(twice.tool_intents_aborted, 2);
        assert_eq!(twice.tool_intents_crashed, 2);
        assert_eq!(twice.aux_input_tokens, 2_000);
    }

    /// The subagent count follows the hands that spawn separately
    /// billed work, `external_agent` and the `code` hand included.
    #[test]
    fn external_agents_and_code_count_as_subagent_calls() {
        let records = [
            header("s"),
            assistant(
                "",
                vec![
                    call("c1", "external_agent", json!({"agent": "claude"})),
                    call("c2", "code", json!({"script": "ka.read('a')"})),
                    call("c3", "read", json!({"path": "a"})),
                ],
            ),
        ];
        let m = audit(&records).metrics;
        assert_eq!(m.subagent_calls, 2);
        assert_eq!(m.tool_calls_total, 3);
    }

    /// Cache churn — writes against reads — flags on its own, naming
    /// the knobs that stabilize the prefix.
    #[test]
    fn cache_churn_flags_when_writes_rival_reads() {
        let churn_flag = |m: &AuditMetrics| {
            flags_of(m)
                .into_iter()
                .find(|f| f.starts_with("cache churn"))
        };
        let mut m = quiet();
        m.total_cache_read = 10_000;
        m.total_cache_write = 10_000;
        // exactly half written: under the bound
        assert!(churn_flag(&m).is_none(), "{:?}", flags_of(&m));
        // twice as much written as read
        m.total_cache_write = 20_000;
        m.finalize();
        assert_eq!(m.cache_churn_pct, 66.67);
        let flag = churn_flag(&m).unwrap_or_else(|| panic!("{:?}", flags_of(&m)));
        assert!(
            flag.starts_with(
                "cache churn 66.7% — 20,000 tok written into the cache against 10,000 read"
            ),
            "{flag}"
        );
        assert!(flag.contains("[context] cache_firewall"), "{flag}");
        assert!(
            flag.contains("[context] cache_warming = \"idle\""),
            "{flag}"
        );
        // too few turns, or no writes at all: silence
        m.turns = CACHE_MIN_TURNS;
        assert!(churn_flag(&m).is_none());
        m.turns = 10;
        m.total_cache_write = 0;
        m.total_cache_read = 0;
        m.finalize();
        assert!(churn_flag(&m).is_none());
        assert_eq!(m.cache_churn_pct, 0.0);
    }

    #[test]
    fn results_pair_with_the_oldest_call_still_waiting_on_their_id() {
        // providers reuse call ids across turns: each result must land
        // on the call that is still waiting, not on the earlier one
        let records = [
            header("s"),
            assistant("", vec![call("c1", "bash", json!({"command": "a"}))]),
            tool(vec![ok("c1", &"x".repeat(10))]),
            assistant("", vec![call("c1", "read", json!({"path": "a"}))]),
            tool(vec![failed("c1", &"y".repeat(30))]),
        ];
        let m = audit(&records).metrics;
        assert_eq!(m.tool_output_bytes_by_name["bash"], 10);
        assert_eq!(m.tool_output_bytes_by_name["read"], 30);
        assert_eq!(m.tool_errors_by_name["read"], 1);
    }

    #[test]
    fn results_without_a_call_are_still_counted() {
        let records = [header("s"), tool(vec![failed("ghost", &"z".repeat(8))])];
        let m = audit(&records).metrics;
        assert_eq!(m.tool_calls_total, 0, "a result is not a call");
        assert_eq!(m.tool_output_bytes, 8);
        assert_eq!(m.tool_output_bytes_by_name[UNMATCHED_CALL], 8);
        assert_eq!(m.tool_errors, 1);
    }

    #[test]
    fn subagent_and_mcp_calls_are_recognized_by_name() {
        let records = [
            header("s"),
            assistant(
                "",
                vec![
                    call("c1", "delegate", json!({"agent": "scout"})),
                    call("c2", "team", json!({"member": "scout"})),
                    call("c3", "pathfinder", json!({})),
                    call("c4", "tan", json!({"question": "why"})),
                    call("c5", "github__search", json!({"q": "x"})),
                    call("c6", "mcp_call", json!({"server": "github"})),
                    call("c7", "mcp__linear__issues", json!({})),
                    call("c8", "web_search", json!({"q": "y"})),
                    call("c9", "lsp_rename", json!({})),
                ],
            ),
        ];
        let m = audit(&records).metrics;
        assert_eq!(m.subagent_calls, 4);
        // 3 MCP calls (github__search, mcp_call, mcp__linear__issues)
        // over 3 tools; single-underscore built-ins are not MCP
        assert_eq!(m.mcp(), (3, 3));
        assert!(is_mcp_tool("mcp"));
        assert!(!is_mcp_tool("bash"));
    }

    // ---- flags ----

    /// Metrics with every count at rest, to move one field at a time.
    fn quiet() -> AuditMetrics {
        AuditMetrics {
            turns: 10,
            assistant_steps: 30,
            total_input_tokens: 1_000,
            total_output_tokens: 5_000,
            total_cache_read: 100_000,
            tool_calls_total: 40,
            tool_calls_by_name: BTreeMap::from([("edit".to_string(), 40)]),
            ..AuditMetrics::default()
        }
    }

    #[test]
    fn quiet_metrics_raise_no_flags() {
        assert!(flags_of(&quiet()).is_empty(), "{:?}", flags_of(&quiet()));
        assert!(flags_of(&AuditMetrics::default()).is_empty());
    }

    #[test]
    fn low_cache_hit_flags_only_past_five_turns() {
        let mut m = quiet();
        m.total_input_tokens = 100_000;
        m.total_cache_read = 10_000;
        // flagged at 10 turns and a 9% hit, naming the uncached count
        // and both knobs
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(
            flags[0].starts_with("cache hit 9.1% over 10 turns — 100,000 tok"),
            "{flags:?}"
        );
        assert!(flags[0].contains("[context] cache_firewall"), "{flags:?}");
        assert!(flags[0].contains("cache_warming"), "{flags:?}");
        // exactly five turns: silence; six turns with a healthy rate too
        m.turns = CACHE_MIN_TURNS;
        assert!(flags_of(&m).is_empty());
        m.turns = CACHE_MIN_TURNS + 1;
        m.total_cache_read = 150_000;
        assert!(flags_of(&m).is_empty());
    }

    #[test]
    fn heavy_bash_output_flags_with_the_filter_knob() {
        let mut m = quiet();
        m.tool_output_bytes_by_name = BTreeMap::from([("read".to_string(), BASH_HEAVY_BYTES)]);
        m.tool_calls_by_name.insert("read".to_string(), 3);
        assert!(flags_of(&m).is_empty(), "only bash carries the filter");
        m.tool_output_bytes_by_name
            .insert("bash".to_string(), BASH_HEAVY_BYTES);
        assert!(flags_of(&m).is_empty(), "the bound is exclusive");
        m.tool_output_bytes_by_name
            .insert("bash".to_string(), BASH_HEAVY_BYTES + 1);
        m.tool_calls_by_name.insert("bash".to_string(), 2);
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(
            flags[0].starts_with("bash put 41.0 kB into context over 2 calls"),
            "{flags:?}"
        );
        assert!(flags[0].contains("[tools.bash] output_filter"), "{flags:?}");
        assert!(flags[0].contains("spill://"), "{flags:?}");
    }

    #[test]
    fn mcp_retry_and_subagent_flags_name_their_knobs() {
        let mut m = quiet();
        m.tool_calls_by_name = BTreeMap::from([
            ("github__search".to_string(), 2),
            ("linear__issues".to_string(), 1),
        ]);
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(
            flags[0].starts_with("3 MCP calls across 2 tools"),
            "{flags:?}"
        );
        assert!(
            flags[0].contains("[tools.mcp] discovery = \"lazy\""),
            "{flags:?}"
        );
        assert!(flags[0].contains("posture = \"minimal\""), "{flags:?}");
        // two MCP calls is under the bound
        m.tool_calls_by_name.remove("linear__issues");
        assert!(flags_of(&m).is_empty());

        let mut m = quiet();
        m.retry_loops = LOOPS_MIN;
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(flags[0].starts_with("2 retry loops — "), "{flags:?}");
        assert!(
            flags[0].contains("[routing.escalate] on = [\"doom_loop\"]"),
            "{flags:?}"
        );

        let mut m = quiet();
        m.subagent_calls = SUBAGENT_MIN_CALLS;
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(
            flags[0]
                .starts_with("3 subagent calls (delegate/team/pathfinder/tan/external_agent/code)"),
            "{flags:?}"
        );
        assert!(flags[0].contains("3.0×"), "{flags:?}");
    }

    #[test]
    fn no_action_and_error_flags_need_both_count_and_share() {
        let mut m = quiet();
        m.no_action_steps = NO_ACTION_MIN_STEPS;
        assert!(flags_of(&m).is_empty(), "3 of 30 steps is 10%");
        m.assistant_steps = NO_ACTION_MIN_STEPS * 4;
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(
            flags[0].starts_with("3 of 12 assistant steps made no tool call"),
            "{flags:?}"
        );
        assert!(flags[0].contains("[pokes] max"), "{flags:?}");

        let mut m = quiet();
        m.tool_errors = ERRORS_MIN;
        assert!(flags_of(&m).is_empty(), "3 of 40 calls is 7.5%");
        m.tool_calls_total = 10;
        m.tool_calls_by_name.insert("bash".to_string(), 1);
        m.tool_errors_by_name = BTreeMap::from([("edit".to_string(), 2), ("bash".to_string(), 1)]);
        let flags = flags_of(&m);
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(
            flags[0].starts_with("3 of 10 calls errored (edit 2 · bash 1)"),
            "{flags:?}"
        );
        assert!(flags[0].contains("/permissions"), "{flags:?}");
    }

    #[test]
    fn sample_flags_the_bash_output() {
        let report = audit(&sample());
        assert_eq!(
            report.metrics.recommendations.len(),
            1,
            "{:?}",
            report.metrics
        );
        assert!(
            report.metrics.recommendations[0].starts_with("bash put 100.0 kB"),
            "{:?}",
            report.metrics.recommendations
        );
    }

    // ---- the fold ----

    #[test]
    fn aggregate_sums_and_refolds_flags_over_the_totals() {
        // two turns with a poor cache, then a one-turn strand with the
        // same rate (replies long enough to be answers, so the cache
        // flag is the only one in play)
        let reply = "z".repeat(NO_ACTION_CHARS);
        let a = vec![
            header("sA"),
            usage(0.25, 3000, 100, 1000, 0),
            user("a"),
            assistant("", vec![call("c1", "read", json!({"path": "a"}))]),
            tool(vec![ok("c1", "aaaa")]),
            usage(0.25, 3000, 100, 1000, 0),
            user("b"),
            assistant(&reply, vec![]),
        ];
        let b = vec![
            header("sB"),
            usage(0.5, 3000, 100, 1000, 0),
            user("c"),
            assistant(&reply, vec![]),
        ];

        let agg = aggregate(&[audit(&a), audit(&b)]);
        assert_eq!(agg.strands, 2);
        let m = agg.metrics;
        assert_eq!(m.turns, 3);
        assert_eq!(m.assistant_steps, 3);
        assert_eq!(m.total_cost_usd, 1.0);
        assert_eq!(m.prompt_tokens(), 12_000);
        assert_eq!(m.cache_hit_pct, 25.0);
        assert_eq!(m.tool_calls_total, 1);
        assert_eq!(m.tool_calls_by_name["read"], 1);
        assert_eq!(m.tool_output_bytes, 4);
        assert_eq!(m.top_bloated_tools, vec![("read".to_string(), 4)]);
        // a 25% hit rate over only 3 folded turns stays under the bound
        assert!(m.recommendations.is_empty(), "{:?}", m.recommendations);

        // fold the same strand three times: 6 turns at 25% → flagged,
        // though the strand alone (2 turns) never raised it
        let one = audit(&a);
        assert!(one.metrics.recommendations.is_empty());
        let thrice = aggregate(&[one.clone(), one.clone(), one]).metrics;
        assert_eq!(thrice.turns, 6);
        assert_eq!(thrice.prompt_tokens(), 24_000);
        assert_eq!(thrice.cache_hit_pct, 25.0);
        assert_eq!(
            thrice.recommendations.len(),
            1,
            "{:?}",
            thrice.recommendations
        );
        assert!(
            thrice.recommendations[0].starts_with("cache hit 25.0% over 6 turns"),
            "{:?}",
            thrice.recommendations
        );

        // nothing in, nothing out
        let none = aggregate(&[]);
        assert_eq!(none.strands, 0);
        assert_eq!(none.metrics, AuditMetrics::default());
    }

    // ---- the card and the wire ----

    #[test]
    fn card_lists_every_metric_then_the_flags() {
        let text = format_report(&audit(&sample()));
        assert!(text.starts_with("Harness Tax · sabc1\n"), "{text}");
        for want in [
            "  turns        2 user turns · 4 assistant steps · 0 digests",
            "  cost         $0.0150",
            "  prompt       30,200 tok",
            "               input 5,200 · cache read 15,000 · cache write 10,000 (churn\n               40.0%)",
            "  cache hit    49.7% of the prompt read from cache",
            "  scaffold tax ~13.4% of the prompt was re-sent, not first-sight content",
            "  tools        2 calls · 0 errored · 104.0 kB output (~26,000 tok)",
            "  top output   bash 100.0 kB · read 4.0 kB",
            "  friction     2 no-action steps",
            "  net new      user ~4 · tool output ~26,000 · model output 150 tok",
            "  flags        · bash put 100.0 kB into context over 1 call — `[tools.bash]",
        ] {
            assert!(text.contains(want), "card lacks {want:?}:\n{text}");
        }
        // the wrapped tail hangs under the flag's text: the value column
        // plus the two-column bullet
        let hang = " ".repeat(VALUE_COLUMN + 2);
        for tail in [
            "output_filter` (on by default) compacts passing commands;",
            "raw text stays on spill://",
        ] {
            let want = format!("\n{hang}{tail}");
            assert!(text.contains(&want), "card lacks {want:?}:\n{text}");
        }
        assert!(!text.ends_with('\n'), "the caller owns the newline");
        // a second flag opens with its own bullet on the row after
        let mut m = audit(&sample()).metrics;
        m.subagent_calls = SUBAGENT_MIN_CALLS;
        m.finalize();
        let text = format_report(&AuditReport {
            strand_id: "s".into(),
            metrics: m,
        });
        let flags_at = text.find("  flags        ").expect("flags row");
        assert_eq!(
            flag_bullets(&text[flags_at..]),
            2,
            "one bullet per flag: {text}"
        );
        assert!(
            text[flags_at..].contains("\n               · 3 subagent calls"),
            "{text}"
        );
    }

    #[test]
    fn quiet_card_says_so_in_every_slot() {
        // one reply long enough to be an answer, no tools, no cache
        let records = [
            header("s"),
            usage(0.0, 10, 5, 0, 0),
            user("hi"),
            assistant(&"z".repeat(NO_ACTION_CHARS), vec![]),
        ];
        let text = format_report(&audit(&records));
        for want in [
            "  turns        1 user turn · 1 assistant step · 0 digests",
            "  cache hit    0.0% of the prompt read from cache",
            "  tools        none",
            "  top output   —",
            "  friction     none",
            "  flags        none",
        ] {
            assert!(text.contains(want), "card lacks {want:?}:\n{text}");
        }
    }

    #[test]
    fn aggregate_card_names_the_fold() {
        let two = format_aggregate(&aggregate(&[audit(&sample()), audit(&sample())]));
        assert!(two.starts_with("Harness Tax · 2 strands\n"), "{two}");
        assert!(
            two.contains("  turns        4 user turns · 8 assistant steps"),
            "{two}"
        );
        let one = format_aggregate(&aggregate(&[audit(&sample())]));
        assert!(one.starts_with("Harness Tax · 1 strand\n"), "{one}");
    }

    #[test]
    fn json_is_flat_and_round_trips() {
        let report = audit(&sample());
        let value = serde_json::to_value(&report).unwrap();
        // the metrics sit beside strand_id, not under a key
        assert_eq!(value["strand_id"], "sabc1");
        assert_eq!(value["turns"], 2);
        assert_eq!(value["tool_output_bytes"], 104_000);
        assert_eq!(value["tool_calls_by_name"]["bash"], 1);
        assert_eq!(value["top_bloated_tools"][0], json!(["bash", 100_000]));
        assert!(value["recommendations"].is_array());
        let back: AuditReport = serde_json::from_value(value).unwrap();
        assert_eq!(back, report);
        // a report read back off the wire folds like the live one: the
        // ranking is rebuilt from the per-tool map, not trusted as read
        let refolded = aggregate(std::slice::from_ref(&back)).metrics;
        assert_eq!(refolded, aggregate(std::slice::from_ref(&report)).metrics);
        assert_eq!(
            refolded.top_bloated_tools,
            vec![("bash".into(), 100_000), ("read".into(), 4000)]
        );

        let folded = aggregate(&[report, back]);
        let value = serde_json::to_value(&folded).unwrap();
        assert_eq!(value["strands"], 2);
        assert_eq!(value["turns"], 4);
        assert!(value.get("strand_id").is_none(), "{value}");
        let back: AuditAggregate = serde_json::from_value(value).unwrap();
        assert_eq!(back, folded);
    }

    #[test]
    fn number_formatting() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1000), "1,000");
        assert_eq!(thousands(1_234_567), "1,234,567");
        assert_eq!(fmt_bytes(0), "0 B");
        assert_eq!(fmt_bytes(999), "999 B");
        assert_eq!(fmt_bytes(BASH_HEAVY_BYTES as u64), "41.0 kB");
        assert_eq!(fmt_bytes(1_500_000), "1.5 MB");
        assert_eq!(tally(1, "call"), "1 call");
        assert_eq!(tally(2, "call"), "2 calls");
        assert_eq!(dotted(["a".to_string(), "b".to_string()]), "a · b");
        // the share rounds to two decimals and never divides by zero
        assert_eq!(pct(1, 3), 33.33);
        assert_eq!(pct(2, 3), 66.67);
        assert_eq!(pct(7, 0), 0.0);
    }

    #[test]
    fn wrap_fills_lines_and_cuts_overlong_words() {
        assert_eq!(wrap("", 10), Vec::<String>::new());
        assert_eq!(wrap("   ", 10), Vec::<String>::new());
        // words pack until the next would overflow
        assert_eq!(wrap("aa bb cc", 5), vec!["aa bb", "cc"]);
        assert_eq!(wrap("aa bb cc", 8), vec!["aa bb cc"]);
        assert_eq!(wrap("aa bb cc", 7), vec!["aa bb", "cc"]);
        // a word longer than the line is cut at the edge, mid-word; the
        // next word then packs onto what is left of the cut
        assert_eq!(wrap("abcdefghij k", 4), vec!["abcd", "efgh", "ij k"]);
        // never narrower than one column
        assert_eq!(wrap("ab c", 0), vec!["a", "b", "c"]);
    }

    /// How many rows of `text` open a flag: a bullet at the value
    /// column, on the `flags` row or on a blank one under it.
    fn flag_bullets(text: &str) -> usize {
        text.lines()
            .filter(|l| {
                l.chars()
                    .skip(VALUE_COLUMN)
                    .collect::<String>()
                    .starts_with(FLAG_BULLET)
            })
            .count()
    }

    #[test]
    fn card_rows_stay_inside_the_card_width() {
        // a strand with every flag firing: no row may run past the card
        let mut m = audit(&sample()).metrics;
        m.turns = 9;
        m.total_input_tokens = 90_000;
        m.total_cache_read = 10_000;
        m.tool_calls_by_name =
            BTreeMap::from([("github__search".to_string(), 3), ("bash".to_string(), 7)]);
        m.tool_calls_total = 10;
        m.retry_loops = LOOPS_MIN;
        m.subagent_calls = SUBAGENT_MIN_CALLS;
        m.tool_errors = ERRORS_MIN;
        m.tool_errors_by_name = BTreeMap::from([("bash".to_string(), ERRORS_MIN)]);
        m.finalize();
        assert_eq!(m.recommendations.len(), 6, "{:?}", m.recommendations);
        let flags = m.recommendations.len();
        let text = format_report(&AuditReport {
            strand_id: "s".into(),
            metrics: m,
        });
        for line in text.lines().skip(1) {
            assert!(
                line.chars().count() <= CARD_WIDTH,
                "{} cols: {line:?}",
                line.chars().count()
            );
        }
        // every flag after the first opens under the value column, and
        // so does every wrapped line
        let hanging = text
            .lines()
            .filter(|l| l.starts_with(&" ".repeat(VALUE_COLUMN)))
            .count();
        assert!(hanging >= flags, "{text}");
        assert_eq!(flag_bullets(&text), flags, "{text}");
        // one flag, one bullet: `3 of 10 calls errored (bash 3)`
        assert!(text.contains("· 3 of 10 calls errored (bash 3)"), "{text}");
    }
}
