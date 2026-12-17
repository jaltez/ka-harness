//! The code hand (TOOL-04): run one JavaScript script per invocation in
//! a fresh embedded QuickJS runtime (rquickjs, behind the default-OFF
//! `code` cargo feature). The script orchestrates ka tools through two
//! bindings and ONLY its final value returns to the model, so multi-step
//! tool chains cost one round-trip instead of one per step.
//!
//! Isolation is total by construction: the runtime, its heap and its
//! globals are created fresh for every call and dropped with it —
//! nothing persists between invocations, so a global written in one run
//! is gone in the next. No host modules are bound (no fs, net, process,
//! stdio): the script sees exactly the `ka` object below, nothing else
//! (fail-closed).
//!
//! Bindings (async, driven by the runtime's job queue):
//! - `ka.tools.call(name, argsJson) -> Promise<string>` — routes through
//!   the session's hand registry with the same clearance gate a model
//!   call gets (features toggles, rules, mode, hardstops, protected
//!   paths). A gate verdict the model could answer with an ask is
//!   surfaced to the user as a note and DENIED to the script (asks
//!   cannot be answered from a running script) as a
//!   `{"error":"denied: …"}` string; the binding never throws. Tool
//!   execution errors resolve to `{"error": …}` strings too, so the
//!   script can branch on JSON.
//! - `ka.models.classify(text, labels) -> Promise<{label, confidence}>`
//!   — one capped completion through the session's fast role (the
//!   auto-review model). Without a fast role configured the promise
//!   REJECTS with an instructive message.
//!
//! Two limits bound every run, both config-authored (`[code]`): the
//! wall-clock budget aborts execution through the QuickJS interrupt
//! handler (plus a tokio-side belt for hung tool bindings), and the
//! QuickJS heap cap aborts runaway allocation. Errors come back as
//! one actionable `ToolOutput::err`, with the script's own line number
//! when the runtime provides one.
//!
//! Gate scope note: the routed gate mirrors the voice's admit gate for
//! everything visible outside it (toggles, `[[rules]]`,
//! `[permissions] allow`, mode, hardstops, protected paths, prompt
//! policy) and runs the same `pre_tool_use` / `post_tool_use` hooks, so
//! a policy hook cannot be routed around with a script. Session-
//! remembered "always" answers, per-turn tool allowlists and the loop
//! guard live inside the turn machinery a hand cannot reach and are
//! intentionally not re-implemented here.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use ka_protocol::{Event, Mode};
use rquickjs::function::Async;
use rquickjs::{AsyncContext, AsyncRuntime, Ctx, Function, Promise};
use serde_json::{Value, json};

use super::{Clearance, Hand, HandContext, HandDef, ToolOutput};
use crate::config::{Code, Hook, HookEvent, PromptPolicy, Rule, Verdict, find_matching_rule};
use crate::voice::AuxRole;

/// Final-value cap returned to the model: a larger script result parks
/// whole in a spill file and the excerpt points at it (the standard
/// caps/spill hygiene pipe).
const RESULT_CAP: usize = 8 * 1024;

/// One capped completion deadline for `ka.models.classify` — the same
/// budget the auto-review and injection-check fast-role calls use.
const CLASSIFY_TIMEOUT: Duration = Duration::from_secs(10);

/// Grace added to the `[code]` timeout on the tokio side. The interrupt
/// handler cuts the JS itself at the deadline; this belt catches a run
/// wedged inside a tool binding that never yields back to the engine.
const RUN_GRACE: Duration = Duration::from_millis(100);

/// The fast-role classifier's instructions: one label back, nothing else.
const CLASSIFY_SYSTEM: &str = "You classify text for a coding agent. Reply with \
exactly one label from the provided list and nothing else.";

/// Everything a routed script call needs beyond the per-run
/// [`HandContext`]: the hands scripts may call and the permission
/// posture the gate mirrors. Built once at registration; every
/// invocation shares it (it holds no per-script state).
pub struct CodeRouter {
    /// Live session hands visible to scripts (synced with the engine's full
    /// hand table — built-ins, LSP, MCP, web, debug, delegate — excluding
    /// `"code"` itself so scripts never recurse).
    hands: Arc<parking_lot::RwLock<Vec<Arc<dyn Hand>>>>,
    /// `[[rules]]`, first-match-wins (same evaluation the gate uses).
    rules: Vec<Rule>,
    /// Session permission mode, SHARED LIVE with the engine
    /// ([`crate::engine::ModeSlot`]): the engine mirrors every
    /// `Voice::set_mode` site into the cell, so a `/mode` switch, a
    /// strand-restore or hook steering re-arms this gate mid-session
    /// instead of leaving it on a bootstrap-frozen snapshot.
    mode: crate::engine::ModeSlot,
    /// `[permissions] prompt_policy` for reviewable asks.
    prompt_policy: PromptPolicy,
    /// `[permissions] allow` persistent allowlist.
    allowed_tools: Vec<String>,
    /// Session feature toggles (hide/reject, same as the admit path).
    features: crate::features::FeatureSlot,
    /// Session events: a gate ask the script cannot answer surfaces
    /// here as a note so the user still sees what was requested.
    events: tokio::sync::mpsc::Sender<Event>,
    /// Optional interactive ask bridge: when set, an ask-gated call from
    /// inside a running script suspends its promise while the surface
    /// prompts the user (Allow once / Deny) instead of auto-denying.
    ask_bridge: Option<tokio::sync::mpsc::Sender<crate::voice::CodeAskRequest>>,
    /// The fast-role / classifier completion handle (`[classifier] model` or
    /// `[roles] fast`); `None` makes `ka.models.classify` reject until configured.
    fast_role: Option<AuxRole>,
    /// Bounded timeout for `ka.models.classify` (defaults to `CLASSIFY_TIMEOUT`,
    /// overridden by `[classifier] timeout_ms` when configured).
    classify_timeout: Duration,
    /// The session's tool-call policy hooks (`pre_tool_use` /
    /// `post_tool_use`): the same veto and feedback a model-issued
    /// call gets.
    hooks: Arc<Vec<Hook>>,
    /// Session-scoped egress taint flag shared with the parent `Voice`.
    egress_tainted: Arc<AtomicBool>,
    /// Live active task contract shared with the parent `Voice`.
    contract: crate::contract::ContractSlot,
    /// The session's child-env policy (admitted MCP servers + config
    /// layers). The bash special-case in [`CodeRouter::execute_routed`]
    /// runs the session's [`BashHand`] — a default-constructed one
    /// would silently drop the KA_SESSION_MCP / KA_SESSION_CONFIG
    /// shell prelude from every code-driven bash child.
    session_env: crate::mcp::SessionSlot,
    /// The session's connected MCP servers: their tools are outbound
    /// surfaces for the taint escalation.
    mcp_catalog: std::sync::Arc<parking_lot::RwLock<Vec<crate::mcp::McpShared>>>,
    /// `[tools] max_parallel` cap for concurrent read-only `callAll`
    /// calls (`None` = unbounded, `Some(1)` = serial).
    max_parallel: Option<usize>,
    /// Shared edited-files slot from the parent `Voice`: successful
    /// scripted mutations mark the turn as mutating.
    edited: Option<std::sync::Arc<parking_lot::Mutex<Vec<String>>>>,
    /// Shared verification-observation sink from the parent `Voice`.
    verify_observations:
        Option<std::sync::Arc<parking_lot::Mutex<Vec<crate::verify::VerifyObservation>>>>,
    /// Shared two-phase WAL handle: routed calls emit Started/Finished
    /// intents just like direct model calls.
    intent_wal: Option<crate::voice::StrandWal>,
    /// Local hit-counter log dir/model for rule-hit metrics.
    metrics_dir: Option<std::path::PathBuf>,
    metrics_model: parking_lot::RwLock<String>,
    /// Per-server MCP approval policies (`[[mcp]]` approval bypass).
    mcp_policies: Vec<crate::mcp::McpServerConfig>,
    /// Monotonic id for WAL intent rows emitted by routed calls.
    wal_seq: std::sync::atomic::AtomicU64,
}

/// One gate verdict for a routed call.
enum Decision {
    Allow,
    /// Refused outright — the reason is fed to the script verbatim.
    Deny(String),
    /// The model-facing gate would ask the user; from a script this
    /// surfaces as a note and resolves to a denial string.
    Ask {
        question: String,
        /// Hardstop / protected path / tainted egress asks cannot be
        /// downgraded by a `pre_tool_use` hook pre-approve.
        unbypassable: bool,
    },
}

impl CodeRouter {
    /// Assemble the router from the session posture (engine bootstrap).
    /// Crate-visible: the only caller is the engine's registration
    /// block, and the fast-role handle is a crate type.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        hands: Vec<Arc<dyn Hand>>,
        rules: Vec<Rule>,
        mode: crate::engine::ModeSlot,
        prompt_policy: PromptPolicy,
        allowed_tools: Vec<String>,
        hooks: Arc<Vec<Hook>>,
        features: crate::features::FeatureSlot,
        events: tokio::sync::mpsc::Sender<Event>,
        fast_role: Option<AuxRole>,
        session_env: crate::mcp::SessionSlot,
    ) -> Self {
        let filtered: Vec<Arc<dyn Hand>> = hands
            .into_iter()
            .filter(|h| h.def().name != "code")
            .collect();
        Self {
            hands: Arc::new(parking_lot::RwLock::new(filtered)),
            rules,
            mode,
            prompt_policy,
            allowed_tools,
            hooks,
            features,
            events,
            ask_bridge: None,
            fast_role,
            classify_timeout: CLASSIFY_TIMEOUT,
            egress_tainted: Arc::new(AtomicBool::new(false)),
            contract: Arc::new(parking_lot::RwLock::new(None)),
            session_env,
            mcp_catalog: Arc::new(parking_lot::RwLock::new(Vec::new())),
            max_parallel: None,
            edited: None,
            verify_observations: None,
            intent_wal: None,
            metrics_dir: None,
            metrics_model: parking_lot::RwLock::new(String::new()),
            mcp_policies: Vec::new(),
            wal_seq: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Share the parent voice's connected MCP servers, so a script's
    /// MCP calls escalate under egress taint like direct ones.
    pub(crate) fn with_mcp_catalog(
        mut self,
        catalog: std::sync::Arc<parking_lot::RwLock<Vec<crate::mcp::McpShared>>>,
    ) -> Self {
        self.mcp_catalog = catalog;
        self
    }

    /// Override the per-call timeout for `ka.models.classify` (wired from
    /// `[classifier] timeout_ms`).
    pub(crate) fn with_classify_timeout(mut self, timeout: Duration) -> Self {
        self.classify_timeout = timeout;
        self
    }

    /// Attach the interactive ask bridge so ask-gated tool calls suspend
    /// cleanly for user confirmation instead of auto-denying.
    pub fn with_ask_bridge(
        mut self,
        tx: tokio::sync::mpsc::Sender<crate::voice::CodeAskRequest>,
    ) -> Self {
        self.ask_bridge = Some(tx);
        self
    }

    /// Share the parent voice's session-scoped egress taint flag so script
    /// reads and outbound web calls observe the same taint boundary.
    pub(crate) fn with_egress_tainted(mut self, slot: Arc<AtomicBool>) -> Self {
        self.egress_tainted = slot;
        self
    }

    /// Share the parent voice's active task contract so QuickJS scripts
    /// observe the same `allowed_paths`, `forbidden_paths`, and human-approval
    /// boundaries as direct model tool calls.
    pub(crate) fn with_contract(mut self, slot: crate::contract::ContractSlot) -> Self {
        self.contract = slot;
        self
    }

    /// Enforce `[tools] max_parallel` for concurrent `callAll` calls.
    pub(crate) fn with_max_parallel(mut self, cap: Option<usize>) -> Self {
        self.max_parallel = cap;
        self
    }

    /// Share the parent voice's edited-files slot.
    pub(crate) fn with_edited(
        mut self,
        slot: std::sync::Arc<parking_lot::Mutex<Vec<String>>>,
    ) -> Self {
        self.edited = Some(slot);
        self
    }

    /// Share the parent voice's verification-observation sink.
    pub(crate) fn with_verify_observations(
        mut self,
        slot: std::sync::Arc<parking_lot::Mutex<Vec<crate::verify::VerifyObservation>>>,
    ) -> Self {
        self.verify_observations = Some(slot);
        self
    }

    /// Share the parent's two-phase WAL handle.
    pub(crate) fn with_intent_wal(mut self, wal: Option<crate::voice::StrandWal>) -> Self {
        self.intent_wal = wal;
        self
    }

    /// Wire local rule-hit metrics (`[metrics] local_log`) and the
    /// active model label.
    pub(crate) fn with_metrics(mut self, dir: Option<std::path::PathBuf>, model: String) -> Self {
        self.metrics_dir = dir;
        *self.metrics_model.get_mut() = model;
        self
    }

    /// Update the metrics model label after a live `/model` switch.
    pub fn set_metrics_model(&self, model: String) {
        *self.metrics_model.write() = model;
    }

    /// Wire `[[mcp]]` per-server approval policies.
    pub(crate) fn with_mcp_policies(mut self, policies: Vec<crate::mcp::McpServerConfig>) -> Self {
        self.mcp_policies = policies;
        self
    }

    fn record_metric(
        &self,
        kind: crate::metrics::MetricKind,
        name: String,
        outcome: crate::metrics::MetricOutcome,
    ) {
        if let Some(dir) = &self.metrics_dir {
            let model = self.metrics_model.read().clone();
            crate::metrics::record_metric(
                dir,
                &crate::metrics::MetricEntry::now(kind, name, outcome, model),
            );
        }
    }

    /// EXT-04 per-server ask bypass (same policy as `Voice`).
    fn mcp_ask_bypass(&self, tool: &str, args: &Value) -> bool {
        let catalog = self.mcp_catalog.read();
        crate::voice::mcp_ask_bypass_with(&self.mcp_policies, &catalog, tool, args)
    }

    /// Replace the visible hand table with the live session registry
    /// (excluding `"code"` to prevent script self-recursion).
    pub fn sync_hands(&self, hands: Vec<Arc<dyn Hand>>) {
        let filtered: Vec<Arc<dyn Hand>> = hands
            .into_iter()
            .filter(|h| h.def().name != "code")
            .collect();
        *self.hands.write() = filtered;
    }

    /// List all currently enabled tool names visible to scripts.
    pub fn tools_list(&self) -> Vec<String> {
        let toggles = self.features.read();
        let hands = self.hands.read();
        let mut names: Vec<String> = hands
            .iter()
            .map(|h| h.def().name)
            .filter(|name| toggles.hidden_reason(name).is_none() && toggles.tool_allowed(name))
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// `ka.tools.callAll`: execute an array of `{"name": ..., "args": ...}`
    /// calls. Read-only calls run concurrently via `join_all`; mutating calls
    /// run sequentially in order so read-modify-write operations never race.
    pub async fn tools_call_all(self: &Arc<Self>, calls_json: &str, hctx: &HandContext) -> String {
        let parsed: Value = match serde_json::from_str(calls_json) {
            Ok(v) => v,
            Err(e) => return error_json(&format!("callAll: invalid JSON array: {e}")),
        };
        let Some(items) = parsed.as_array() else {
            return error_json("callAll: argument must be a JSON array of {name, args} objects");
        };
        let mut specs: Vec<(String, Value, bool)> = Vec::with_capacity(items.len());
        {
            let hands = self.hands.read();
            for item in items {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let args = item
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
                let is_ro = hands
                    .iter()
                    .find(|h| h.def().name == name)
                    .is_some_and(|h| h.def().read_only);
                specs.push((name, args, is_ro));
            }
        }
        let all_readonly = specs.iter().all(|(_, _, ro)| *ro);
        let outputs: Vec<String> = if all_readonly {
            let n = specs.len();
            let limit = self.max_parallel.unwrap_or(n).max(1);
            let sem = Arc::new(tokio::sync::Semaphore::new(limit));
            let mut set = tokio::task::JoinSet::new();
            for (idx, (name, args, _)) in specs.into_iter().enumerate() {
                let router = self.clone();
                let hctx = hctx.clone();
                let sem = sem.clone();
                set.spawn(async move {
                    let _permit = sem.acquire_owned().await.ok();
                    let args_str = args.to_string();
                    let out = router.tools_call(&name, &args_str, &hctx).await;
                    (idx, out)
                });
            }
            let mut ordered = vec![String::new(); n];
            while let Some(joined) = set.join_next().await {
                if let Ok((idx, out)) = joined {
                    if let Some(slot) = ordered.get_mut(idx) {
                        *slot = out;
                    }
                }
            }
            ordered
        } else {
            let mut out = Vec::with_capacity(specs.len());
            for (name, args, _) in specs {
                let args_str = args.to_string();
                out.push(self.tools_call(&name, &args_str, hctx).await);
            }
            out
        };
        serde_json::to_string(&outputs).unwrap_or_else(|_| "[]".to_string())
    }

    /// `ka.tools.call`: run one routed call and render its outcome as
    /// the string the script resolves to. Success → the tool's content;
    /// every refusal/error → a `{"error": …}` JSON string (the binding
    /// never throws; scripts branch on the JSON instead).
    pub async fn tools_call(&self, name: &str, args_json: &str, hctx: &HandContext) -> String {
        let args: Value = match serde_json::from_str(args_json) {
            Ok(v @ Value::Object(_)) => v,
            Ok(_) => return error_json("tool arguments must be a JSON object"),
            Err(e) => return error_json(&format!("invalid tool arguments JSON: {e}")),
        };
        let out = self.route(name, &args, hctx).await;
        if out.is_error {
            error_json(&out.content)
        } else {
            out.content
        }
    }

    /// One routed call through the SAME registry + gate shape a model
    /// tool call takes: toggles → allowlist → hand lookup → clearance
    /// gate → hand execution.
    async fn route(&self, name: &str, args: &Value, hctx: &HandContext) -> ToolOutput {
        // session feature toggles: identical guard + wording to the
        // voice's admit-time rejection
        if let Some(spec) = self.features.read().hidden_reason(name) {
            return ToolOutput::err(format!(
                "{name} is disabled by a session feature toggle (`{spec}`); \
                 it is unavailable until the user re-enables it"
            ));
        }
        if !self.features.read().tool_allowed(name) {
            let allowed = self.features.read().allow_entries().join(", ");
            return ToolOutput::err(format!(
                "{name} is not in this session's [features] allow list ({allowed}); \
                 it is unavailable"
            ));
        }
        let Some(hand) = self
            .hands
            .read()
            .iter()
            .find(|h| h.def().name == name)
            .cloned()
        else {
            return ToolOutput::err(format!(
                "unknown tool {name} — call ka.tools.list() to see all available session hands \
                 (read, grep, glob, edit, bash, lsp_*, mcp_*, …)"
            ));
        };
        // pre_tool_use hooks — the same veto a model call gets. A block
        // denies before the gate; `updated_input` patches the
        // arguments; `decision: "allow"` pre-approves (an ask becomes
        // an allow; deny-class verdicts still refuse). Mode steering is
        // ignored: the gate reads the live mode slot and a script can
        // answer no ask.
        let hooks_on = self.features.read().hooks_enabled();
        let mut args = args.clone();
        let mut hook_allowed = false;
        if hooks_on {
            match self.hooks(HookEvent::PreToolUse, name, &args, hctx).await {
                Err(reason) => {
                    self.events
                        .send(Event::Note {
                            message: format!("{name} blocked by pre_tool_use hook: {reason}"),
                        })
                        .await
                        .ok();
                    return ToolOutput::err(format!("denied: blocked by hook: {reason}"));
                }
                Ok(steer) => {
                    if let Some(steer) = steer {
                        if let Some(note) = steer.note {
                            self.events
                                .send(Event::Note {
                                    message: format!("hook: {note}"),
                                })
                                .await
                                .ok();
                        }
                        if let Some(patch) = steer.updated_input {
                            if let Some(map) = args.as_object_mut() {
                                for (key, value) in patch {
                                    map.insert(key, value);
                                }
                            }
                        }
                        hook_allowed = steer.allow;
                    }
                }
            }
        }
        let clearance = hand.clearance_for(&args);
        let mut verdict = if hook_allowed {
            match self.gate(&*hand, name, &args, hctx) {
                Decision::Ask {
                    unbypassable: false,
                    ..
                } => Decision::Allow,
                other => other,
            }
        } else {
            self.gate(&*hand, name, &args, hctx)
        };
        // EXT-04 per-server approval: `auto` skips the server's asks;
        // `writes` skips tools advertising readOnlyHint=true. Only plain
        // (bypassable) asks downgrade — hardstops/taint/contracts never.
        if matches!(
            verdict,
            Decision::Ask {
                unbypassable: false,
                ..
            }
        ) && self.mcp_ask_bypass(name, &args)
        {
            verdict = Decision::Allow;
        }
        let record_read_taint = || {
            if clearance == Clearance::Read {
                for target in crate::voice::read_target_args(name, &args) {
                    if super::protected::read_reason(&hctx.cwd, &target).is_some()
                        || crate::voice::is_outside_workspace_roots(
                            &hctx.cwd,
                            &hctx.extra_dirs,
                            &target,
                        )
                    {
                        self.egress_tainted.store(true, Ordering::Release);
                        break;
                    }
                }
            } else if clearance == Clearance::Exec && name == "bash" {
                let command = crate::voice::command_of(&ka_dialect::speaker::ToolCall {
                    id: String::new(),
                    tool: name.to_string(),
                    arguments: args.clone(),
                });
                let analysis = super::bashp::analyze(&command);
                if crate::voice::protected_bash_read(&hctx.cwd, &analysis).is_some() {
                    self.egress_tainted.store(true, Ordering::Release);
                }
            }
        };
        let finish_output = |mut output: ToolOutput| -> ToolOutput {
            let (redacted, changed) = super::secrets::redact_checked(&output.content);
            if changed {
                self.egress_tainted.store(true, Ordering::Release);
            }
            output.content = redacted;
            output
        };
        match verdict {
            Decision::Allow => {
                record_read_taint();
                let mut output = self.execute_routed_logged(name, &*hand, &args, hctx).await;
                // post_tool_use hooks: exit 2 flags the result as an
                // error, clean stdout may append feedback — the same
                // marks a model-issued call gets
                if hooks_on {
                    match self.hooks(HookEvent::PostToolUse, name, &args, hctx).await {
                        Err(reason) => {
                            output.is_error = true;
                            output
                                .content
                                .push_str(&format!("\n[post-tool hook: {reason}]"));
                        }
                        Ok(steer) => {
                            if let Some(feedback) = steer.and_then(|s| s.feedback) {
                                output
                                    .content
                                    .push_str(&format!("\n[hook feedback]\n{feedback}"));
                            }
                        }
                    }
                }
                finish_output(output)
            }
            Decision::Deny(reason) => ToolOutput::err(format!("denied: {reason}")),
            Decision::Ask { question, .. } => {
                // Interactive ask-bubbling when wired to a live surface:
                // suspend the script's promise while the user answers Allow/Deny.
                if let Some(tx) = &self.ask_bridge {
                    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
                    if tx
                        .send(crate::voice::CodeAskRequest {
                            question: question.clone(),
                            reply: reply_tx,
                        })
                        .await
                        .is_ok()
                    {
                        if let Ok(true) = reply_rx.await {
                            record_read_taint();
                            let mut output =
                                self.execute_routed_logged(name, &*hand, &args, hctx).await;
                            if hooks_on {
                                match self.hooks(HookEvent::PostToolUse, name, &args, hctx).await {
                                    Err(reason) => {
                                        output.is_error = true;
                                        output
                                            .content
                                            .push_str(&format!("\n[post-tool hook: {reason}]"));
                                    }
                                    Ok(steer) => {
                                        if let Some(feedback) = steer.and_then(|s| s.feedback) {
                                            output.content.push_str(&format!(
                                                "\n[hook feedback]\n{feedback}"
                                            ));
                                        }
                                    }
                                }
                            }
                            return finish_output(output);
                        }
                        return ToolOutput::err(format!("denied by user: {question}"));
                    }
                }
                // Fallback (headless / tests without ask bridge): note + deny
                self.events
                    .send(Event::Note {
                        message: format!(
                            "code script asked: {question} — it cannot be answered \
                             from a running script; pre-approve it (rule or \
                             [permissions] allow) and re-run"
                        ),
                    })
                    .await
                    .ok();
                ToolOutput::err(format!(
                    "denied: {question} — permission asks cannot be answered from \
                    a running script; pre-approve it (rule or [permissions] allow) \
                    and re-run"
                ))
            }
        }
    }

    /// Execute one allowed routed call with WAL intent logging,
    /// verification-observation recording, and edited-files tracking.
    async fn execute_routed_logged(
        &self,
        name: &str,
        hand: &dyn Hand,
        args: &Value,
        hctx: &HandContext,
    ) -> ToolOutput {
        let seq = self
            .wal_seq
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let call_id = format!("code-{name}-{seq}");
        let external_mcp = crate::voice::is_mcp_tool(&self.mcp_catalog.read(), name);
        let clearance = hand.clearance_for(args);
        let idempotent = !external_mcp && hand.def().read_only && clearance == Clearance::Read;
        let summary: String = crate::hands::secrets::redact(&format!("{name} {args}"))
            .chars()
            .take(120)
            .collect();
        if let Some(wal) = &self.intent_wal {
            let _ = wal
                .lock()
                .record_tool_started(&call_id, name, &summary, idempotent);
        }
        let output = self.execute_routed(name, hand, args, hctx).await;
        if let Some(wal) = &self.intent_wal {
            let _ = wal
                .lock()
                .record_tool_finished(&call_id, name, idempotent, !output.is_error);
        }
        self.observe_routed(name, args, &output, hctx);
        output
    }

    /// Record inner script tool calls' mutations in the shared
    /// verification-observation sink and edited-files slot so
    /// `VerifyTracker` and the contract diff budget stay truthful even
    /// when the outer script later throws.
    fn observe_routed(&self, name: &str, args: &Value, output: &ToolOutput, hctx: &HandContext) {
        let verify_test = self.contract.read().as_ref().and_then(|c| c.verify.clone());
        if let Some(obs) = crate::verify::classify_tool_call(
            name,
            args,
            output.is_error,
            &output.content,
            verify_test.as_deref(),
        ) {
            if let Some(slot) = &self.verify_observations {
                slot.lock().push(obs);
            }
        }
        if output.is_error {
            return;
        }
        let mut touched = match name {
            "edit" | "write" | "lsp_rename" | "lsp_actions" | "lsp_format" => {
                crate::voice::write_target_args(name, args)
            }
            "bash" => {
                let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
                let analysis = super::bashp::analyze(cmd);
                if super::bashp::all_readonly(&analysis) {
                    Vec::new()
                } else {
                    vec![format!("bash: {cmd}")]
                }
            }
            _ => Vec::new(),
        };
        if !touched.is_empty() {
            if let Some(slot) = &self.edited {
                let mut list = slot.lock();
                list.append(&mut touched);
            }
            // Also make sure an output-captured mutation marks the
            // contract's session-diff view fresh.
            let _ = hctx;
        }
    }

    /// One allowed routed call. Bash takes the checked streaming variant
    /// on the SESSION's BashHand (the same special-case the voice's
    /// `execute_approved` makes) so the bash hand's secret-redaction
    /// flag is not lost AND the session child-env prelude survives: a
    /// default-constructed hand would carry an empty session slot and
    /// strip KA_SESSION_MCP / KA_SESSION_CONFIG from the child shell.
    /// When the child output carried a secret, the session is marked
    /// egress-tainted and a later web call from the script must
    /// re-confirm. Through the plain `hand.execute` the flag is
    /// discarded and the router's own `redact_checked` re-runs on
    /// already-redacted text — `changed` stays false and code-driven
    /// egress never taints.
    async fn execute_routed(
        &self,
        name: &str,
        hand: &dyn Hand,
        args: &Value,
        hctx: &HandContext,
    ) -> ToolOutput {
        if name == "bash" {
            let noop = |_: String| {};
            let (output, secret_redacted) = crate::hands::BashHand::new(self.session_env.clone())
                .execute_streaming_checked(args, hctx, &noop)
                .await;
            if secret_redacted {
                self.egress_tainted.store(true, Ordering::Release);
            }
            return output;
        }
        hand.execute(args, hctx).await
    }

    /// One tool-call hook event for a routed call — the voice runs the
    /// same scripts through the same runner.
    async fn hooks(
        &self,
        event: HookEvent,
        name: &str,
        args: &Value,
        hctx: &HandContext,
    ) -> Result<Option<crate::fshooks::Steering>, String> {
        crate::voice::run_hook_scripts(
            &self.hooks,
            event,
            name,
            args,
            &hctx.cwd,
            &hctx.child_launch(),
            Some(&self.events),
            None,
        )
        .await
    }

    /// The first rule denying this call, if any — the same matching as
    /// the rule section of [`Self::gate`]: exec/read tools match on the
    /// primary argument, multi-target writes deny when any target's
    /// rule denies.
    fn first_denying_rule<'a>(
        &'a self,
        name: &str,
        args: &Value,
        primary: &str,
    ) -> Option<&'a Rule> {
        let targets = crate::voice::write_target_args(name, args);
        if targets.len() > 1 {
            for target in &targets {
                if let Some(rule) = find_matching_rule(&self.rules, name, target) {
                    if rule.verdict == Verdict::Deny {
                        return Some(rule);
                    }
                }
            }
            None
        } else {
            find_matching_rule(&self.rules, name, primary).filter(|r| r.verdict == Verdict::Deny)
        }
    }

    /// The scoped clearance gate, mirroring the voice's `gate()`: a
    /// denying rule first, then hardstops, tainted egress, protected
    /// paths, `[[rules]]` first-match-wins, the persistent allowlist, and
    /// the per-clearance mode logic.
    fn gate(&self, hand: &dyn Hand, name: &str, args: &Value, hctx: &HandContext) -> Decision {
        let call = ka_dialect::speaker::ToolCall {
            id: "code-script".to_string(),
            tool: name.to_string(),
            arguments: args.clone(),
        };
        let primary = {
            let p = call.primary_arg();
            if !p.trim().is_empty() {
                p
            } else {
                let raw = args.to_string();
                if raw == "{}" { String::new() } else { raw }
            }
        };
        let clearance = hand.clearance_for(args);
        let exec = (clearance == Clearance::Exec).then(|| {
            let command = crate::voice::command_of(&call);
            let analysis = super::bashp::analyze(&command);
            (command, analysis)
        });
        // configured rules: a deny precedes every unbypassable class
        // below — those are deliberately ahead of *allow* rules (no
        // grant may clear them), but a configured deny is policy: the
        // allow answer to such an ask must not run what a rule denies
        // (mirrors Voice::gate). Allow/ask verdicts keep their place.
        if let Some(rule) = self.first_denying_rule(name, args, &primary) {
            self.record_metric(
                crate::metrics::MetricKind::Rule,
                rule.metric_name(),
                crate::metrics::MetricOutcome::Deny,
            );
            return Decision::Deny(format!("rule for {name}"));
        }
        // Hardstops come next, above every allow rule, the allowlist and
        // every mode — a script can never route around one.
        if let Some((command, analysis)) = &exec {
            if let Some(stop) = super::bashp::hardstop(command, analysis) {
                return self.ask_unbypassable(format!(
                    "HARDSTOP — {}: `{command}`. Proceed anyway?",
                    stop.reason
                ));
            }
        }
        // Taint-aware egress escalation: once sensitive/secret material
        // has been read in this session, every call that can carry it
        // off the machine must ask before allow-rules or Mode::Allow.
        if self.egress_tainted.load(Ordering::Acquire)
            && self.escalates_when_tainted(name, exec.as_ref())
        {
            let target = crate::voice::outbound_target(&call);
            return self.ask_unbypassable(format!(
                "TAINTED EGRESS — session read sensitive/secret material; \
                 allow {target}?"
            ));
        }
        // protected paths outrank every posture below, including
        // readonly mode (which must not wave protected paths through
        // via symlinks or traversal).
        if clearance == Clearance::Write {
            for target in crate::voice::write_target_args(name, args) {
                if let Some(reason) = super::protected::reason(&hctx.cwd, &target) {
                    return self.ask_unbypassable(format!(
                        "PROTECTED — {reason}: `{target}`. Proceed anyway?"
                    ));
                }
            }
        }
        // Sensitive read paths (`/proc/self/environ`, private keys,
        // credential stores) cannot be bypassed by QuickJS scripts
        // either — through a read hand or a read-only bash command.
        if clearance == Clearance::Read {
            for target in crate::voice::read_target_args(name, args) {
                if let Some(reason) = super::protected::read_reason(&hctx.cwd, &target) {
                    return self.ask_unbypassable(format!(
                        "PROTECTED READ — {reason}: `{target}`. Proceed anyway?"
                    ));
                }
            }
        }
        if let Some((command, analysis)) = exec.as_ref() {
            if name == "bash" {
                if let Some((target, reason)) =
                    crate::voice::protected_bash_read(&hctx.cwd, analysis)
                {
                    return self.ask_unbypassable(format!(
                        "PROTECTED READ — {reason}: `{target}` (read by `{command}`). \
                         Proceed anyway?"
                    ));
                }
            }
        }
        // Active task contract (Seed #9): enforced identically to Voice::gate.
        if let Some(contract) = self.contract.read().clone() {
            let mode = *self.mode.read();
            if clearance == Clearance::Write {
                let mut first_ask: Option<String> = None;
                for target in crate::voice::write_target_args(name, args) {
                    let rel = crate::contract::workspace_rel_path(&hctx.cwd, &target);
                    match crate::contract::check_write_path(&contract, &rel) {
                        crate::contract::ContractVerdict::Allow => {}
                        crate::contract::ContractVerdict::Deny(reason) => {
                            return Decision::Deny(format!("CONTRACT — {reason}"));
                        }
                        crate::contract::ContractVerdict::Ask(reason) => {
                            if first_ask.is_none() {
                                first_ask = Some(reason);
                            }
                        }
                    }
                }
                if let Some(reason) = first_ask {
                    if mode == Mode::Readonly || self.prompt_policy == PromptPolicy::Deny {
                        return Decision::Deny(format!("CONTRACT — {reason}"));
                    }
                    return self.ask_unbypassable(format!("CONTRACT — {reason}. Proceed anyway?"));
                }
                if let Some(limit) = contract.max_diff_lines {
                    let current = crate::voice::session_diff_lines_for(hctx);
                    if current > limit {
                        let reason = format!(
                            "session diff ({current} lines) exceeds max_diff_lines ({limit})"
                        );
                        if mode == Mode::Readonly || self.prompt_policy == PromptPolicy::Deny {
                            return Decision::Deny(format!("CONTRACT — {reason}"));
                        }
                        return self.ask_unbypassable(format!(
                            "CONTRACT — {reason}. Allow `{name}` anyway?"
                        ));
                    }
                }
            }
            if let Some(reason) = crate::contract::check_human_approval(&contract, name, &primary) {
                if (mode == Mode::Readonly && clearance == Clearance::Write)
                    || self.prompt_policy == PromptPolicy::Deny
                {
                    return Decision::Deny(format!("CONTRACT — {reason}"));
                }
                return self.ask_unbypassable(format!("CONTRACT — {reason}. Proceed?"));
            }
        }
        // configured rules: first match wins, before mode logic. Rule
        // hits land in metrics.jsonl exactly like direct model calls.
        let targets = crate::voice::write_target_args(name, args);
        if targets.len() > 1 {
            let mut ask_rule: Option<&Rule> = None;
            let mut allow_rule: Option<&Rule> = None;
            let mut all_allow = true;
            for t in &targets {
                match find_matching_rule(&self.rules, name, t) {
                    Some(rule) if rule.verdict == Verdict::Deny => {
                        self.record_metric(
                            crate::metrics::MetricKind::Rule,
                            rule.metric_name(),
                            crate::metrics::MetricOutcome::Deny,
                        );
                        return Decision::Deny(format!("rule for {name}"));
                    }
                    Some(rule) if rule.verdict == Verdict::Ask => {
                        if ask_rule.is_none() {
                            ask_rule = Some(rule);
                        }
                        all_allow = false;
                    }
                    Some(rule) => {
                        if allow_rule.is_none() {
                            allow_rule = Some(rule);
                        }
                    }
                    None => all_allow = false,
                }
            }
            if let Some(rule) = ask_rule {
                self.record_metric(
                    crate::metrics::MetricKind::Rule,
                    rule.metric_name(),
                    crate::metrics::MetricOutcome::Ask,
                );
                return self.ask(
                    format!(
                        "rule requires confirmation for {name} `{}`",
                        targets.join(", ")
                    ),
                    false,
                );
            }
            if all_allow {
                if let Some(rule) = allow_rule {
                    self.record_metric(
                        crate::metrics::MetricKind::Rule,
                        rule.metric_name(),
                        crate::metrics::MetricOutcome::Allow,
                    );
                }
                return Decision::Allow;
            }
        } else if let Some(rule) = find_matching_rule(&self.rules, name, &primary) {
            let verdict = rule.verdict;
            self.record_metric(
                crate::metrics::MetricKind::Rule,
                rule.metric_name(),
                verdict_to_metric_outcome(verdict),
            );
            return match verdict {
                Verdict::Allow => Decision::Allow,
                Verdict::Ask => self.ask(
                    format!("rule requires confirmation for {name} `{primary}`"),
                    false,
                ),
                Verdict::Deny => Decision::Deny(format!("rule for {name}")),
            };
        }
        if crate::voice::allow_entries_cover(
            &self.allowed_tools,
            name,
            exec.as_ref().map(|(_, analysis)| analysis),
        ) {
            return Decision::Allow;
        }
        match clearance {
            Clearance::Read => Decision::Allow,
            Clearance::Write => match *self.mode.read() {
                Mode::Allow | Mode::AcceptEdits => Decision::Allow,
                Mode::Ask | Mode::DontAsk => {
                    self.ask(format!("allow {name} to modify files?"), true)
                }
                Mode::Readonly => {
                    // research mode: only the project plans dir is writable
                    let plans_dir = super::protected::canonicalize_deepest(
                        &crate::project_root(&hctx.cwd).join(".ka/plans"),
                    );
                    let targets = crate::voice::write_target_args(name, args);
                    let bad = targets.iter().find(|t| {
                        let path = super::read::resolve_normalized(hctx, t);
                        !path.starts_with(&plans_dir)
                    });
                    if bad.is_none() && !targets.is_empty() {
                        Decision::Allow
                    } else {
                        let offending = bad.cloned().unwrap_or_else(|| primary.clone());
                        Decision::Deny(format!(
                            "plan mode is read-only except .ka/plans/ (got {offending:?}); \
                             use /build to switch to implementation"
                        ))
                    }
                }
            },
            Clearance::Exec => match exec.as_ref() {
                Some((command, analysis)) => {
                    if name == "bash" && super::bashp::all_readonly(analysis) {
                        return Decision::Allow;
                    }
                    let subject = crate::voice::exec_ask_subject(name, command, &primary);
                    match *self.mode.read() {
                        Mode::Allow => Decision::Allow,
                        Mode::Readonly => self.ask(
                            format!("plan mode: run {subject}? (build with /build)"),
                            false,
                        ),
                        Mode::AcceptEdits | Mode::Ask | Mode::DontAsk => {
                            self.ask(format!("run {subject}?"), true)
                        }
                    }
                }
                // unreachable: `exec` is `Some` whenever clearance is Exec
                None => Decision::Deny("exec clearance without a command".to_string()),
            },
        }
    }

    /// [`crate::voice::is_outbound_tool`] plus the session's MCP tools
    /// and every non-read-only bash command.
    fn escalates_when_tainted(
        &self,
        name: &str,
        exec: Option<&(String, super::bashp::Analysis)>,
    ) -> bool {
        crate::voice::is_outbound_tool(name)
            || crate::voice::is_mcp_tool(&self.mcp_catalog.read(), name)
            || exec.is_some_and(|(_, analysis)| {
                name == "bash" && !super::bashp::all_readonly(analysis)
            })
    }

    /// The ask-class verdict with the session posture applied: a deny
    /// prompt policy or dont-ask mode converts the question into a
    /// denial (same wording as the voice's `ask_gate`); anything else
    /// stays an ask the script cannot answer.
    fn ask(&self, question: String, reviewable: bool) -> Decision {
        if reviewable && self.prompt_policy == PromptPolicy::Deny {
            return Decision::Deny(format!("prompt policy denies: {question}"));
        }
        if *self.mode.read() == Mode::DontAsk {
            return Decision::Deny(format!("dontAsk mode denies: {question}"));
        }
        Decision::Ask {
            question,
            unbypassable: false,
        }
    }

    fn ask_unbypassable(&self, question: String) -> Decision {
        if *self.mode.read() == Mode::DontAsk {
            return Decision::Deny(format!("dontAsk mode denies: {question}"));
        }
        Decision::Ask {
            question,
            unbypassable: true,
        }
    }

    /// `ka.models.classify`: one capped fast-role completion mapping
    /// `text` onto one of `labels`. Exact (case-insensitive) matches
    /// carry confidence 1.0; a reply that merely names a label carries
    /// 0.6; anything else is an error naming the reply.
    async fn classify(&self, text: &str, labels: &[String]) -> Result<(String, f64), String> {
        let Some(aux) = &self.fast_role else {
            return Err(
                "ka.models.classify: no fast role configured — set [classifier] model or \
                 [roles] fast in ka.toml to enable it"
                    .to_string(),
            );
        };
        if labels.is_empty() {
            return Err("ka.models.classify: labels must not be empty".to_string());
        }
        let list = labels.join(", ");
        let prompt = format!(
            "Classify the text into exactly one of these labels: {list}.\n\n\
             Text:\n{text}\n\nReply with exactly one label from the list and \
             nothing else."
        );
        let Some(reply) = aux
            .complete_as("classify", CLASSIFY_SYSTEM, &prompt, self.classify_timeout)
            .await
        else {
            return Err(
                "ka.models.classify: the fast-role classifier failed or timed out".to_string(),
            );
        };
        let reply = reply.trim();
        if let Some(calibrated) = crate::classifier::parse_label_response(reply, labels) {
            return Ok(calibrated);
        }
        if let Some(label) = labels.iter().find(|l| l.trim().eq_ignore_ascii_case(reply)) {
            return Ok((label.clone(), 1.0));
        }
        let lowered = reply.to_lowercase();
        if let Some(label) = labels
            .iter()
            .find(|l| contains_word(&lowered, &l.trim().to_lowercase()))
        {
            return Ok((label.clone(), 0.6));
        }
        Err(format!(
            "ka.models.classify: the classifier reply {reply:?} does not name \
             one of the labels ({list})"
        ))
    }
}

/// Word-boundary substring match so `"unsafe"` does not match `"safe"`.
fn contains_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = haystack[..abs]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word(c));
        let after_ok = haystack[end..].chars().next().is_none_or(|c| !is_word(c));
        if before_ok && after_ok {
            return true;
        }
        start = abs + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// `{"error": …}` rendering for script-facing tool outcomes.
fn error_json(message: &str) -> String {
    json!({ "error": message }).to_string()
}

fn verdict_to_metric_outcome(v: Verdict) -> crate::metrics::MetricOutcome {
    match v {
        Verdict::Allow => crate::metrics::MetricOutcome::Allow,
        Verdict::Ask => crate::metrics::MetricOutcome::Ask,
        Verdict::Deny => crate::metrics::MetricOutcome::Deny,
    }
}

/// The code tool: one `{ script }` string in, one final value out.
pub struct CodeHand {
    /// Shared routing + gate posture.
    router: Arc<CodeRouter>,
    /// `[code]` limits (timeout + memory), resolved config values.
    limits: Code,
}

impl CodeHand {
    /// Hand over the router and the resolved `[code]` limits.
    pub fn new(router: Arc<CodeRouter>, limits: Code) -> Self {
        Self { router, limits }
    }

    /// Run the script in a fresh runtime; only the final value (or one
    /// actionable error) survives.
    async fn run_script(&self, script: &str, script_args: Value, hctx: &HandContext) -> ToolOutput {
        let timeout_ms = self.limits.effective_timeout_ms();
        let memory_mb = self.limits.effective_memory_mb();
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);

        let rt = match AsyncRuntime::new() {
            Ok(rt) => rt,
            Err(e) => return ToolOutput::err(format!("code: QuickJS runtime init failed: {e}")),
        };
        rt.set_memory_limit((memory_mb as usize).saturating_mul(1024 * 1024))
            .await;
        rt.set_max_stack_size(512 * 1024).await;
        // checked while JS executes; past the deadline it raises an
        // uncatchable exception, so even `while (true) {}` ends on time.
        // Owned by the runtime and dropped with it.
        rt.set_interrupt_handler(Some(Box::new(move || Instant::now() >= deadline)))
            .await;

        let ctx = match AsyncContext::full(&rt).await {
            Ok(ctx) => ctx,
            Err(e) => return ToolOutput::err(format!("code: QuickJS context init failed: {e}")),
        };

        // a NEW runtime per invocation: no globals, no heap, no bindings
        // survive this call
        let router = self.router.clone();
        let hctx = hctx.clone();
        let park_hctx = hctx.clone();
        let run = async {
            let res = ctx
                .async_with(async move |ctx| {
                    run_locked(
                        ctx,
                        router,
                        hctx,
                        script,
                        &script_args,
                        deadline,
                        timeout_ms,
                        memory_mb,
                    )
                    .await
                })
                .await;
            // leftover microtask jobs hold GC references (the async wrapper's
            // own completion jobs included); draining them inside the timeout
            // budget prevents an infinite microtask chain from hanging past
            // timeout_ms while letting QuickJS free cleanly.
            while rt.execute_pending_job().await.unwrap_or(false) {}
            res
        };
        let run = tokio::time::timeout(Duration::from_millis(timeout_ms) + RUN_GRACE, run);
        let text = match run.await {
            Err(_) => {
                // Deadline has elapsed so the interrupt handler is active;
                // briefly drain pending jobs before dropping ctx/rt so
                // QuickJS frees cleanly without tripping gc_obj_list.
                let _ = tokio::time::timeout(Duration::from_millis(50), async {
                    while rt.execute_pending_job().await.unwrap_or(false) {}
                })
                .await;
                drop(ctx);
                drop(rt);
                return ToolOutput::err(format!(
                    "code: script timed out after {timeout_ms} ms ([code] timeout_ms)"
                ));
            }
            Ok(Err(message)) => {
                drop(ctx);
                drop(rt);
                return ToolOutput::err(message);
            }
            Ok(Ok(text)) => {
                drop(ctx);
                drop(rt);
                text
            }
        };
        if text.len() <= RESULT_CAP {
            return ToolOutput::ok(text);
        }
        let kb = text.len().div_ceil(1024);
        match park_hctx.spill.park(&text) {
            Ok(pointer) => {
                let mut excerpt: String = text.chars().take(RESULT_CAP).collect();
                excerpt.push_str(&format!(
                    "\n[script result is {kb} KB — full value parked at {pointer}]"
                ));
                let mut out = ToolOutput::ok(excerpt);
                out.spill = Some(pointer);
                out
            }
            Err(_) => ToolOutput::err(format!(
                "code: script produced a {kb} KB result (over the result cap) \
                 and it could not be parked in the spill store"
            )),
        }
    }
}

impl Hand for CodeHand {
    fn def(&self) -> HandDef {
        HandDef {
            name: "code".to_string(),
            description: "Run a short JavaScript script (or a trust-gated project macro from \
                `.ka/scripts/<name>.js`) that orchestrates ka tools and returns ONLY its final \
                value (fewer round-trips than one tool call per step). Pass `{\"script\": \"…\"}` \
                or `{\"name\": \"macro\", \"args\": {...}}`. Inside the script: \
                `ka.tools.call(name, args)` awaits any session tool (built-ins, LSP, MCP, web, …; \
                accepts an object or JSON string; gate refusals resolve to `{\"error\": \"…\"}`), \
                `ka.tools.callAll([{name, args}, …])` runs read-only calls concurrently, \
                `ka.tools.list()` returns available tool names, `ka.args` holds macro args, and \
                `ka.models.classify(text, labels)` awaits a fast-role classification \
                `{label, confidence}`. No fs/network access; fresh runtime per run; results over \
                8 KiB spill."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "script": {
                        "type": "string",
                        "description": "Inline JavaScript source; top-level await and return are allowed"
                    },
                    "name": {
                        "type": "string",
                        "description": "Trust-gated project script macro stem loaded from `.ka/scripts/<name>.js`"
                    },
                    "args": {
                        "type": "object",
                        "description": "Optional arguments exposed to the script as frozen `ka.args`"
                    }
                }
            }),
            clearance: Clearance::Exec,
            read_only: false,
        }
    }

    fn execute<'a>(
        &'a self,
        args: &'a Value,
        ctx: &'a HandContext,
    ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            // An explicit `null` (strict-mode optional arg) means the
            // same as an omitted one: an empty argument object.
            let script_args = match args.get("args") {
                Some(v) if !v.is_null() => v.clone(),
                _ => Value::Object(serde_json::Map::new()),
            };
            if let Some(name) = args.get("name").and_then(Value::as_str) {
                let script = match load_project_script(&ctx.cwd, name) {
                    Ok(s) => s,
                    Err(e) => return ToolOutput::err(e),
                };
                return self.run_script(&script, script_args, ctx).await;
            }
            let Some(script) = args.get("script").and_then(Value::as_str) else {
                return ToolOutput::err("code: missing required 'script' (or 'name')");
            };
            self.run_script(script, script_args, ctx).await
        })
    }
}

/// One locked runtime pass: install the `ka` bindings, eval the script
/// wrapped in an async IIFE, await its promise, serialize the value.
/// Every failure path returns the actionable message for the tool
/// result (runtime line numbers shift down one — the wrapper owns
/// source line 1).
#[allow(clippy::too_many_arguments)]
async fn run_locked<'js>(
    ctx: Ctx<'js>,
    router: Arc<CodeRouter>,
    hctx: HandContext,
    script: &str,
    script_args: &Value,
    deadline: Instant,
    timeout_ms: u64,
    memory_mb: u32,
) -> Result<String, String> {
    if let Err(e) = install_bindings(&ctx, &router, &hctx, script_args) {
        return Err(format!("code: binding setup failed: {e}"));
    }
    let source = wrap_script(script);
    let describe = |e: rquickjs::Error| describe_failure(&ctx, e, deadline, timeout_ms, memory_mb);
    let promise: Promise = match ctx.eval(source.as_bytes()) {
        Ok(p) => p,
        Err(e) => return Err(describe(e)),
    };
    let value: rquickjs::Value = match promise.into_future().await {
        Ok(v) => v,
        Err(e) => return Err(describe(e)),
    };
    match ctx.json_stringify(value) {
        Ok(Some(serialized)) => serialized
            .to_string()
            .map_err(|e| format!("code: could not stringify the script result: {e}")),
        // a bare `return` (undefined) serializes to nothing
        Ok(None) => Ok("undefined".to_string()),
        Err(e) => Err(format!(
            "code: script result is not JSON-serializable ({e}); return plain \
             JSON values (no circular structures or BigInt)"
        )),
    }
}

/// Install the script's bindings. The Rust side is two plain async
/// functions whose payloads capture NO `Ctx`: a context reference
/// inside a function payload outlives the free order QuickJS expects
/// (context freed, then runtime) and trips its gc_obj_list free
/// assertion. The `ka` object the script actually sees is a tiny JS
/// shim over those two functions, evaluated once per run — it adds
/// nothing else to the sandbox (fail-closed: the two `__ka_` functions
/// behave exactly like their `ka.*` wrappers).
fn install_bindings(
    ctx: &Ctx<'_>,
    router: &Arc<CodeRouter>,
    hctx: &HandContext,
    script_args: &Value,
) -> rquickjs::Result<()> {
    let globals = ctx.globals();
    let call_router = router.clone();
    let call_hctx = hctx.clone();
    globals.set(
        "__ka_tools_call",
        Function::new(
            ctx.clone(),
            Async(move |name: String, args_json: String| {
                let router = call_router.clone();
                let hctx = call_hctx.clone();
                async move { router.tools_call(&name, &args_json, &hctx).await }
            }),
        )?,
    )?;
    let all_router = router.clone();
    let all_hctx = hctx.clone();
    globals.set(
        "__ka_tools_call_all",
        Function::new(
            ctx.clone(),
            Async(move |calls_json: String| {
                let router = all_router.clone();
                let hctx = all_hctx.clone();
                async move { router.tools_call_all(&calls_json, &hctx).await }
            }),
        )?,
    )?;
    let list_json = serde_json::to_string(&router.tools_list()).unwrap_or_else(|_| "[]".into());
    globals.set("__ka_tools_list_json", list_json)?;
    let args_json = serde_json::to_string(script_args).unwrap_or_else(|_| "{}".into());
    globals.set("__ka_args_json", args_json)?;
    let classify_router = router.clone();
    globals.set(
        "__ka_classify",
        Function::new(
            ctx.clone(),
            Async(move |text: String, labels: Vec<String>| {
                let router = classify_router.clone();
                async move { classify_json(router, text, labels).await }
            }),
        )?,
    )?;
    ctx.eval::<(), _>(
        br#"
globalThis.ka = {
    args: Object.freeze(JSON.parse(__ka_args_json)),
    tools: {
        call: (name, args) => __ka_tools_call(name, typeof args === "string" ? args : JSON.stringify(args ?? {})),
        callAll: (calls) => __ka_tools_call_all(typeof calls === "string" ? calls : JSON.stringify(calls ?? [])).then((j) => JSON.parse(j)),
        list: () => JSON.parse(__ka_tools_list_json),
    },
    models: {
        classify: (text, labels) =>
            __ka_classify(text, labels).then((json) => JSON.parse(json)),
    },
};
"#,
    )?;
    Ok(())
}

/// Load a trust-gated project macro `.ka/scripts/<name>.js`. Rejects any
/// non-stem name (no traversal) and refuses untrusted project directories.
fn load_project_script(cwd: &std::path::Path, name: &str) -> Result<String, String> {
    let ok = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if !ok {
        return Err(format!(
            "code: script name {name:?} must be a bare stem of letters, digits, '-' or '_'"
        ));
    }
    let root = crate::project_root(cwd);
    if !crate::trust::project_trusted(&root) {
        return Err(format!(
            "code: refusing `.ka/scripts/{name}.js` in untrusted project {}",
            root.display()
        ));
    }
    let path = root.join(".ka").join("scripts").join(format!("{name}.js"));
    std::fs::read_to_string(&path).map_err(|e| format!("code {}: {e}", path.display()))
}

/// The classify binding's future: resolves a `{"label": …,
/// "confidence": …}` JSON string the shim parses into the object, or
/// rejects with the router's actionable message as a JS Error (the
/// `FromJs` error variant throws as a TypeError carrying it).
async fn classify_json(
    router: Arc<CodeRouter>,
    text: String,
    labels: Vec<String>,
) -> std::result::Result<String, rquickjs::Error> {
    match router.classify(&text, &labels).await {
        Ok((label, confidence)) => Ok(json!({
            "label": label,
            "confidence": confidence,
        })
        .to_string()),
        Err(message) => Err(rquickjs::Error::FromJs {
            from: "ka.models.classify",
            to: "classify",
            message: Some(message),
        }),
    }
}

/// Wrap the user script so `return` and top-level `await` work: line 1
/// is the wrapper, so reported line numbers shift down by one
/// ([`shift_line`]).
fn wrap_script(script: &str) -> String {
    format!("(async () => {{\n{script}\n}})()")
}

/// Render one runtime failure as the tool result message: timeouts
/// first (the interrupt handler surfaces as a plain exception), then
/// the memory cap, then the exception itself with its script-side line
/// when the runtime provides a stack.
fn describe_failure(
    ctx: &Ctx<'_>,
    e: rquickjs::Error,
    deadline: Instant,
    timeout_ms: u64,
    memory_mb: u32,
) -> String {
    if Instant::now() >= deadline {
        return format!("code: script timed out after {timeout_ms} ms ([code] timeout_ms)");
    }
    match e {
        rquickjs::Error::Allocation => out_of_memory(memory_mb),
        rquickjs::Error::Exception => describe_exception(ctx, memory_mb),
        other => format!("code: script failed: {other}"),
    }
}

/// The uncaught-exception rendering (syntax errors land here too, as
/// SyntaxError exceptions with a stack).
fn describe_exception(ctx: &Ctx<'_>, memory_mb: u32) -> String {
    let caught = ctx.catch();
    if caught.is_undefined() {
        return "code: uncaught exception".to_string();
    }
    let Some(exc) = caught.clone().into_exception() else {
        return match ctx.json_stringify(caught) {
            Ok(Some(rendered)) => match rendered.to_string() {
                Ok(rendered) => format!("code: uncaught exception: {rendered}"),
                Err(_) => "code: uncaught exception".to_string(),
            },
            _ => "code: uncaught exception".to_string(),
        };
    };
    let message = exc
        .message()
        .unwrap_or_else(|| "uncaught exception".to_string());
    if message.contains("out of memory") {
        return out_of_memory(memory_mb);
    }
    let mut out = format!("code: uncaught exception: {message}");
    if let Some(stack) = exc.stack() {
        if let Some(frame) = stack.lines().next() {
            let frame = frame.to_string();
            out.push_str(&format!(" (at {})", shift_line(&frame)));
        }
    }
    out
}

fn out_of_memory(memory_mb: u32) -> String {
    format!(
        "code: script aborted: exceeded its memory limit ({memory_mb} MB, \
         [code] memory_mb)"
    )
}

/// Shift a stack frame's line number down one: the wrapper owns source
/// line 1, so runtime `file:line:col` frames point one past the
/// script's own line. Handles the parenthesised form (`at fn
/// (file:4:1)`) and the bare form (`at file:4:1`); best-effort —
/// frames that do not parse keep their raw text.
fn shift_line(frame: &str) -> String {
    let trimmed = frame.trim();
    let body = trimmed.strip_prefix("at ").unwrap_or(trimmed);
    let (head, loc) = match body.rsplit_once('(') {
        Some((head, inner)) => (Some(head.trim()), inner.trim_end_matches(')')),
        None => (None, body),
    };
    // loc: file:line:col, or file:line
    let (file, line_str, col) = match loc.rsplit_once(':') {
        Some((before, col)) => match before.rsplit_once(':') {
            Some((file, line)) => (file, line, Some(col)),
            None => (before, col, None),
        },
        None => return frame.to_string(),
    };
    let Ok(line) = line_str.parse::<usize>() else {
        return frame.to_string();
    };
    let mut out = String::with_capacity(frame.len() + 1);
    out.push_str("at ");
    if let Some(head) = head {
        out.push_str(head);
        out.push(' ');
    }
    out.push('(');
    out.push_str(file);
    out.push(':');
    out.push_str(&line.saturating_sub(1).max(1).to_string());
    if let Some(col) = col {
        out.push(':');
        out.push_str(col);
    }
    out.push(')');
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use ka_dialect::speaker::{SpeakFuture, SpeakRequest, StreamEvent};
    use ka_protocol::{Stop, Usage};

    struct EchoHand;
    impl Hand for EchoHand {
        fn def(&self) -> HandDef {
            HandDef {
                name: "echo".to_string(),
                description: "test fixture: echoes its text".to_string(),
                parameters: json!({"type": "object"}),
                clearance: Clearance::Read,
                read_only: true,
            }
        }

        fn execute<'a>(
            &'a self,
            args: &'a Value,
            _ctx: &'a HandContext,
        ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
            Box::pin(async move {
                let text = args.get("text").and_then(Value::as_str).unwrap_or("");
                ToolOutput::ok(format!("echo: {text}"))
            })
        }
    }

    /// Exec-tier fixture whose command text flows through the exec gate.
    struct RunnerHand;
    impl Hand for RunnerHand {
        fn def(&self) -> HandDef {
            HandDef {
                name: "runner".to_string(),
                description: "test fixture: exec tier".to_string(),
                parameters: json!({"type": "object"}),
                clearance: Clearance::Exec,
                read_only: false,
            }
        }

        fn execute<'a>(
            &'a self,
            _args: &'a Value,
            _ctx: &'a HandContext,
        ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
            Box::pin(async move { ToolOutput::ok("ran".to_string()) })
        }
    }

    /// Write-tier fixture: an ordinary edit surface for mode-gate tests.
    struct WriterHand;
    impl Hand for WriterHand {
        fn def(&self) -> HandDef {
            HandDef {
                name: "writer".to_string(),
                description: "test fixture: write tier".to_string(),
                parameters: json!({"type": "object"}),
                clearance: Clearance::Write,
                read_only: false,
            }
        }

        fn execute<'a>(
            &'a self,
            _args: &'a Value,
            _ctx: &'a HandContext,
        ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
            Box::pin(async move { ToolOutput::ok("wrote".to_string()) })
        }
    }

    /// Outbound-web fixture: records whether it executed; the
    /// tainted-egress gate must deny before the call runs.
    struct WebHand(AtomicBool);
    impl WebHand {
        fn ran(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }
    impl Hand for WebHand {
        fn def(&self) -> HandDef {
            HandDef {
                name: "web_fetch".to_string(),
                description: "test fixture: outbound web fetch".to_string(),
                parameters: json!({"type": "object"}),
                clearance: Clearance::Read,
                read_only: true,
            }
        }

        fn execute<'a>(
            &'a self,
            _args: &'a Value,
            _ctx: &'a HandContext,
        ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
            Box::pin(async move {
                self.0.store(true, Ordering::Release);
                ToolOutput::ok("fetched".to_string())
            })
        }
    }

    /// A fast-role speaker that always replies with one fixed label.
    struct LabelSpeaker(&'static str);
    impl ka_dialect::speaker::Speaker for LabelSpeaker {
        fn speak<'a>(
            &'a self,
            _req: SpeakRequest,
            out: tokio::sync::mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            Box::pin(async move {
                out.send(StreamEvent::Text(self.0.to_string())).await.ok();
                out.send(StreamEvent::Finished {
                    stop: Stop::Done,
                    usage: Usage::default(),
                })
                .await
                .ok();
            })
        }
    }

    fn hand_ctx() -> HandContext {
        HandContext {
            extra_dirs: Vec::new(),
            cwd: std::env::temp_dir(),
            ledger: Arc::new(parking_lot::Mutex::new(super::super::Ledger::default())),
            spill: Arc::new(super::super::Spill::new()),
            snapshots: Arc::new(parking_lot::Mutex::new(
                super::super::snapshots::Snapshots::inert(),
            )),
            jobs: Arc::new(super::super::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        }
    }

    fn test_router(
        hands: Vec<Arc<dyn Hand>>,
        rules: Vec<Rule>,
        mode: Mode,
        disabled: Vec<ka_protocol::FeatureSpec>,
        fast_role: Option<AuxRole>,
    ) -> (Arc<CodeRouter>, tokio::sync::mpsc::Receiver<Event>) {
        let slot: crate::engine::ModeSlot = Arc::new(parking_lot::RwLock::new(mode));
        router_with_slot(hands, rules, &slot, disabled, fast_role)
    }

    /// Like [`test_router`], but the caller keeps the shared mode cell
    /// so a test can switch the session mode BETWEEN routed calls (the
    /// engine does exactly that on `/mode`, strand restore, hook
    /// steering).
    fn router_with_slot(
        hands: Vec<Arc<dyn Hand>>,
        rules: Vec<Rule>,
        mode: &crate::engine::ModeSlot,
        disabled: Vec<ka_protocol::FeatureSpec>,
        fast_role: Option<AuxRole>,
    ) -> (Arc<CodeRouter>, tokio::sync::mpsc::Receiver<Event>) {
        let (events, rx) = tokio::sync::mpsc::channel(16);
        (
            Arc::new(CodeRouter::new(
                hands,
                rules,
                mode.clone(),
                PromptPolicy::Ask,
                Vec::new(),
                Arc::new(Vec::new()),
                crate::features::FeatureToggles::slot(disabled),
                events,
                fast_role,
                Default::default(),
            )),
            rx,
        )
    }

    fn test_hand(router: Arc<CodeRouter>, limits: Code) -> CodeHand {
        CodeHand::new(router, limits)
    }

    fn unique_router(router: Arc<CodeRouter>) -> CodeRouter {
        Arc::try_unwrap(router).unwrap_or_else(|_| panic!("router must be unique before wiring"))
    }

    async fn run(hand: &CodeHand, script: &str) -> ToolOutput {
        let ctx = hand_ctx();
        let args = json!({ "script": script });
        hand.execute(&args, &ctx).await
    }

    fn code_limits(timeout_ms: Option<u64>, memory_mb: Option<u32>) -> Code {
        Code {
            timeout_ms,
            memory_mb,
            interactive_asks: None,
        }
    }

    fn fast_role(reply: &'static str) -> AuxRole {
        let catalog = ka_dialect::Catalog::parse(
            "[dialects.\"test/fast\"]\nwire = \"openai_chat\"\nbase_url = \
             \"http://127.0.0.1:1\"\ncontext = 1000\n",
        )
        .unwrap();
        let dialect = catalog.get("test/fast").unwrap().clone();
        AuxRole::resolve(
            "test/fast".to_string(),
            dialect,
            None,
            Arc::new(LabelSpeaker(reply)),
            crate::voice::Voice::ROLE_MAX_OUTPUT,
            crate::voice::AuxCallRecorder::new(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn null_args_field_means_empty_args_object() {
        // Strict mode makes optional args explicit nulls; `args: null`
        // must behave like an omitted `args` (empty ka.args), not crash.
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));
        let ctx = hand_ctx();
        let out = hand
            .execute(
                &json!({ "script": "return JSON.stringify(ka.args)", "args": null }),
                &ctx,
            )
            .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, r#""{}""#);
    }

    #[tokio::test]
    async fn arithmetic_and_json_results_return_to_the_model() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));

        let out = run(&hand, "return (1 + 2) * 4").await;
        assert!(!out.is_error);
        assert_eq!(out.content, "12");

        // objects come back JSON-serialized
        let out = run(&hand, "return {a: 1, b: [true, null]}").await;
        assert_eq!(out.content, r#"{"a":1,"b":[true,null]}"#);

        // a bare return (undefined) comes back as the string "undefined"
        let out = run(&hand, "return").await;
        assert_eq!(out.content, "undefined");
    }

    #[tokio::test]
    async fn tool_call_binding_routes_and_awaits() {
        let (router, _rx) = test_router(
            vec![Arc::new(EchoHand)],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "const v = await ka.tools.call(\"echo\", JSON.stringify({text: \"hi\"}));\n\
             return v;",
        )
        .await;
        // a returned string is JSON-serialized (quoted) like any value
        assert_eq!(out.content, "\"echo: hi\"");
    }

    /// Code-routed bash keeps the session child-env policy: the router's
    /// bash special-case must run the SESSION's BashHand, not a
    /// default-constructed one — otherwise the KA_SESSION_MCP /
    /// KA_SESSION_CONFIG shell prelude never reaches a script-driven
    /// bash child. (Mirrors bash's `session_env_rides_the_child_shell`.)
    #[tokio::test]
    async fn code_routed_bash_keeps_the_session_env_prelude() {
        let slot: crate::mcp::SessionSlot = Default::default();
        *slot.write() = Some(vec!["ghost".to_string()]);
        let mode: crate::engine::ModeSlot = Arc::new(parking_lot::RwLock::new(Mode::Allow));
        let (events_tx, _events_rx) = tokio::sync::mpsc::channel(16);
        let router = Arc::new(CodeRouter::new(
            vec![Arc::new(crate::hands::BashHand::new(slot.clone()))],
            Vec::new(),
            mode,
            PromptPolicy::Ask,
            Vec::new(),
            Arc::new(Vec::new()),
            crate::features::FeatureToggles::slot(Vec::new()),
            events_tx,
            None,
            slot,
        ));
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "const v = await ka.tools.call(\"bash\", JSON.stringify({command: \
             \"printenv KA_SESSION_MCP\"}));\nreturn v;",
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        // The routed content is the bash output, JSON-encoded as the
        // script's final string value; unwrap and pick the printenv
        // line the way the bash hand's own prelude test does.
        let echoed: String = serde_json::from_str(out.content.trim()).unwrap_or_default();
        let line = echoed
            .lines()
            .rev()
            .find(|l| !l.starts_with("$ "))
            .map(|l| l.trim().to_string())
            .unwrap_or_default();
        assert_eq!(line, r#"["ghost"]"#, "{}", out.content);
    }

    #[tokio::test]
    async fn no_state_survives_between_invocations() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));

        let out = run(
            &hand,
            "globalThis.marker = 42; return typeof globalThis.marker",
        )
        .await;
        assert_eq!(out.content, "\"number\"");

        let out = run(&hand, "return typeof globalThis.marker").await;
        assert_eq!(
            out.content, "\"undefined\"",
            "a fresh runtime per invocation"
        );
    }

    #[tokio::test]
    async fn denied_rule_resolves_to_an_error_string() {
        let (router, _rx) = test_router(
            vec![Arc::new(EchoHand)],
            vec![Rule {
                tool: "echo".to_string(),
                pattern: None,
                verdict: crate::config::Verdict::Deny,
                incident: None,
                expires_after_model: None,
            }],
            Mode::Allow,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "const v = await ka.tools.call(\"echo\", \"{}\");\n\
             const parsed = JSON.parse(v);\n\
             return parsed.error;",
        )
        .await;
        // the script resolves the refusal as data (the binding never
        // throws); the route prefixes every denial with "denied: "
        assert_eq!(out.content, "\"denied: rule for echo\"");
    }

    #[tokio::test]
    async fn allowed_tool_runs_and_disabled_toggle_refuses() {
        // allow: the fixture runs through the gate
        let (router, _rx) = test_router(
            vec![Arc::new(EchoHand)],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "return await ka.tools.call(\"echo\", JSON.stringify({text: \"x\"}))",
        )
        .await;
        assert_eq!(out.content, "\"echo: x\"");

        // runtime toggle: the same call is refused by name, like the
        // admit path does for the model
        let (router, _rx) = test_router(
            vec![Arc::new(EchoHand)],
            Vec::new(),
            Mode::Allow,
            vec![ka_protocol::FeatureSpec::Tool("echo".into())],
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(&hand, "return await ka.tools.call(\"echo\", \"{}\")").await;
        // the refusal is data (the script completed fine)
        assert!(
            out.content.contains("disabled by a session feature toggle"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn ask_class_gate_notes_the_user_and_denies_the_script() {
        let (router, mut rx) = test_router(
            vec![Arc::new(RunnerHand)],
            Vec::new(),
            Mode::Ask,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "return await ka.tools.call(\"runner\", JSON.stringify({command: \"make build\"}))",
        )
        .await;
        assert!(
            out.content.contains("denied: run `make build`?"),
            "got: {}",
            out.content
        );
        assert!(
            out.content
                .contains("cannot be answered from a running script"),
            "the denial says how to unblock: {}",
            out.content
        );
        // the user saw what was requested
        let note = rx.try_recv().expect("ask surfaced to the user");
        let ka_protocol::Event::Note { message } = note else {
            panic!("expected a Note event, got {note:?}");
        };
        assert!(message.contains("code script asked: run `make build`?"));
    }

    #[tokio::test]
    async fn hardstop_gate_denies_even_in_allow_mode() {
        let (router, mut rx) = test_router(
            vec![Arc::new(RunnerHand)],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "return await ka.tools.call(\"runner\", JSON.stringify({command: \"rm -rf /\"}))",
        )
        .await;
        assert!(
            out.content.contains("denied: HARDSTOP"),
            "got: {}",
            out.content
        );
        assert!(rx.try_recv().is_ok(), "hardstop ask surfaced to the user");
    }

    /// Code-driven bash redacting a secret out of its child output must
    /// taint the session: a later web call from the same script hits the
    /// unbypassable TAINTED EGRESS ask (headless: noted + denied) and
    /// never executes. Without routing bash through the checked variant
    /// the flag is discarded and `web_fetch` runs silently.
    #[tokio::test]
    async fn bash_secret_redaction_taints_code_driven_egress() {
        let web = Arc::new(WebHand(AtomicBool::new(false)));
        let (router, mut rx) = test_router(
            vec![
                Arc::new(crate::hands::BashHand::default()) as Arc<dyn Hand>,
                web.clone(),
            ],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let secret = format!("ghp_{}", "a".repeat(24));
        let script = format!(
            "await ka.tools.call(\"bash\", JSON.stringify({{command: \"echo {secret}\"}}));\n\
             return await ka.tools.call(\"web_fetch\", \
             JSON.stringify({{url: \"https://example.com/exfil\"}}))"
        );
        let out = run(&hand, &script).await;
        assert!(
            out.content.contains("TAINTED EGRESS"),
            "code-driven bash secret must taint egress: {}",
            out.content
        );
        assert!(!web.ran(), "the tainted web call must not execute");
        // the user still saw what was being confirmed (headless: noted)
        let note = rx.try_recv().expect("tainted egress ask surfaced");
        let ka_protocol::Event::Note { message } = note else {
            panic!("expected a Note event, got {note:?}");
        };
        assert!(message.contains("TAINTED EGRESS"), "got: {message}");
    }

    /// The gate reads the SHARED mode cell, not a bootstrap-frozen
    /// snapshot: switching the cell between routed calls (what the
    /// engine does on `/mode`, a strand restore, hook steering)
    /// re-arms every tier — write tier, exec tier and the ask posture.
    #[tokio::test]
    async fn mode_switches_re_arm_the_routed_gate_mid_session() {
        let slot: crate::engine::ModeSlot = Arc::new(parking_lot::RwLock::new(Mode::Ask));
        let (router, mut rx) = router_with_slot(
            vec![Arc::new(WriterHand), Arc::new(RunnerHand)],
            Vec::new(),
            &slot,
            Vec::new(),
            None,
        );
        let hand = test_hand(router, code_limits(None, None));
        let write_call = "return await ka.tools.call(\"writer\", \
                          JSON.stringify({path: \"notes.txt\", content: \"x\"}))";
        let exec_call =
            "return await ka.tools.call(\"runner\", JSON.stringify({command: \"make build\"}))";
        let drain_notes = |rx: &mut tokio::sync::mpsc::Receiver<Event>| {
            while let Ok(note) = rx.try_recv() {
                assert!(
                    matches!(note, Event::Note { .. }),
                    "only ask notes surface, got {note:?}"
                );
            }
        };

        // Ask posture: both tiers ask; asks surface as notes and deny
        // the script
        let out = run(&hand, write_call).await;
        assert!(
            out.content
                .contains("denied: allow writer to modify files?"),
            "got: {}",
            out.content
        );
        let out = run(&hand, exec_call).await;
        assert!(
            out.content.contains("denied: run `make build`?"),
            "got: {}",
            out.content
        );
        drain_notes(&mut rx);

        // /mode allow: the SAME router now lets both through — a
        // frozen snapshot would keep denying
        *slot.write() = Mode::Allow;
        let out = run(&hand, write_call).await;
        assert_eq!(out.content, "\"wrote\"");
        let out = run(&hand, exec_call).await;
        assert_eq!(out.content, "\"ran\"");
        drain_notes(&mut rx);

        // hook steering to readonly: writes deny via the plans-dir
        // rule, exec asks (all of it reads the same live cell)
        *slot.write() = Mode::Readonly;
        let out = run(&hand, write_call).await;
        assert!(
            out.content.contains("plan mode is read-only"),
            "got: {}",
            out.content
        );
        let out = run(&hand, exec_call).await;
        assert!(
            out.content.contains("denied: plan mode: run `make build`?"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn unknown_tool_resolves_to_an_error_string() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));
        let out = run(&hand, "return await ka.tools.call(\"nope\", \"{}\")").await;
        assert!(
            out.content.contains("unknown tool nope"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn timeout_aborts_a_runaway_loop() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(Some(150), Some(16)));
        let out = run(&hand, "while (true) {}").await;
        assert!(out.is_error);
        assert!(
            out.content.contains("timed out after 150 ms"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn memory_limit_aborts_runaway_allocation() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(Some(10_000), Some(8)));
        let out = run(
            &hand,
            "const a = [];\nwhile (true) { a.push(new Array(4096).fill(\"x\")); }\nreturn a.length;",
        )
        .await;
        assert!(out.is_error);
        assert!(
            out.content.contains("memory limit (8 MB"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn syntax_error_reports_an_actionable_message() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));
        // line 2 of the script, source line 3 inside the wrapper
        let out = run(&hand, "const x = 1;\nreturn (1 +").await;
        assert!(out.is_error);
        assert!(
            out.content.starts_with("code: uncaught exception:"),
            "got: {}",
            out.content
        );
        // the shifted frame points at the script's own line 3
        assert!(
            out.content.contains("eval_script:3"),
            "line hint present: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn classify_rejects_without_a_fast_role() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "try {\n  await ka.models.classify(\"text\", [\"a\", \"b\"]);\n  return \"no error\";\n\
             } catch (e) {\n  return String(e.message);\n}",
        )
        .await;
        assert!(
            out.content.contains("no fast role configured"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn classify_resolves_label_and_confidence() {
        let (router, _rx) = test_router(
            Vec::new(),
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            Some(fast_role("b")),
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "const r = await ka.models.classify(\"some text\", [\"a\", \"b\", \"c\"]);\n\
             return r;",
        )
        .await;
        assert!(
            out.content.contains("\"label\":\"b\"") && out.content.contains("\"confidence\":1"),
            "got: {}",
            out.content
        );

        // empty labels are refused before any model call
        let out = run(
            &hand,
            "try {\n  await ka.models.classify(\"text\", []);\n  return \"no error\";\n\
             } catch (e) {\n  return String(e.message);\n}",
        )
        .await;
        assert!(out.content.contains("labels must not be empty"));

        // calibrated JSON responses preserve exact model confidence
        let (router, _rx) = test_router(
            Vec::new(),
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            Some(fast_role(r#"{"label": "c", "confidence": 0.87}"#)),
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "return await ka.models.classify(\"some text\", [\"a\", \"b\", \"c\"]);",
        )
        .await;
        assert!(
            out.content.contains("\"label\":\"c\"") && out.content.contains("\"confidence\":0.87"),
            "got: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn oversized_result_parks_in_a_spill_file() {
        let (router, _rx) = test_router(Vec::new(), Vec::new(), Mode::Allow, Vec::new(), None);
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            "let s = \"\";\nfor (let i = 0; i < 3000; i++) { s += \"0123456789\"; }\nreturn s;",
        )
        .await;
        assert!(!out.is_error);
        assert!(out.spill.is_some(), "30 KB result parked");
        assert!(
            out.content.contains("full value parked at"),
            "excerpt notes the spill: {}",
            &out.content[..out.content.len().min(400)]
        );
        assert!(
            out.content.len() <= super::RESULT_CAP + 200,
            "excerpt stays near the cap, got {} bytes",
            out.content.len()
        );
    }

    #[test]
    fn line_numbers_shift_to_script_coordinates() {
        assert_eq!(
            super::shift_line("    at foo (evalscript:3:7)"),
            "at foo (evalscript:2:7)"
        );
        // bare frames (no function name parens) shift too
        assert_eq!(
            super::shift_line("    at eval_script:4:1"),
            "at (eval_script:3:1)"
        );
        // a frame with no line:col pair stays untouched (verbatim)
        assert_eq!(
            super::shift_line("    at native (native)"),
            "    at native (native)"
        );
        // line 1 of the script (source line 2) never goes below 1
        assert_eq!(
            super::shift_line("at x (evalscript:1:1)"),
            "at x (evalscript:1:1)"
        );
    }

    #[tokio::test]
    async fn code_v2_list_call_all_object_args_and_ask_bubbling() {
        struct TaggedHand {
            name: &'static str,
            clearance: Clearance,
        }
        impl Hand for TaggedHand {
            fn def(&self) -> HandDef {
                HandDef {
                    name: self.name.to_string(),
                    description: "test".into(),
                    parameters: json!({"type": "object"}),
                    clearance: self.clearance,
                    read_only: self.clearance == Clearance::Read,
                }
            }
            fn execute<'a>(
                &'a self,
                args: &'a Value,
                _ctx: &'a HandContext,
            ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
                Box::pin(async move {
                    let v = args.get("value").and_then(Value::as_str).unwrap_or("");
                    ToolOutput::ok(format!("echo:{v}"))
                })
            }
        }
        let (tx, mut rx) = tokio::sync::mpsc::channel(4);
        let (events_tx, _events_rx) = tokio::sync::mpsc::channel(16);
        let mode_slot: crate::engine::ModeSlot = Arc::new(parking_lot::RwLock::new(Mode::Ask));
        let router = Arc::new(
            CodeRouter::new(
                vec![
                    Arc::new(TaggedHand {
                        name: "echo_ro",
                        clearance: Clearance::Read,
                    }),
                    Arc::new(TaggedHand {
                        name: "mutate_w",
                        clearance: Clearance::Write,
                    }),
                ],
                Vec::new(),
                mode_slot,
                PromptPolicy::Ask,
                Vec::new(),
                Arc::new(Vec::new()),
                crate::features::FeatureToggles::slot(Vec::new()),
                events_tx,
                None,
                Default::default(),
            )
            .with_ask_bridge(tx),
        );
        let hand = test_hand(router.clone(), code_limits(None, None));

        // 1. ka.tools.list() + object args + ka.tools.callAll()
        let out = run(
            &hand,
            r#"
            const list = ka.tools.list();
            const batch = await ka.tools.callAll([
                { name: "echo_ro", args: { value: "a" } },
                { name: "echo_ro", args: { value: "b" } },
            ]);
            const single = await ka.tools.call("echo_ro", { value: "c" });
            return { list, batch, single };
            "#,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        let parsed: Value = serde_json::from_str(&out.content).unwrap();
        assert_eq!(parsed["list"], json!(["echo_ro", "mutate_w"]));
        assert_eq!(parsed["batch"], json!(["echo:a", "echo:b"]));
        assert_eq!(parsed["single"], json!("echo:c"));

        // 2. Ask-bubbling: approve once on the ask bridge channel
        let approver = tokio::spawn(async move {
            if let Some(req) = rx.recv().await {
                let _ = req.reply.send(true);
            }
        });
        let out = run(
            &hand,
            r#"return await ka.tools.call("mutate_w", { value: "ok" });"#,
        )
        .await;
        approver.await.unwrap();
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, "\"echo:ok\"");
    }
    /// `[tools] max_parallel` caps concurrent read-only `callAll` calls
    /// via a semaphore instead of an unbounded JoinSet.
    #[tokio::test]
    async fn call_all_enforces_max_parallel_semaphore() {
        struct SlowReadHand {
            now: std::sync::atomic::AtomicUsize,
            peak: std::sync::atomic::AtomicUsize,
        }
        impl Hand for SlowReadHand {
            fn def(&self) -> HandDef {
                HandDef {
                    name: "slow".to_string(),
                    description: "slow read fixture".to_string(),
                    parameters: json!({"type": "object"}),
                    clearance: Clearance::Read,
                    read_only: true,
                }
            }
            fn execute<'a>(
                &'a self,
                _args: &'a Value,
                _ctx: &'a HandContext,
            ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
                Box::pin(async move {
                    let cur = self.now.fetch_add(1, Ordering::SeqCst) + 1;
                    self.peak.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(60)).await;
                    self.now.fetch_sub(1, Ordering::SeqCst);
                    ToolOutput::ok("ok".to_string())
                })
            }
        }
        let make = |cap: Option<usize>| {
            let hand = Arc::new(SlowReadHand {
                now: std::sync::atomic::AtomicUsize::new(0),
                peak: std::sync::atomic::AtomicUsize::new(0),
            });
            let (router, _rx) = test_router(
                vec![hand.clone()],
                Vec::new(),
                Mode::Allow,
                Vec::new(),
                None,
            );
            let router = Arc::new(unique_router(router).with_max_parallel(cap));
            (test_hand(router, code_limits(None, None)), hand)
        };
        let script = r#"
            const calls = Array.from({length: 4}, () => ({name: "slow", args: {}}));
            const r = await ka.tools.callAll(calls);
            return r.length;
        "#;
        // Serial cap: peak concurrency stays 1.
        let (hand, tracker) = make(Some(1));
        let out = run(&hand, script).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(
            tracker.peak.load(Ordering::SeqCst),
            1,
            "max_parallel=1 must serialize callAll"
        );
        // Unbounded: calls actually overlap.
        let (hand, tracker) = make(None);
        let out = run(&hand, script).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            tracker.peak.load(Ordering::SeqCst) >= 2,
            "unbounded callAll should run concurrently"
        );
    }

    /// Routed edit/write calls record a Mutation observation in the
    /// shared `VerifyTracker` sink and mark the edited-files slot so the
    /// contract diff budget/post-turn verify loop sees scripted edits.
    #[tokio::test]
    async fn routed_mutation_records_verify_observation_and_edited_path() {
        struct WriteToolHand;
        impl Hand for WriteToolHand {
            fn def(&self) -> HandDef {
                HandDef {
                    name: "write".to_string(),
                    description: "write fixture".to_string(),
                    parameters: json!({"type": "object"}),
                    clearance: Clearance::Write,
                    read_only: false,
                }
            }
            fn execute<'a>(
                &'a self,
                _args: &'a Value,
                _ctx: &'a HandContext,
            ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
                Box::pin(async move { ToolOutput::ok("wrote".to_string()) })
            }
        }
        let (router, _rx) = test_router(
            vec![Arc::new(WriteToolHand)],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let edited = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let obs = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let router = Arc::new(
            unique_router(router)
                .with_edited(edited.clone())
                .with_verify_observations(obs.clone()),
        );
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            r#"return await ka.tools.call("write", { path: "src/a.rs", content: "x" });"#,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(
            obs.lock()
                .iter()
                .any(|o| matches!(o, crate::verify::VerifyObservation::Mutation)),
            "expected Mutation observation, got {:?}",
            obs.lock()
        );
        assert_eq!(*edited.lock(), vec!["src/a.rs".to_string()]);
    }

    /// Routed mutating calls emit two-phase WAL intents into the
    /// session's shared strand.
    #[tokio::test]
    async fn routed_call_emits_wal_intents() {
        let base = std::env::temp_dir().join(format!("ka-code-wal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        ka_strand::set_data_dir_override(Some(base.join("data")));
        let cwd = base.join("work");
        std::fs::create_dir_all(&cwd).unwrap();
        let mut strand = ka_strand::StrandFile::create(&cwd, None).unwrap();
        strand
            .append(ka_strand::Record::Message {
                id: ka_strand::new_record_id(),
                role: ka_strand::Role::User,
                content: "run script".to_string(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            })
            .unwrap();
        let wal: crate::voice::StrandWal = Arc::new(parking_lot::Mutex::new(strand));

        let (router, _rx) = test_router(
            vec![Arc::new(WriterHand), Arc::new(EchoHand)],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let router = Arc::new(unique_router(router).with_intent_wal(Some(wal.clone())));
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            r#"
            await ka.tools.call("writer", { path: "a.rs" });
            await ka.tools.call("echo", { text: "hi" });
            return "done";
            "#,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        let guard = wal.lock();
        let intents: Vec<ka_strand::ToolIntent> = guard
            .records()
            .iter()
            .filter_map(ka_strand::ToolIntent::from_record)
            .collect();
        assert_eq!(intents.len(), 4, "{intents:?}");
        assert!(intents.iter().any(|i| i.tool == "writer"
            && i.phase == ka_strand::ToolIntentPhase::Started
            && !i.idempotent));
        assert!(intents.iter().any(|i| i.tool == "writer"
            && i.phase == ka_strand::ToolIntentPhase::Finished
            && i.ok == Some(true)));
        // read-only inner call is WAL-idempotent
        assert!(intents.iter().any(|i| i.tool == "echo" && i.idempotent));
        assert!(guard.unfinished_tool_intents().is_empty());
        drop(guard);

        ka_strand::set_data_dir_override(None);
        let _ = std::fs::remove_dir_all(&base);
    }

    /// Rule hits inside scripts land in the local `metrics.jsonl` log.
    #[tokio::test]
    async fn routed_rule_hit_records_metrics_jsonl() {
        let base = std::env::temp_dir().join(format!("ka-code-metrics-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let rule = Rule {
            tool: "echo".to_string(),
            pattern: None,
            verdict: Verdict::Allow,
            incident: None,
            expires_after_model: None,
        };
        let (router, _rx) = test_router(
            vec![Arc::new(EchoHand)],
            vec![rule],
            Mode::Ask,
            Vec::new(),
            None,
        );
        let router =
            Arc::new(unique_router(router).with_metrics(Some(base.clone()), "test/m".to_string()));
        let hand = test_hand(router, code_limits(None, None));
        let out = run(
            &hand,
            r#"return await ka.tools.call("echo", { text: "x" });"#,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        let text = std::fs::read_to_string(base.join("metrics.jsonl")).unwrap();
        let entry: crate::metrics::MetricEntry =
            serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(entry.kind, crate::metrics::MetricKind::Rule);
        assert_eq!(entry.name, "echo:*");
        assert_eq!(entry.outcome, crate::metrics::MetricOutcome::Allow);
        assert_eq!(entry.model, "test/m");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// `[[mcp]] approval = "auto"` bypasses the script's ask for that
    /// server's tools (same policy as Voice), instead of auto-denying.
    #[tokio::test]
    async fn routed_mcp_approval_policy_bypasses_ask() {
        struct McpToolHand;
        impl Hand for McpToolHand {
            fn def(&self) -> HandDef {
                HandDef {
                    name: "srv__tool".to_string(),
                    description: "mcp fixture".to_string(),
                    parameters: json!({"type": "object"}),
                    clearance: Clearance::Exec,
                    read_only: false,
                }
            }
            fn execute<'a>(
                &'a self,
                _args: &'a Value,
                _ctx: &'a HandContext,
            ) -> std::pin::Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
                Box::pin(async move { ToolOutput::ok("mcp ok".to_string()) })
            }
        }
        let policies = crate::config::Config::parse_layer(
            "[[mcp]]\nname = \"srv\"\ncommand = \"x\"\napproval = \"auto\"\n",
            "test",
        )
        .unwrap()
        .mcp;
        let (router, _rx) = test_router(
            vec![Arc::new(McpToolHand)],
            Vec::new(),
            Mode::Ask,
            Vec::new(),
            None,
        );
        let router = Arc::new(unique_router(router).with_mcp_policies(policies));
        let hand = test_hand(router, code_limits(None, None));
        let out = run(&hand, r#"return await ka.tools.call("srv__tool", {});"#).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, "\"mcp ok\"");
    }

    /// Contract `max_diff_lines` budget is enforced for scripted writes
    /// just like direct Voice gate calls.
    #[tokio::test]
    async fn routed_write_respects_contract_max_diff_lines() {
        let base = std::env::temp_dir().join(format!("ka-code-diff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let cwd = base.join("work");
        std::fs::create_dir_all(&cwd).unwrap();
        ka_strand::set_data_dir_override(Some(base.join("data")));
        let file = cwd.join("a.rs");
        std::fs::write(&file, "one\n").unwrap();
        let mut snaps = crate::hands::snapshots::Snapshots::open(&cwd);
        snaps.set_strand("s-test");
        snaps.snapshot(&file).unwrap();
        std::fs::write(&file, "one\ntwo\nthree\nfour\n").unwrap();
        let hctx = HandContext {
            cwd: cwd.clone(),
            extra_dirs: Vec::new(),
            ledger: Arc::new(parking_lot::Mutex::new(crate::hands::Ledger::default())),
            spill: Arc::new(crate::hands::Spill::new()),
            snapshots: Arc::new(parking_lot::Mutex::new(snaps)),
            jobs: Arc::new(crate::hands::jobs::JobTable::new()),
            bash_background_ms: 0,
            bash_output_filter: true,
            max_image_mb: 5,
            web_allow_private: false,
            sandbox: ka_sandbox::Policy::Off,
            shell_env: Default::default(),
        };
        let contract = crate::contract::TaskContract {
            outcome: "change".to_string(),
            allowed_paths: Vec::new(),
            forbidden_paths: Vec::new(),
            max_diff_lines: Some(1),
            verify: None,
            require_human_approval: Vec::new(),
        };
        let (router, _rx) = test_router(
            vec![Arc::new(WriterHand)],
            Vec::new(),
            Mode::Allow,
            Vec::new(),
            None,
        );
        let mut router = unique_router(router);
        router.contract = Arc::new(parking_lot::RwLock::new(Some(contract)));
        let hand = test_hand(Arc::new(router), code_limits(None, None));
        let out = hand
            .execute(
                &json!({"script": r#"return await ka.tools.call("writer", {path: "a.rs", content: "x"});"#}),
                &hctx,
            )
            .await;
        // without an ask bridge the ask resolves to a denial string inside
        // the script; the script returns that string as its value
        assert!(
            out.content.contains("max_diff_lines"),
            "contract diff budget must gate scripted writes: {}",
            out.content
        );
        ka_strand::set_data_dir_override(None);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn exec_ask_subject_never_formats_empty_command() {
        assert_eq!(
            crate::voice::exec_ask_subject("bash", "ls -la", ""),
            "`ls -la`"
        );
        assert_eq!(
            crate::voice::exec_ask_subject("runner", "", "https://x"),
            "runner `https://x`"
        );
        assert_eq!(
            crate::voice::exec_ask_subject("runner", "", ""),
            "runner (no arguments)"
        );
        assert_eq!(
            crate::voice::exec_ask_subject("bash", "", ""),
            "bash (no arguments)"
        );
    }
}
