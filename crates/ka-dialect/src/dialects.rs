//! Dialect catalog: per-model wire profiles as data (`dialects.toml`), plus
//! model-selector parsing. Strictness rule: every table rejects unknown
//! keys, so typos in user overlays fail with the offending key name.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The embedded seed catalog.
pub const EMBEDDED: &str = include_str!("../dialects.toml");

/// The generated models.dev overlay: providers and real pricing for
/// tool-capable models (regenerate with `cargo xtask models-sync`).
/// Curated rows in `dialects.toml` win for the same selector.
pub const MODELS_DEV: &str = include_str!("../models-dev.toml");

/// Version marker of the EMBEDDED catalog. Neither `dialects.toml` nor
/// `models-dev.toml` carry an in-file version — the shipping crate
/// version stands in: a runtime catalog file only overrides the
/// embedded rows when its own `"version"` field is strictly greater
/// (semver, numeric component compare; anything unparseable, equal, or
/// older is ignored, so a stale download never clobbers curated rows).
pub const CATALOG_VERSION: &str = env!("CARGO_PKG_VERSION");

/// models.dev api.json endpoint the runtime catalog refreshes from.
const MODELS_DEV_API: &str = "https://models.dev/api.json";

/// Catalog file name inside the ka data dir.
const RUNTIME_CATALOG_FILE: &str = "catalog.json";

/// True when `candidate` is a strictly greater semver than the embedded
/// [`CATALOG_VERSION`] (numeric component compare, shorter version
/// sorts lower: `0.7.3` > `0.7.2`, `0.8` > `0.7.9`).
pub fn catalog_version_is_newer(candidate: &str) -> bool {
    fn parse(v: &str) -> Vec<u64> {
        v.trim()
            .trim_start_matches('v')
            .split('.')
            .map(|p| p.trim().parse::<u64>().unwrap_or(0))
            .collect()
    }
    let (mut a, mut b) = (parse(candidate), parse(CATALOG_VERSION));
    a.resize(b.len().max(a.len()), 0);
    b.resize(a.len(), 0);
    a > b
}

/// Read the runtime catalog from `<data_root>/catalog.json`, if it
/// exists and is fresh: the file must parse as JSON, carry a `"version"`
/// string strictly greater than the embedded [`CATALOG_VERSION`], and
/// hold a `dialects` object (`{"version": "0.7.3", "dialects": {
/// "vendor/model": { ...dialect fields... } }}`). Anything else —
/// missing file, stale version, malformed JSON — is `None` and the
/// embedded catalog stands alone.
pub fn load_runtime_catalog(data_root: &std::path::Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(data_root.join(RUNTIME_CATALOG_FILE)).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let version = json.get("version")?.as_str()?;
    if !catalog_version_is_newer(version) {
        return None;
    }
    if !json
        .get("dialects")
        .is_some_and(serde_json::Value::is_object)
    {
        return None;
    }
    Some(json)
}

/// Persist a runtime catalog to `<data_root>/catalog.json` (creating the
/// data dir). Writes exactly the given JSON — callers shape it (see
/// [`load_runtime_catalog`] for the expected form); the fetch path is
/// `fetch_models_dev()` plus a convert step, so a failed conversion
/// never poisons the live catalog.
pub fn store_runtime_catalog(
    data_root: &std::path::Path,
    json: &serde_json::Value,
) -> std::io::Result<()> {
    std::fs::create_dir_all(data_root)?;
    let text = serde_json::to_string_pretty(json)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    std::fs::write(data_root.join(RUNTIME_CATALOG_FILE), text)
}

/// Fetch the models.dev api.json (network; no tests exercise this).
/// The raw provider-shaped JSON converts to catalog rows before
/// [`store_runtime_catalog`] — the wire shape here is models.dev's, not
/// the catalog's.
pub async fn fetch_models_dev() -> Result<serde_json::Value, String> {
    let resp = reqwest::get(MODELS_DEV_API)
        .await
        .map_err(|e| format!("models.dev fetch failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("models.dev fetch returned {}", resp.status()));
    }
    resp.json::<serde_json::Value>()
        .await
        .map_err(|e| format!("models.dev response is not JSON: {e}"))
}

/// Providers whose rows a catalog refresh keeps: the one allowlist for
/// the runtime catalog ([`convert_models_dev_json`]) and the embedded
/// `models-dev.toml` (`cargo xtask models-sync` renders this converter's
/// output). Marketplaces with hundreds of models drown the picker;
/// everything else stays reachable through custom selectors.
const REFRESH_FIRST_PARTY: &[&str] = &[
    "deepseek",
    "zai",
    "zhipuai",
    "alibaba",
    "meta",
    "minimax",
    "modelscope",
    "opencode-go",
];
/// Routers kept by a refresh (reasoning models only — the ones an agent
/// harness wants).
const REFRESH_ROUTERS: &[&str] = &["openrouter", "huggingface", "nvidia"];

/// Vendors that want a reasoning model's chain of thought back on the
/// assistant message inside a tool-use turn (DeepSeek answers 400
/// without it); their rows carry `flags.replay_reasoning`.
const REFRESH_REPLAY_VENDORS: &[&str] = &["deepseek", "moonshot", "qwen"];

/// Convert raw `models.dev/api.json` (providers → models) into the
/// runtime catalog document [`load_runtime_catalog`] accepts — the one
/// conversion step `ka models --update` runs before
/// [`store_runtime_catalog`], and the row source `cargo xtask
/// models-sync` renders into the embedded `models-dev.toml`. The
/// document carries a date-stamped `version` (UTC refresh day,
/// `YYYY.M.D`; numeric component compare, so every refresh is newer than
/// any embedded `0.x` build and a later day beats an earlier one) and
/// one row per tool-capable model on a static endpoint for the refresh
/// vendors ([`REFRESH_FIRST_PARTY`], [`REFRESH_ROUTERS`] and subscription
/// plans). Selectors already curated in [`EMBEDDED`] are skipped:
/// curated rows win for the same selector, so a refresh adds models
/// instead of re-pricing hand-verified ones.
pub fn convert_models_dev_json(root: &serde_json::Value) -> Result<serde_json::Value, String> {
    convert_models_dev_json_at(root, &refresh_version())
}

/// [`convert_models_dev_json`] with an explicit catalog `version` (the
/// testable core; the refresh day supplies it in production).
pub fn convert_models_dev_json_at(
    root: &serde_json::Value,
    version: &str,
) -> Result<serde_json::Value, String> {
    let empty = serde_json::Map::new();
    let Some(providers) = root.as_object() else {
        return Err("models.dev: expected a provider object at the root".to_string());
    };
    // curated rows win for the same selector: a refresh never re-prices them
    let curated: std::collections::BTreeSet<String> = Catalog::parse(EMBEDDED)
        .map(|c| c.dialects.keys().cloned().collect())
        .unwrap_or_default();
    let mut dialects = serde_json::Map::new();
    let mut pids: Vec<&String> = providers.keys().collect();
    pids.sort();
    for pid in pids {
        let p = providers[pid].as_object().unwrap_or(&empty);
        let api = p.get("api").and_then(|v| v.as_str()).unwrap_or("");
        let env = p
            .get("env")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .unwrap_or("");
        // needs dynamic config (vertex etc.) or is keyless: no static row
        if api.is_empty() || env.is_empty() {
            continue;
        }
        let is_plan = pid.contains("plan");
        let is_router = REFRESH_ROUTERS.contains(&pid.as_str());
        if !is_plan && !is_router && !REFRESH_FIRST_PARTY.contains(&pid.as_str()) {
            continue;
        }
        let Some(models) = p.get("models").and_then(|m| m.as_object()) else {
            continue;
        };
        let mut mids: Vec<&String> = models.keys().collect();
        mids.sort();
        for mid in mids {
            let m = models[mid].as_object().unwrap_or(&empty);
            let tool_call = m
                .get("tool_call")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let reasoning = m
                .get("reasoning")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !tool_call || (is_router && !reasoning) {
                continue;
            }
            let selector = format!("{pid}/{mid}");
            if curated.contains(&selector) {
                continue;
            }
            dialects.insert(selector, catalog_row(p, m, api, env, pid));
        }
    }
    if dialects.is_empty() {
        return Err("models.dev: no tool-capable models on a static endpoint".to_string());
    }
    Ok(serde_json::json!({ "version": version, "dialects": dialects }))
}

/// One models.dev model as a catalog row — the runtime-catalog schema,
/// field for field what a `[dialects."vendor/model"]` TOML table carries.
fn catalog_row(
    provider: &serde_json::Map<String, serde_json::Value>,
    model: &serde_json::Map<String, serde_json::Value>,
    api: &str,
    env: &str,
    pid: &str,
) -> serde_json::Value {
    let empty = serde_json::Map::new();
    let mid = model.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let anthropic_wire = api.contains("/anthropic");
    let anthropic_model = anthropic_wire || mid.starts_with("anthropic/");
    let vendor = mid.split('/').next().unwrap_or(mid);
    let limit = model
        .get("limit")
        .and_then(|v| v.as_object())
        .unwrap_or(&empty);
    let clamp = |v: Option<u64>| v.unwrap_or(0).min(u32::MAX as u64);
    let mut row = serde_json::json!({
        "wire": if anthropic_wire { "anthropic_messages" } else { "openai_chat" },
        "base_url": api,
        "api_key_env": env,
        "context": clamp(limit.get("context").and_then(|v| v.as_u64())),
    });
    if let Some(doc) = provider.get("doc").and_then(|v| v.as_str()) {
        row["doc_url"] = serde_json::json!(doc);
    }
    let max_output = clamp(limit.get("output").and_then(|v| v.as_u64()));
    if max_output > 0 {
        row["max_output"] = serde_json::json!(max_output);
    }
    // vision: the `input` claim is load-bearing (every wire hard-errors on
    // image-bearing turns without it), so only a published image modality
    // ever sets it
    let vision = model
        .get("modalities")
        .and_then(|v| v.get("input"))
        .and_then(|v| v.as_array())
        .is_some_and(|mods| mods.iter().any(|m| m == "image"));
    row["input"] = if vision {
        serde_json::json!(["text", "image"])
    } else {
        serde_json::json!(["text"])
    };
    let cost = model
        .get("cost")
        .and_then(|v| v.as_object())
        .unwrap_or(&empty);
    let cost_of = |key: &str| {
        cost.get(key)
            .and_then(|v| v.as_f64())
            .filter(|c| c.is_finite() && *c > 0.0)
    };
    // Anthropic models take explicit `cache_control` breakpoints; every
    // other provider publishing a cache-read rate caches implicitly
    row["cache"] = if anthropic_model {
        serde_json::json!("control")
    } else if cost_of("cache_read").is_some() {
        serde_json::json!("key")
    } else {
        serde_json::json!("off")
    };
    // reasoning levels ka can select: the vendor's `effort` option minus
    // `none` (ka's own "off" simply omits the field)
    let efforts: Vec<&str> = model
        .get("reasoning_options")
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
        .filter(|o| o.get("type").and_then(|t| t.as_str()) == Some("effort"))
        .filter_map(|o| o.get("values").and_then(|v| v.as_array()))
        .flatten()
        .filter_map(|v| v.as_str())
        .filter(|e| *e != "none")
        .collect();
    if !efforts.is_empty() {
        row["efforts"] = serde_json::json!(efforts);
    }
    let pin = cost.get("input").and_then(|v| v.as_f64());
    let pout = cost.get("output").and_then(|v| v.as_f64());
    // subscription plans publish 0/0 token costs — not per-token pricing
    let priced =
        pin.is_some() && pout.is_some() && (pin.unwrap_or(0.0) > 0.0 || pout.unwrap_or(0.0) > 0.0);
    row["priced"] = serde_json::json!(priced);
    if priced {
        let mut price = serde_json::json!({
            "input_per_mtok": pin.unwrap_or(0.0),
            "output_per_mtok": pout.unwrap_or(0.0),
        });
        for key in ["cache_read", "cache_write"] {
            if let Some(c) = cost_of(key) {
                price[format!("{key}_per_mtok")] = serde_json::json!(c);
            }
        }
        row["price"] = price;
    }
    let mut flags = serde_json::Map::new();
    let reasoning_field = if anthropic_wire {
        Some("thinking")
    } else if pid == "openrouter" {
        Some("reasoning")
    } else if efforts.is_empty() {
        None
    } else {
        Some("reasoning_effort")
    };
    if let Some(field) = reasoning_field {
        flags.insert("reasoning_field".into(), serde_json::json!(field));
    }
    let reasoning = model
        .get("reasoning")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if anthropic_wire
        || (reasoning
            && (pid == "openrouter"
                || vendor == "moonshotai"
                || REFRESH_REPLAY_VENDORS.contains(&pid)))
    {
        flags.insert("replay_reasoning".into(), serde_json::json!(true));
    }
    // Claude models (first-party or behind a router) take the Claude edit
    // schema; OpenAI's GPT-5 family behind a router the Codex patch one
    if anthropic_model {
        flags.insert("tool_dialect".into(), serde_json::json!("claude_edit"));
    } else if pid == "openrouter" && vendor == "openai" && mid.contains("gpt-5") {
        flags.insert("tool_dialect".into(), serde_json::json!("codex_patch"));
    }
    // rows only exist for `tool_call` models; a flags table defaults
    // `structured` to true, so an explicit vendor "no" has to ride along
    if model.get("structured_output").and_then(|v| v.as_bool()) == Some(false) {
        flags.insert("structured".into(), serde_json::json!(false));
    }
    flags.insert("tools".into(), serde_json::json!(true));
    row["flags"] = serde_json::Value::Object(flags);
    row
}

/// The refresh-day catalog version: UTC `YYYY.M.D`.
fn refresh_version() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.as_secs() / 86_400) as i64)
        .unwrap_or(0);
    let (y, m, d) = civil_from_days(days);
    format!("{y}.{m}.{d}")
}

/// Proleptic Gregorian civil date of a day count since 1970-01-01
/// (Howard Hinnant's `civil_from_days`; no chrono in the graph).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

/// Which wire protocol a model speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Wire {
    /// Anthropic Messages API.
    AnthropicMessages,
    /// OpenAI Responses API (reasoning models, item-based history).
    OpenaiResponses,
    /// OpenAI Chat Completions (and every compatible endpoint).
    OpenaiChat,
    /// Native Google Gemini API (`v1beta` `streamGenerateContent`).
    GoogleGemini,
    /// AWS Bedrock Converse Stream (SigV4 / bearer Bedrock API key).
    AwsBedrock,
}

/// Local-endpoint discovery probe for a dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Discovery {
    /// Ollama native API probe.
    Ollama,
    /// LM Studio probe.
    LmStudio,
    /// vLLM probe.
    Vllm,
}

/// Input modality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    /// Text.
    Text,
    /// Images.
    Image,
}

/// How the wire supports prompt caching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cache {
    /// No caching support known.
    #[default]
    Off,
    /// Anthropic-style `cache_control` breakpoints.
    Control,
    /// Provider-side key/implicit caching.
    Key,
}

/// Per-mtok pricing (placeholder seed values; verify before release).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Price {
    /// USD per million input tokens.
    #[serde(default)]
    pub input_per_mtok: f64,
    /// USD per million output tokens.
    #[serde(default)]
    pub output_per_mtok: f64,
    /// USD per million prompt-cache READ tokens. `None` falls back to a
    /// tenth of the input rate (the Anthropic and OpenAI cache-hit floor).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_mtok: Option<f64>,
    /// USD per million prompt-cache WRITE tokens. `None` falls back to
    /// the write premium of the dialect's cache mode: 1.25× input on
    /// `cache = "control"` (Anthropic's 5-minute write), 1.0× (no
    /// surcharge) everywhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_write_per_mtok: Option<f64>,
}

impl Price {
    /// USD per million prompt-cache read tokens: the row's own tier when
    /// it publishes one, else a tenth of the input rate.
    pub fn cache_read_rate(&self) -> f64 {
        self.cache_read_per_mtok
            .unwrap_or(self.input_per_mtok * 0.10)
    }

    /// USD per million prompt-cache write tokens for a dialect caching
    /// in `cache` mode: the row's own tier when it publishes one, else
    /// 1.25× input for explicit `cache_control` breakpoints (Anthropic)
    /// and 1.0× for key/implicit caching.
    pub fn cache_write_rate(&self, cache: Cache) -> f64 {
        self.cache_write_per_mtok.unwrap_or(match cache {
            Cache::Control => self.input_per_mtok * 1.25,
            _ => self.input_per_mtok,
        })
    }
}

/// Preferred tool-call schema dialect for the `edit` hand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDialect {
    /// ka's default edit schema (exact-match + hash-anchored ops + atomic `edits` batch).
    #[default]
    Native,
    /// Flat Claude-style edit schema (`file_path`, `old_string`, `new_string`, `replace_all`).
    ClaudeEdit,
    /// Codex-style patch schema (`patch` string with `*** Begin Patch` / unified diff + fallback).
    CodexPatch,
}

/// Transport preference for the `openai_responses` wire.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    /// Plain HTTP SSE requests (`POST /responses`); backwards compatible default.
    #[default]
    Sse,
    /// Prefer a persistent RFC 6455 WebSocket connection, falling back to
    /// HTTP SSE when the upgrade or stream fails.
    Websocket,
    /// Try WebSocket first and fall back to HTTP SSE transparently.
    Auto,
}

fn transport_is_default(transport: &Transport) -> bool {
    matches!(transport, Transport::Sse)
}

/// Per-model behavioral flags — the growing dialect system.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Flags {
    /// Wire field carrying reasoning config (empty = not supported).
    #[serde(default)]
    pub reasoning_field: Option<String>,
    /// Re-emit reasoning content byte-exact for KV-cache prefix reuse.
    #[serde(default)]
    pub replay_reasoning: bool,
    /// Request field for output-token cap (None = `max_tokens`).
    #[serde(default)]
    pub max_tokens_field: Option<String>,
    /// Whether the model accepts a structured-output schema. Defaults to
    /// true on parsed rows: every wire ka speaks today carries schema
    /// support; opt out per row with `structured = false`.
    /// [`Flags::default`] (discovery rows) is false — local models stay
    /// conservative.
    #[serde(default = "default_true")]
    pub structured: bool,
    /// Whether the model accepts tool calls on the wire (sniffed for
    /// discovered local models; `false` = unknown or absent).
    #[serde(default)]
    pub tools: bool,
    /// Provider-native server-side web search: when true, the wire
    /// injects the provider's own search tool (Anthropic's
    /// `web_search_20250305` server tool, OpenAI Responses'
    /// `web_search`) and drops ka's client-side `web_search` hand for
    /// that model — no separate `[[search]]` API key needed. Supported
    /// on the `anthropic_messages` and `openai_responses` wires only.
    #[serde(default)]
    pub server_search: bool,
    /// Preferred `edit` tool schema dialect (`native` | `claude_edit` | `codex_patch`).
    #[serde(default)]
    pub tool_dialect: ToolDialect,
    /// Opt-in constrained tool decoding (`"strict": true` on wires that support it).
    #[serde(default)]
    pub strict_tools: bool,
    /// Anthropic adaptive thinking (`anthropic_messages` wire): the
    /// request sends `thinking: {type: "adaptive", display:
    /// "summarized"}` and steers depth with `output_config.effort`.
    /// `false` keeps the manual budget (`effort_budgets` →
    /// `budget_tokens`), which Claude 4.7+ models reject with a 400.
    #[serde(default)]
    pub adaptive_thinking: bool,
    /// Transport for the `openai_responses` wire: `"sse"` (default),
    /// `"websocket"` (persistent RFC 6455 with SSE fallback), or `"auto"`
    /// (try WebSocket first, fall back to HTTP SSE transparently).
    #[serde(default, skip_serializing_if = "transport_is_default")]
    pub transport: Transport,
    /// Override the credential header for gateway providers: `"api-key"`
    /// sends `api-key: <token>` (Azure OpenAI / Azure AI Foundry), while
    /// `"authorization"` / `"bearer"` forces `Authorization: Bearer`.
    /// `None` = the wire's default (`authorization` or `x-api-key`).
    #[serde(default)]
    pub auth_header: Option<String>,
    /// Query parameter value appended as `?api-version=<ver>` on request
    /// URLs when set (Azure OpenAI / Foundry preview APIs).
    #[serde(default)]
    pub api_version: Option<String>,
}

/// One model's wire profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dialect {
    /// Wire protocol.
    pub wire: Wire,
    /// Endpoint base URL (required for speaking; catalog seeds carry it).
    #[serde(default)]
    pub base_url: Option<String>,
    /// Environment variable holding the API token (None = keyless local).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Authentication tier override: `"passport"` = the bearer token
    /// comes from a registered `TokenSource` (ka-passport), never an env
    /// var — the row then carries no `api_key_env`. `None`/any other
    /// value = the standard env/dotenv/registry/keyring ladder over
    /// `api_key_env` (ratified catalog key, sdk.md §6).
    #[serde(default)]
    pub auth: Option<String>,
    /// Vendor docs URL (pricing/console) surfaced by the key prompt.
    #[serde(default)]
    pub doc_url: Option<String>,
    /// Model id override sent on the wire (None = selector model part).
    #[serde(default)]
    pub wire_model: Option<String>,
    /// Local discovery probe, if any.
    #[serde(default)]
    pub discovery: Option<Discovery>,
    /// Context window (tokens; 0 = unknown, discovered).
    #[serde(default)]
    pub context: u32,
    /// Max output tokens.
    #[serde(default = "default_max_output")]
    pub max_output: u32,
    /// Supported effort levels (empty = not controllable).
    #[serde(default)]
    pub efforts: Vec<String>,
    /// Input modalities.
    #[serde(default)]
    pub input: Vec<Modality>,
    /// Prompt-caching mode.
    #[serde(default)]
    pub cache: Cache,
    /// Chars-per-token estimate for meters and digest triggers.
    #[serde(default = "default_ratio")]
    pub ratio: f32,
    /// First-byte timeout in ms (0 = unbounded, for local prefill).
    #[serde(default = "default_first_byte_timeout_ms")]
    pub first_byte_timeout_ms: u64,
    /// Longest gap allowed between stream chunks once the first arrived
    /// (ms; 0 = unbounded). A stalled provider fails retryably instead
    /// of hanging the turn.
    #[serde(default = "default_stream_idle_timeout_ms")]
    pub stream_idle_timeout_ms: u64,
    /// Prompt-cache entry lifetime hint, passed through as the vendor's
    /// TTL knob: `"1h"` → Anthropic `cache_control.ttl` (+ the
    /// extended-TTL beta header), `"24h"` → OpenAI
    /// `prompt_cache_retention`. `None` = the vendor default (5m / 24h).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_ttl: Option<String>,
    /// Effort → thinking budget (tokens), for wires that take budgets.
    #[serde(default)]
    pub effort_budgets: BTreeMap<String, u32>,
    /// Pricing.
    #[serde(default)]
    pub price: Price,
    /// Whether the pricing is vendor-verified (false = placeholders —
    /// surfaces must not display costs from them).
    #[serde(default)]
    pub priced: bool,
    /// Behavioral flags.
    #[serde(default)]
    pub flags: Flags,
}

fn default_true() -> bool {
    true
}

fn default_max_output() -> u32 {
    8_192
}
fn default_ratio() -> f32 {
    4.0
}
fn default_first_byte_timeout_ms() -> u64 {
    120_000
}
fn default_stream_idle_timeout_ms() -> u64 {
    300_000
}

/// The full catalog: model id (`vendor/model`) → dialect.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    /// All known dialects.
    pub dialects: BTreeMap<String, Dialect>,
}

/// The build-time compiled catalog (`build.rs`): the models.dev rows plus
/// the curated `dialects.toml`, packed into one deflated blob that is
/// inflated once per process. Layout, all little-endian: a 24-byte header
/// of six u32 counts (rows, strings, pool bytes, effort ids, input mods,
/// budgets), then the rows (96 bytes each), the string pool, one u32
/// end-offset per string (the pool starts at 0), the effort ids (u16), the
/// input mods (u8) and the effort budgets (u16 string id + u32).
mod embedded_data {
    use std::io::Read;
    use std::sync::LazyLock;

    /// String-pool id of an absent optional string.
    pub const NONE_STR: u16 = u16::MAX;

    const ROW_BYTES: usize = 96;

    static PACKED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/embedded_catalog.deflate"));
    // `build.rs` proves the embedded stream round-trips, so inflating
    // cannot come up short on a real build; the empty fallback only keeps
    // a corrupted binary from panicking (it then carries no dialect rows)
    static INFLATED: LazyLock<Box<[u8]>> = LazyLock::new(|| {
        let mut out = Vec::new();
        let _ = flate2::read::DeflateDecoder::new(PACKED).read_to_end(&mut out);
        out.into_boxed_slice()
    });

    fn inflated() -> &'static [u8] {
        &INFLATED
    }

    /// Little-endian reads; past the end of the blob (which the counts in
    /// its header never allow) they read as zero.
    fn u8_at(blob: &[u8], at: usize) -> u8 {
        blob.get(at).copied().unwrap_or(0)
    }

    fn u16_at(blob: &[u8], at: usize) -> u16 {
        blob.get(at..at + 2)
            .and_then(|bytes| bytes.try_into().ok())
            .map_or(0, u16::from_le_bytes)
    }

    fn u32_at(blob: &[u8], at: usize) -> u32 {
        blob.get(at..at + 4)
            .and_then(|bytes| bytes.try_into().ok())
            .map_or(0, u32::from_le_bytes)
    }

    fn u64_at(blob: &[u8], at: usize) -> u64 {
        blob.get(at..at + 8)
            .and_then(|bytes| bytes.try_into().ok())
            .map_or(0, u64::from_le_bytes)
    }

    /// Byte offset of each section, derived from the header counts.
    struct Layout {
        rows: usize,
        pool: usize,
        offsets: usize,
        efforts: usize,
        inputs: usize,
        budgets: usize,
    }

    impl Layout {
        fn of(blob: &[u8]) -> Self {
            let count = |i: usize| u32_at(blob, 4 * i) as usize;
            let rows = 24;
            let pool = rows + count(0) * ROW_BYTES;
            let offsets = pool + count(2);
            let efforts = offsets + 4 * (count(1) + 1);
            let inputs = efforts + 2 * count(3);
            Self {
                rows,
                pool,
                offsets,
                efforts,
                inputs,
                budgets: inputs + count(4),
            }
        }
    }

    /// One compiled dialect row: string-pool ids plus packed scalars.
    #[derive(Clone, Copy)]
    pub struct PackedDialect {
        pub id: u16,
        pub base_url: u16,
        pub api_key_env: u16,
        pub auth: u16,
        pub doc_url: u16,
        pub wire_model: u16,
        pub reasoning_field: u16,
        pub max_tokens_field: u16,
        pub cache_ttl: u16,
        pub auth_header: u16,
        pub api_version: u16,
        pub efforts_start: u16,
        pub efforts_len: u8,
        pub input_start: u16,
        pub input_len: u8,
        pub budgets_start: u16,
        pub budgets_len: u8,
        /// wire, cache, discovery, priced, replay_reasoning, structured,
        /// tools, server_search, tool_dialect and strict_tools, packed
        /// two bits or one; bit 14 is adaptive_thinking, bit 15 is the
        /// high wire bit (`google_gemini` = 3, `aws_bedrock` = 4).
        /// The pad byte at offset 30 carries the transport code
        /// (`0` = sse, `1` = websocket, `2` = auto).
        pub bits: u16,
        pub transport: u8,
        pub context: u32,
        pub max_output: u32,
        pub ratio_bits: u32,
        pub first_byte_timeout_ms: u64,
        pub input_mtok_bits: u64,
        pub output_mtok_bits: u64,
        /// `f64::NAN` bits stand for an unset optional price tier
        pub cache_read_mtok_bits: u64,
        pub cache_write_mtok_bits: u64,
        pub stream_idle_timeout_ms: u64,
    }

    pub fn row_count() -> usize {
        u32_at(inflated(), 0) as usize
    }

    /// Row `i` (`i < row_count()`).
    pub fn row(i: usize) -> PackedDialect {
        let blob = inflated();
        let at = Layout::of(blob).rows + i * ROW_BYTES;
        PackedDialect {
            id: u16_at(blob, at),
            base_url: u16_at(blob, at + 2),
            api_key_env: u16_at(blob, at + 4),
            auth: u16_at(blob, at + 6),
            doc_url: u16_at(blob, at + 8),
            wire_model: u16_at(blob, at + 10),
            reasoning_field: u16_at(blob, at + 12),
            max_tokens_field: u16_at(blob, at + 14),
            cache_ttl: u16_at(blob, at + 16),
            efforts_start: u16_at(blob, at + 18),
            auth_header: u16_at(blob, at + 44),
            api_version: u16_at(blob, at + 46),
            input_start: u16_at(blob, at + 20),
            budgets_start: u16_at(blob, at + 22),
            efforts_len: u8_at(blob, at + 24),
            input_len: u8_at(blob, at + 25),
            budgets_len: u8_at(blob, at + 26),
            bits: u16_at(blob, at + 28),
            transport: u8_at(blob, at + 30),
            context: u32_at(blob, at + 32),
            max_output: u32_at(blob, at + 36),
            ratio_bits: u32_at(blob, at + 40),
            first_byte_timeout_ms: u64_at(blob, at + 48),
            input_mtok_bits: u64_at(blob, at + 56),
            output_mtok_bits: u64_at(blob, at + 64),
            cache_read_mtok_bits: u64_at(blob, at + 72),
            cache_write_mtok_bits: u64_at(blob, at + 80),
            stream_idle_timeout_ms: u64_at(blob, at + 88),
        }
    }

    /// String `id` from the pool.
    pub fn str_at(id: u16) -> &'static str {
        let blob = inflated();
        let layout = Layout::of(blob);
        let start = u32_at(blob, layout.offsets + 4 * id as usize) as usize;
        let end = u32_at(blob, layout.offsets + 4 * id as usize + 4) as usize;
        std::str::from_utf8(
            blob.get(layout.pool + start..layout.pool + end)
                .unwrap_or(&[]),
        )
        .unwrap_or("")
    }

    /// Effort level `k` of the shared effort-id list.
    pub fn effort_id(k: usize) -> u16 {
        let blob = inflated();
        u16_at(blob, Layout::of(blob).efforts + 2 * k)
    }

    /// Input modality `k` of the shared list (1 = image).
    pub fn input_mod(k: usize) -> u8 {
        let blob = inflated();
        u8_at(blob, Layout::of(blob).inputs + k)
    }

    /// Effort budget `k` of the shared list: (effort string id, tokens).
    pub fn budget(k: usize) -> (u16, u32) {
        let blob = inflated();
        let at = Layout::of(blob).budgets + 6 * k;
        (u16_at(blob, at), u32_at(blob, at + 2))
    }

    pub fn opt_str_at(id: u16) -> Option<String> {
        (id != NONE_STR).then(|| str_at(id).to_string())
    }

    pub fn build_catalog() -> super::Catalog {
        let mut dialects = std::collections::BTreeMap::new();
        for i in 0..row_count() {
            let row = row(i);
            let wire_code = if row.bits & (1 << 15) != 0 {
                4
            } else {
                row.bits & 0b11
            };
            let wire = match wire_code {
                0 => super::Wire::AnthropicMessages,
                1 => super::Wire::OpenaiResponses,
                2 => super::Wire::OpenaiChat,
                3 => super::Wire::GoogleGemini,
                _ => super::Wire::AwsBedrock,
            };
            let cache = match (row.bits >> 2) & 0b11 {
                1 => super::Cache::Control,
                2 => super::Cache::Key,
                _ => super::Cache::Off,
            };
            let discovery = match (row.bits >> 4) & 0b11 {
                1 => Some(super::Discovery::Ollama),
                2 => Some(super::Discovery::LmStudio),
                3 => Some(super::Discovery::Vllm),
                _ => None,
            };
            let priced = (row.bits & (1 << 6)) != 0;
            let replay_reasoning = (row.bits & (1 << 7)) != 0;
            let structured = (row.bits & (1 << 8)) != 0;
            let tools = (row.bits & (1 << 9)) != 0;
            let server_search = (row.bits & (1 << 10)) != 0;
            let tool_dialect = match (row.bits >> 11) & 0b11 {
                1 => super::ToolDialect::ClaudeEdit,
                2 => super::ToolDialect::CodexPatch,
                _ => super::ToolDialect::Native,
            };
            let strict_tools = (row.bits & (1 << 13)) != 0;
            let adaptive_thinking = (row.bits & (1 << 14)) != 0;
            let transport = match row.transport {
                1 => super::Transport::Websocket,
                2 => super::Transport::Auto,
                _ => super::Transport::Sse,
            };

            let es = row.efforts_start as usize;
            let efforts: Vec<String> = (0..row.efforts_len as usize)
                .map(|k| str_at(effort_id(es + k)).to_string())
                .collect();

            let is = row.input_start as usize;
            let input: Vec<super::Modality> = (0..row.input_len as usize)
                .map(|k| match input_mod(is + k) {
                    1 => super::Modality::Image,
                    _ => super::Modality::Text,
                })
                .collect();

            let bs = row.budgets_start as usize;
            let mut effort_budgets = std::collections::BTreeMap::new();
            for k in 0..row.budgets_len as usize {
                let (sid, budget) = budget(bs + k);
                effort_budgets.insert(str_at(sid).to_string(), budget);
            }

            dialects.insert(
                str_at(row.id).to_string(),
                super::Dialect {
                    wire,
                    base_url: opt_str_at(row.base_url),
                    api_key_env: opt_str_at(row.api_key_env),
                    auth: opt_str_at(row.auth),
                    doc_url: opt_str_at(row.doc_url),
                    wire_model: opt_str_at(row.wire_model),
                    discovery,
                    context: row.context,
                    max_output: row.max_output,
                    efforts,
                    input,
                    cache,
                    ratio: f32::from_bits(row.ratio_bits),
                    first_byte_timeout_ms: row.first_byte_timeout_ms,
                    effort_budgets,
                    stream_idle_timeout_ms: row.stream_idle_timeout_ms,
                    cache_ttl: opt_str_at(row.cache_ttl),
                    price: super::Price {
                        input_per_mtok: f64::from_bits(row.input_mtok_bits),
                        output_per_mtok: f64::from_bits(row.output_mtok_bits),
                        cache_read_per_mtok: opt_price_tier(row.cache_read_mtok_bits),
                        cache_write_per_mtok: opt_price_tier(row.cache_write_mtok_bits),
                    },
                    priced,
                    flags: super::Flags {
                        reasoning_field: opt_str_at(row.reasoning_field),
                        replay_reasoning,
                        max_tokens_field: opt_str_at(row.max_tokens_field),
                        structured,
                        tools,
                        server_search,
                        tool_dialect,
                        strict_tools,
                        adaptive_thinking,
                        transport,
                        auth_header: opt_str_at(row.auth_header),
                        api_version: opt_str_at(row.api_version),
                    },
                },
            );
        }
        super::Catalog { dialects }
    }

    /// An optional price tier from its packed bits (`NAN` = unset).
    fn opt_price_tier(bits: u64) -> Option<f64> {
        let v = f64::from_bits(bits);
        (!v.is_nan()).then_some(v)
    }
}

impl Catalog {
    /// Parse a catalog from TOML text (strict: unknown keys error).
    pub fn parse(text: &str) -> Result<Self, toml::de::Error> {
        Self::from_table(toml::from_str(text)?)
    }

    /// Build the typed catalog from an already-parsed table: the one
    /// typed step every catalog goes through, so the text reader and
    /// the overlay merge share it instead of each carrying a copy.
    fn from_table(table: toml::Table) -> Result<Self, toml::de::Error> {
        toml::Value::Table(table).try_into()
    }

    /// The embedded catalog: the generated models.dev table first, then
    /// the curated `dialects.toml` rows overlaid on top — curated wins
    /// per selector, so a hand-curated row can enrich a models.dev
    /// entry (efforts, flags) without the generator clobbering it.
    ///
    /// Pre-parsed at build time into a compact deflated packed table so
    /// startup never parses 215 KB of TOML at runtime.
    pub fn embedded() -> Self {
        embedded_data::build_catalog()
    }

    /// Leaf-merge partial user overlay TOMLs onto the embedded catalog.
    /// Unlike [`Catalog::overlay`] (whole-row replacement, used for the
    /// models.dev path by design), user rows winning per leaf: a
    /// `[dialects."x"]` table setting only `context` keeps the
    /// embedded row's wire/base_url/api_key_env/flags, and unknown
    /// selectors create new rows. Multiple overlay files compose
    /// leaf-wise (later files win per leaf over earlier ones — never
    /// back to embedded). Strict-TOML discipline: an overlay whose
    /// top level is not exactly a `[dialects]` table is a hard error
    /// naming what was found (a typo'd `[dialect]` must not silently
    /// no-op), and row-level unknown keys still name the key.
    pub fn merged_embedded_with_overlays<'a>(
        overlay_texts: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, String> {
        Self::merged_embedded_with_runtime(None, overlay_texts)
    }

    /// The runtime-catalog-aware merge. Layer order, most general
    /// first: embedded (models.dev + curated `dialects.toml`) < runtime
    /// catalog file (`load_runtime_catalog`, leaf-merged BEFORE user
    /// overlays so a hand-written `--dialects` overlay always wins) <
    /// user overlay TOMLs in order. The runtime value is the JSON
    /// document [`load_runtime_catalog`] returns; its `dialects` object
    /// merges leaf-wise exactly like an overlay. `None` (no fresh
    /// runtime catalog) skips the layer.
    pub fn merged_embedded_with_runtime<'a>(
        runtime: Option<&serde_json::Value>,
        overlay_texts: impl IntoIterator<Item = &'a str>,
    ) -> Result<Self, String> {
        fn parse_table(text: &str, what: &str) -> Result<toml::Table, String> {
            toml::from_str(text).map_err(|e| format!("{what} is invalid: {e}"))
        }
        // Compose only the runtime + user overlay layers in TOML form,
        // then leaf-merge ONLY those touched selectors onto the
        // build-time pre-parsed embedded catalog.
        let mut patches = toml::Value::Table(toml::Table::new());
        // runtime catalog: embedded < catalog.json < --dialects
        if let Some(json) = runtime {
            let rows = json
                .get("dialects")
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| {
                    "runtime catalog is invalid: missing a `dialects` object".to_string()
                })?;
            let as_toml = json_to_toml(&serde_json::Value::Object(rows.clone()));
            merge_tables(&mut patches, &as_toml);
        }
        for overlay_text in overlay_texts {
            let overlay = parse_table(overlay_text, "user catalog overlay")?;
            if overlay.is_empty() {
                continue;
            }
            // EXACTLY a `[dialects]` table: a valid section beside a
            // typo'd sibling (`[dialect]`) must not silently drop the
            // typo'd row — reject naming every top-level key found
            if overlay.len() != 1 || !overlay.contains_key("dialects") {
                return Err(format!(
                    "user catalog overlay is invalid: expected exactly a `[dialects]` \
                     table, found keys: {}",
                    overlay
                        .keys()
                        .map(String::as_str)
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            let od = overlay
                .get("dialects")
                .and_then(|v| v.as_table())
                .ok_or_else(|| {
                    "user catalog overlay is invalid: `dialects` must be a table".to_string()
                })?;
            merge_tables(&mut patches, &toml::Value::Table(od.clone()));
        }

        let mut catalog = Self::embedded();
        let Some(patch_rows) = patches.as_table() else {
            return Ok(catalog);
        };
        for (selector, patch_val) in patch_rows {
            let merged_val = if let Some(existing) = catalog.dialects.get(selector) {
                let mut base_val =
                    toml::Value::try_from(existing).map_err(|e| format!("{selector}: {e}"))?;
                // Match TOML-level merge semantics: an untouched default
                // `[flags]` block should not prevent an overlay's `[flags]`
                // table from defaulting `structured = true`.
                if existing.flags == Flags::default() {
                    if let Some(t) = base_val.as_table_mut() {
                        t.remove("flags");
                    }
                }
                merge_tables(&mut base_val, patch_val);
                base_val
            } else {
                patch_val.clone()
            };
            let dialect: Dialect = merged_val.try_into().map_err(|e| e.to_string())?;
            catalog.dialects.insert(selector.clone(), dialect);
        }
        Ok(catalog)
    }

    /// Overlay another catalog on top (user wins per key).
    pub fn overlay(&mut self, other: Catalog) {
        for (k, v) in other.dialects {
            self.dialects.insert(k, v);
        }
    }

    /// Look a dialect up by exact `vendor/model` id.
    pub fn get(&self, model_id: &str) -> Option<&Dialect> {
        self.dialects.get(model_id)
    }
}

/// Recursively merge TOML values per leaf: `src` wins field by field;
/// scalar/array leaves replace, tables recurse. Unknown selectors
/// create new rows.
fn merge_tables(dst: &mut toml::Value, src: &toml::Value) {
    if let (Some(d), Some(s)) = (dst.as_table_mut(), src.as_table()) {
        for (k, v) in s {
            match d.get_mut(k) {
                Some(slot) if slot.is_table() && v.is_table() => merge_tables(slot, v),
                _ => {
                    d.insert(k.clone(), v.clone());
                }
            }
        }
    }
}

/// Convert a JSON value into a TOML value for the runtime-catalog merge.
/// JSON `null`s have no TOML representation — they drop out of tables
/// (a null leaf means "unset", never an explicit empty string).
fn json_to_toml(v: &serde_json::Value) -> toml::Value {
    match v {
        serde_json::Value::Null => toml::Value::String(String::new()),
        serde_json::Value::Bool(b) => toml::Value::Boolean(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                toml::Value::Integer(i)
            } else if let Some(u) = n.as_u64() {
                toml::Value::Integer(u as i64)
            } else {
                toml::Value::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => toml::Value::String(s.clone()),
        serde_json::Value::Array(items) => {
            toml::Value::Array(items.iter().map(json_to_toml).collect())
        }
        serde_json::Value::Object(map) => {
            let mut table = toml::Table::new();
            for (k, item) in map {
                if item.is_null() {
                    continue;
                }
                table.insert(k.clone(), json_to_toml(item));
            }
            toml::Value::Table(table)
        }
    }
}

/// A parsed model selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selector {
    /// Vendor prefix.
    pub vendor: String,
    /// Model id within the vendor.
    pub model: String,
    /// Optional effort suffix.
    pub effort: Option<String>,
}

impl Selector {
    /// The `vendor/model` id without effort.
    pub fn model_id(&self) -> String {
        format!("{}/{}", self.vendor, self.model)
    }
}

/// Selector parse failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorError {
    /// Missing the `vendor/model` slash.
    MissingVendor,
    /// Empty vendor or model component.
    EmptyPart,
}

impl std::fmt::Display for SelectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SelectorError::MissingVendor => write!(f, "selector needs vendor/model, got no '/'"),
            SelectorError::EmptyPart => write!(f, "selector vendor and model must be non-empty"),
        }
    }
}
impl std::error::Error for SelectorError {}

/// Parse `vendor/model[@effort]`. Effort uses `@` because model ids may
/// contain colons (e.g. Ollama tags like `qwen3:32b`).
pub fn parse_selector(s: &str) -> Result<Selector, SelectorError> {
    let (base, effort) = match s.rsplit_once('@') {
        Some((b, e)) => (b, Some(e.to_string())),
        None => (s, None),
    };
    let Some((vendor, model)) = base.split_once('/') else {
        return Err(SelectorError::MissingVendor);
    };
    if vendor.is_empty() || model.is_empty() {
        return Err(SelectorError::EmptyPart);
    }
    Ok(Selector {
        vendor: vendor.to_string(),
        model: model.to_string(),
        effort,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    // ── MODEL-06 · runtime catalog ──────────────────────────────────

    /// Unique temp dir per call (no tempfile dependency in this crate).
    fn temp_data_root(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-dialect-catalog-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn runtime_json(version: &str, model: &str, context: u32) -> serde_json::Value {
        serde_json::json!({
            "version": version,
            "dialects": {
                model: { "context": context }
            }
        })
    }

    #[test]
    fn version_marker_compares_semver_numerically() {
        assert!(catalog_version_is_newer("99.0.0"));
        let bumped = format!(
            "{}.999",
            CATALOG_VERSION
                .rsplit_once('.')
                .map(|(a, _)| a.to_string())
                .unwrap_or_else(|| CATALOG_VERSION.to_string())
        );
        assert!(
            catalog_version_is_newer(&bumped),
            "same-minor higher patch counts as newer: {bumped}"
        );
        assert!(
            !catalog_version_is_newer(CATALOG_VERSION),
            "equal is not newer"
        );
        assert!(!catalog_version_is_newer("0.0.1"));
        assert!(!catalog_version_is_newer("not-a-version"));
        assert!(!catalog_version_is_newer(""));
    }

    #[test]
    fn runtime_catalog_roundtrips_through_disk() {
        let root = temp_data_root("roundtrip");
        assert!(
            load_runtime_catalog(&root).is_none(),
            "missing file is None"
        );
        store_runtime_catalog(&root, &runtime_json("99.0.0", "vendor/model", 123_456)).unwrap();
        let loaded = load_runtime_catalog(&root).expect("fresh file loads");
        assert_eq!(loaded["dialects"]["vendor/model"]["context"], 123_456);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_or_malformed_runtime_catalog_is_ignored() {
        let root = temp_data_root("stale");
        // stale version: embedded wins, the file is not an error
        store_runtime_catalog(&root, &runtime_json("0.0.1", "vendor/model", 1)).unwrap();
        assert!(load_runtime_catalog(&root).is_none());
        // same version is not newer either
        store_runtime_catalog(&root, &runtime_json(CATALOG_VERSION, "vendor/model", 1)).unwrap();
        assert!(load_runtime_catalog(&root).is_none());
        // malformed JSON
        std::fs::write(root.join("catalog.json"), "{not json").unwrap();
        assert!(load_runtime_catalog(&root).is_none());
        // fresh version but no `dialects` object: invalid shape
        store_runtime_catalog(&root, &serde_json::json!({"version": "99.0.0"})).unwrap();
        assert!(load_runtime_catalog(&root).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runtime_merge_sits_between_embedded_and_user_overlays() {
        let root = temp_data_root("merge");
        // the runtime file enriches an EMBEDDED row leaf-wise and adds a
        // brand-new selector
        store_runtime_catalog(
            &root,
            &runtime_json("99.0.0", "anthropic/claude-sonnet-5", 777_777),
        )
        .unwrap();
        let runtime = load_runtime_catalog(&root);
        let with_runtime = Catalog::merged_embedded_with_runtime(runtime.as_ref(), []).unwrap();
        let runtime_row = with_runtime.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(runtime_row.context, 777_777, "runtime leaf won");
        // wire/base_url survive: the runtime layer is a leaf merge, not
        // a whole-row replacement
        assert_eq!(runtime_row.wire, Wire::AnthropicMessages);
        assert_eq!(
            runtime_row.base_url.as_deref(),
            Some("https://api.anthropic.com")
        );
        assert!(
            with_runtime.get("runtime-only/new-model").is_none(),
            "runtime layer only carried the one selector"
        );

        // user overlay wins OVER the runtime file: same leaf, later layer
        let overlay = "[dialects.\"anthropic/claude-sonnet-5\"]\ncontext = 1\n\n\
                       [dialects.\"runtime-only/new-model\"]\nwire = \"openai_chat\"\n";
        let merged = Catalog::merged_embedded_with_runtime(runtime.as_ref(), [overlay]).unwrap();
        assert_eq!(
            merged.get("anthropic/claude-sonnet-5").unwrap().context,
            1,
            "--dialects overlay beats the runtime file"
        );
        let synth = merged.get("runtime-only/new-model").unwrap();
        assert_eq!(
            synth.wire,
            Wire::OpenaiChat,
            "overlay's new selector landed"
        );
        assert_eq!(
            synth.base_url, None,
            "overlay row keeps only what it sets (embedded has no such row)"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn runtime_merge_rejects_unknown_row_keys_strictly() {
        let root = temp_data_root("strict");
        store_runtime_catalog(
            &root,
            &serde_json::json!({
                "version": "99.0.0",
                "dialects": { "vendor/typo": { "cotnext": 1 } }
            }),
        )
        .unwrap();
        let runtime = load_runtime_catalog(&root);
        let err = Catalog::merged_embedded_with_runtime(runtime.as_ref(), []).unwrap_err();
        assert!(
            err.contains("cotnext"),
            "unknown runtime keys name the key like overlays do: {err}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    // ── WP-05 · models.dev converter (runtime catalog + models-sync) ──

    /// A slice of models.dev `api.json` exercising every branch of the
    /// converter: static and dynamic providers, plans, routers, curated
    /// selectors, non-tool models, every flag and price tier.
    fn models_dev_fixture() -> serde_json::Value {
        serde_json::json!({
            "anthropic": { "id": "anthropic", "api": null, "env": ["ANTHROPIC_API_KEY"],
                "models": { "claude-sonnet-5": { "id": "claude-sonnet-5", "tool_call": true } } },
            "deepseek": { "id": "deepseek", "api": "https://api.deepseek.com",
                "env": ["DEEPSEEK_API_KEY"], "doc": "https://api-docs.deepseek.com/quick_start/pricing",
                "models": {
                    "deepseek-v4-pro": { "id": "deepseek-v4-pro", "tool_call": true, "reasoning": true,
                        "structured_output": true,
                        "reasoning_options": [{"type": "toggle"}, {"type": "effort", "values": ["low", "high", "max"]}],
                        "modalities": {"input": ["text"]},
                        "limit": {"context": 1048576, "output": 393216},
                        "cost": {"input": 0.66, "output": 1.98, "cache_read": 0.022, "cache_write": 0} },
                    "deepseek-chat": { "id": "deepseek-chat", "tool_call": false },
                    "deepseek-flash": { "id": "deepseek-flash", "tool_call": true,
                        "modalities": {"input": ["text", "image"]} }
                } },
            "openrouter": { "id": "openrouter", "api": "https://openrouter.ai/api/v1",
                "env": ["OPENROUTER_API_KEY"],
                "models": {
                    "anthropic/claude-sonnet-4.6": { "id": "anthropic/claude-sonnet-4.6", "tool_call": true,
                        "reasoning": true,
                        "reasoning_options": [{"type": "effort", "values": ["none", "low", "max"]}],
                        "modalities": {"input": ["text", "image", "pdf"]},
                        "cost": {"input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75} },
                    "openai/gpt-5.2": { "id": "openai/gpt-5.2", "tool_call": true, "reasoning": true,
                        "reasoning_options": [{"type": "effort", "values": ["none", "low", "xhigh"]}],
                        "structured_output": false,
                        "cost": {"input": 1.75, "output": 14, "cache_read": 0.175} },
                    "plain/model": { "id": "plain/model", "tool_call": true, "reasoning": false }
                } },
            "acme": { "id": "acme", "api": "https://acme.example/v1", "env": ["ACME_API_KEY"],
                "models": { "m": { "id": "m", "tool_call": true } } },
            "acme-plan": { "id": "acme-plan", "api": "https://acme.example/plan/v1", "env": ["ACME_API_KEY"],
                "models": { "m": { "id": "m", "tool_call": true, "cost": {"input": 0, "output": 0} } } },
            "vertex": { "id": "vertex", "api": null, "env": [], "models": {} }
        })
    }

    #[test]
    fn models_dev_conversion_selects_refresh_rows_and_skips_the_rest() {
        let doc = convert_models_dev_json_at(&models_dev_fixture(), "2026.12.16").unwrap();
        assert_eq!(doc["version"], "2026.12.16");
        let rows = doc["dialects"].as_object().unwrap();
        let mut selectors: Vec<&str> = rows.keys().map(String::as_str).collect();
        selectors.sort();
        assert_eq!(
            selectors,
            [
                "acme-plan/m",
                "deepseek/deepseek-v4-pro",
                "openrouter/anthropic/claude-sonnet-4.6",
                "openrouter/openai/gpt-5.2",
            ],
            "kept: static first-party endpoints, plans, router reasoning models"
        );
        // dropped: a vendor without a static endpoint (anthropic), a model
        // without tool calling, a curated selector, a router's non-reasoning
        // model, and a vendor outside the refresh allowlist
        for absent in [
            "anthropic/claude-sonnet-5",
            "deepseek/deepseek-chat",
            "deepseek/deepseek-flash",
            "openrouter/plain/model",
            "acme/m",
        ] {
            assert!(rows.get(absent).is_none(), "{absent} must not be emitted");
        }
    }

    #[test]
    fn models_dev_conversion_emits_the_full_catalog_row() {
        let doc = convert_models_dev_json_at(&models_dev_fixture(), "2026.12.16").unwrap();
        let pro = &doc["dialects"]["deepseek/deepseek-v4-pro"];
        assert_eq!(
            pro,
            &serde_json::json!({
                "wire": "openai_chat",
                "base_url": "https://api.deepseek.com",
                "api_key_env": "DEEPSEEK_API_KEY",
                "doc_url": "https://api-docs.deepseek.com/quick_start/pricing",
                "context": 1048576,
                "max_output": 393216,
                "input": ["text"],
                "cache": "key",
                "efforts": ["low", "high", "max"],
                "priced": true,
                "price": {
                    "input_per_mtok": 0.66,
                    "output_per_mtok": 1.98,
                    "cache_read_per_mtok": 0.022
                },
                "flags": {
                    "reasoning_field": "reasoning_effort",
                    "replay_reasoning": true,
                    "tools": true
                }
            })
        );
        // an Anthropic model behind a router: explicit breakpoints, the
        // Claude tool schema, OpenRouter's reasoning object, every tier
        let claude = &doc["dialects"]["openrouter/anthropic/claude-sonnet-4.6"];
        assert_eq!(claude["wire"], "openai_chat");
        assert_eq!(claude["cache"], "control");
        assert_eq!(claude["input"], serde_json::json!(["text", "image"]));
        assert_eq!(claude["efforts"], serde_json::json!(["low", "max"]));
        assert_eq!(
            claude["price"],
            serde_json::json!({
                "input_per_mtok": 3.0,
                "output_per_mtok": 15.0,
                "cache_read_per_mtok": 0.3,
                "cache_write_per_mtok": 3.75
            })
        );
        assert_eq!(
            claude["flags"],
            serde_json::json!({
                "reasoning_field": "reasoning",
                "replay_reasoning": true,
                "tool_dialect": "claude_edit",
                "tools": true
            })
        );
        // an OpenAI reasoning model behind a router: codex patch schema,
        // an explicit vendor "no" for structured output rides along
        let gpt = &doc["dialects"]["openrouter/openai/gpt-5.2"];
        assert_eq!(gpt["flags"]["tool_dialect"], "codex_patch");
        assert_eq!(gpt["flags"]["structured"], false);
        assert_eq!(gpt["efforts"], serde_json::json!(["low", "xhigh"]));
        assert_eq!(gpt["input"], serde_json::json!(["text"]));
        // a subscription plan publishes 0/0: unpriced, no price table
        let plan = &doc["dialects"]["acme-plan/m"];
        assert_eq!(plan["priced"], false);
        assert!(plan.get("price").is_none());
        assert_eq!(plan["cache"], "off");
        assert_eq!(plan["flags"], serde_json::json!({ "tools": true }));
        assert!(plan.get("max_output").is_none());
    }

    #[test]
    fn models_dev_conversion_rejects_unusable_documents() {
        assert!(convert_models_dev_json_at(&serde_json::json!([]), "1.0.0").is_err());
        assert!(convert_models_dev_json_at(&serde_json::json!({}), "1.0.0").is_err());
        let only_dynamic =
            serde_json::json!({ "anthropic": { "api": null, "env": ["X"], "models": {} } });
        assert!(convert_models_dev_json_at(&only_dynamic, "1.0.0").is_err());
    }

    #[test]
    fn models_dev_document_roundtrips_through_the_runtime_catalog() {
        // the shape `ka models --update` stores is the shape startup loads
        let doc = convert_models_dev_json_at(&models_dev_fixture(), "2026.12.16").unwrap();
        assert!(
            catalog_version_is_newer("2026.12.16"),
            "a date version beats every 0.x build"
        );
        let root = temp_data_root("models-dev");
        store_runtime_catalog(&root, &doc).unwrap();
        let runtime = load_runtime_catalog(&root);
        assert!(runtime.is_some(), "converted document loads");
        let merged = Catalog::merged_embedded_with_runtime(runtime.as_ref(), []).unwrap();
        // a refreshed row lands typed, every field intact
        let pro = merged
            .get("deepseek/deepseek-v4-pro")
            .expect("refreshed row merged");
        assert_eq!(pro.wire, Wire::OpenaiChat);
        assert_eq!(pro.context, 1_048_576);
        assert_eq!(pro.max_output, 393_216);
        assert_eq!(pro.cache, Cache::Key);
        assert_eq!(
            pro.efforts,
            vec!["low".to_string(), "high".to_string(), "max".to_string()]
        );
        assert!(pro.priced);
        assert_eq!(pro.price.input_per_mtok, 0.66);
        assert_eq!(pro.price.cache_read_per_mtok, Some(0.022));
        assert_eq!(pro.price.cache_write_per_mtok, None);
        assert!(pro.flags.replay_reasoning);
        assert_eq!(
            pro.flags.reasoning_field.as_deref(),
            Some("reasoning_effort")
        );
        assert!(pro.flags.tools);
        assert!(pro.flags.structured, "a flags table defaults structured on");
        let claude = merged
            .get("openrouter/anthropic/claude-sonnet-4.6")
            .unwrap();
        assert_eq!(claude.flags.tool_dialect, ToolDialect::ClaudeEdit);
        assert_eq!(claude.price.cache_write_rate(Cache::Control), 3.75);
        // the curated row was never re-priced by the refresh
        let flash = merged.get("deepseek/deepseek-flash").unwrap();
        assert_eq!(flash.price.input_per_mtok, 0.30);
        assert_eq!(flash.flags.tool_dialect, ToolDialect::ClaudeEdit);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refresh_version_is_the_utc_day() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(civil_from_days(20_803), (2026, 12, 16));
        // never behind the embedded build, and later days sort later
        let today = refresh_version();
        assert!(catalog_version_is_newer(&today), "{today}");
    }

    #[test]
    fn price_tiers_default_from_the_cache_mode() {
        let base = Price {
            input_per_mtok: 2.0,
            output_per_mtok: 10.0,
            ..Price::default()
        };
        // Anthropic-style breakpoints: reads at a tenth, writes at 1.25×
        assert_eq!(base.cache_read_rate(), 0.2);
        assert_eq!(base.cache_write_rate(Cache::Control), 2.5);
        // key / implicit caching carries no write surcharge
        assert_eq!(base.cache_write_rate(Cache::Key), 2.0);
        assert_eq!(base.cache_write_rate(Cache::Off), 2.0);
        // a published tier always wins
        let tiered = Price {
            input_per_mtok: 2.0,
            output_per_mtok: 10.0,
            cache_read_per_mtok: Some(0.1),
            cache_write_per_mtok: Some(4.0),
        };
        assert_eq!(tiered.cache_read_rate(), 0.1);
        assert_eq!(tiered.cache_write_rate(Cache::Key), 4.0);
        // optional tiers are absent from TOML round-trips unless set
        let text = toml::to_string(&tiered).unwrap();
        assert!(text.contains("cache_read_per_mtok = 0.1"));
        assert!(!toml::to_string(&base).unwrap().contains("cache_"));
        let parsed: Price = toml::from_str(
            "input_per_mtok = 3.0\noutput_per_mtok = 15.0\ncache_read_per_mtok = 0.3\n",
        )
        .unwrap();
        assert_eq!(parsed.cache_read_per_mtok, Some(0.3));
        assert_eq!(parsed.cache_write_per_mtok, None);
    }

    #[test]
    fn dialect_row_accepts_the_new_knob_strictly() {
        let d = Catalog::parse(concat!(
            "[dialects.\"x/y\"]\nwire = \"anthropic_messages\"\n",
            "cache = \"control\"\ncache_ttl = \"1h\"\nstream_idle_timeout_ms = 1500\n",
            "[dialects.\"x/y\".flags]\nadaptive_thinking = true\nreplay_reasoning = true\n",
            "[dialects.\"x/y\".price]\ninput_per_mtok = 1.0\noutput_per_mtok = 5.0\n",
            "cache_read_per_mtok = 0.1\ncache_write_per_mtok = 1.25\n",
        ))
        .unwrap();
        let d = d.get("x/y").unwrap();
        assert_eq!(d.cache_ttl.as_deref(), Some("1h"));
        assert_eq!(d.stream_idle_timeout_ms, 1_500);
        assert!(d.flags.adaptive_thinking);
        assert_eq!(d.price.cache_write_per_mtok, Some(1.25));
        // defaults: the 300s idle bound, no TTL, manual thinking
        let plain = Catalog::parse("[dialects.\"x/z\"]\nwire = \"openai_chat\"\n").unwrap();
        let plain = plain.get("x/z").unwrap();
        assert_eq!(plain.stream_idle_timeout_ms, 300_000);
        assert_eq!(plain.cache_ttl, None);
        assert!(!plain.flags.adaptive_thinking);
        // a typo'd knob names itself
        let err = Catalog::parse("[dialects.\"x/t\"]\nwire = \"openai_chat\"\ncache_tt = \"1h\"\n")
            .unwrap_err()
            .to_string();
        assert!(err.contains("cache_tt"), "{err}");
    }

    #[test]
    fn embedded_catalog_carries_the_claude_plan_rows() {
        let c = Catalog::embedded();
        for id in ["claude-plan/claude-sonnet-5", "claude-plan/claude-opus-4"] {
            let d = c
                .get(id)
                .unwrap_or_else(|| panic!("missing curated row {id}"));
            assert_eq!(d.wire, Wire::AnthropicMessages, "{id}");
            assert_eq!(
                d.base_url.as_deref(),
                Some("https://api.anthropic.com"),
                "{id}"
            );
            assert_eq!(d.auth.as_deref(), Some("passport"), "{id}");
            assert_eq!(
                d.api_key_env, None,
                "{id}: subscription rows carry no env key"
            );
            assert!(!d.priced, "{id}: never fabricate subscription costs");
        }
    }

    #[test]
    fn seeded_rows_never_fabricate_pricing() {
        // curated rows default to placeholder pricing (priced = false);
        // a seed row may claim real pricing only with positive price fields
        let c = Catalog::parse(EMBEDDED).unwrap();
        for (id, d) in &c.dialects {
            if d.priced {
                assert!(
                    d.price.input_per_mtok > 0.0,
                    "{id} priced without input cost"
                );
                assert!(
                    d.price.output_per_mtok > 0.0,
                    "{id} priced without output cost"
                );
            }
        }
    }

    #[test]
    fn deepseek_flash_row_is_verified_and_priced() {
        let c = Catalog::embedded();
        let d = c
            .get("deepseek/deepseek-flash")
            .expect("deepseek-flash row");
        assert_eq!(d.wire, Wire::OpenaiChat);
        assert_eq!(d.base_url.as_deref(), Some("https://api.deepseek.com"));
        assert_eq!(d.api_key_env.as_deref(), Some("DEEPSEEK_API_KEY"));
        assert_eq!(d.context, 1_000_000);
        assert_eq!(d.max_output, 384_000);
        assert!(d.priced, "peak pricing is vendor-verified");
        assert_eq!(d.price.input_per_mtok, 0.30);
        assert_eq!(d.price.output_per_mtok, 1.20);
    }

    #[test]
    fn models_dev_overlay_merges_with_real_pricing() {
        let c = Catalog::embedded();
        // z.ai api tier: real published pricing
        let zai = c.get("zai/glm-4.7").expect("zai api tier present");
        assert!(zai.priced);
        assert_eq!(
            zai.base_url.as_deref(),
            Some("https://api.z.ai/api/paas/v4")
        );
        assert_eq!(zai.api_key_env.as_deref(), Some("ZHIPU_API_KEY"));
        // z.ai coding plan: same key, different endpoint, unpriced plan
        let plan = c
            .get("zai-coding-plan/glm-5.3")
            .expect("zai coding plan present");
        assert_eq!(
            plan.base_url.as_deref(),
            Some("https://api.z.ai/api/coding/paas/v4")
        );
        assert!(!plan.priced, "subscription plan is not per-token priced");
        // curated rows keep their richer flags (not replaced by the overlay)
        let curated = c.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(curated.cache, Cache::Control);
    }

    #[test]
    fn opencode_go_rows_merge_from_overlay() {
        let c = Catalog::embedded();
        let k = c
            .get("opencode-go/kimi-k3")
            .expect("opencode-go/kimi-k3 row");
        assert_eq!(k.wire, Wire::OpenaiChat);
        assert_eq!(
            k.base_url.as_deref(),
            Some("https://opencode.ai/inference/go/openai/v1")
        );
        assert_eq!(k.api_key_env.as_deref(), Some("OPENCODE_API_KEY"));
        assert_eq!(k.context, 1_048_576);
        // the vendor raised the output limit to the full window (2026-12)
        assert_eq!(k.max_output, 1_048_576);
        assert!(k.priced, "OpenCode Go publishes real per-token pricing");
        assert_eq!(k.price.input_per_mtok, 3.0);
        assert_eq!(k.price.output_per_mtok, 15.0);
        // the enriched row carries every published tier and the cache mode
        assert_eq!(k.cache, Cache::Key);
        assert_eq!(k.price.cache_read_per_mtok, Some(0.3));
        assert_eq!(k.price.cache_write_per_mtok, Some(3.0));
        assert_eq!(k.input, vec![Modality::Text, Modality::Image]);
        assert!(k.flags.tools);
        // free preview rows carry 0/0 costs — not per-token pricing
        let free = c
            .get("opencode-go/cat-jam-free")
            .expect("opencode-go/cat-jam-free row");
        assert!(!free.priced);
    }

    #[test]
    fn packed_embedded_matches_parsed_toml() {
        let mut expected = Catalog::parse(MODELS_DEV).unwrap();
        expected.overlay(Catalog::parse(EMBEDDED).unwrap());
        let actual = Catalog::embedded();
        assert_eq!(actual, expected);
    }

    #[test]
    fn embedded_catalog_parses() {
        // generated data regressions must be loud: the embedded tables
        // parse, and the compiled catalog still carries rows
        assert!(Catalog::parse(MODELS_DEV).is_ok());
        let c = Catalog::embedded();
        assert!(c.dialects.len() >= 3);
        let d = c.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(d.wire, Wire::AnthropicMessages);
        assert_eq!(d.cache, Cache::Control);
        assert_eq!(d.base_url.as_deref(), Some("https://api.anthropic.com"));
        assert_eq!(d.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(d.flags.reasoning_field.as_deref(), Some("thinking"));
        // Sonnet 5 steers with effort levels: a token budget would 400
        assert!(d.flags.adaptive_thinking);
        assert!(d.effort_budgets.is_empty());
        let haiku = c.get("anthropic/claude-haiku-4.5").unwrap();
        assert!(!haiku.flags.adaptive_thinking);
        assert_eq!(haiku.effort_budgets.get("high"), Some(&16_384));
        let o = c.get("openai/gpt-5.1").unwrap();
        assert_eq!(o.wire, Wire::OpenaiResponses);
        assert_eq!(o.flags.tool_dialect, ToolDialect::CodexPatch);
        let q = c.get("ollama/qwen3-32b").unwrap();
        assert_eq!(q.first_byte_timeout_ms, 0);
        assert!(q.flags.replay_reasoning);
    }

    #[test]
    fn embedded_vision_rows_claim_image() {
        // the `input` claim is load-bearing: every wire hard-errors on
        // image-bearing turns without it, and the models.dev overlay
        // never backfills it (whole-row replacement). Pin the curated
        // vision rows so a stray edit cannot silently disable images.
        let c = Catalog::embedded();
        for id in [
            "anthropic/claude-sonnet-5",
            "openai/gpt-5.1",
            "openai/o3",
            "openai/o4-mini",
            "deepseek/deepseek-flash",
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
            assert!(
                d.input.iter().any(|m| matches!(m, Modality::Image)),
                "{id} must claim image input"
            );
        }
    }

    #[test]
    fn embedded_curated_rows_win_over_models_dev() {
        // the zai rows exist in the generated models.dev table without
        // efforts; the curated seed row must survive the overlay
        let c = Catalog::embedded();
        let glm = c.get("zai/glm-5.3-flash").expect("zai row present");
        assert_eq!(
            glm.efforts,
            vec!["low".to_string(), "high".to_string(), "max".to_string()]
        );
        assert!(glm.flags.reasoning_field.is_some());
        assert_eq!(glm.api_key_env.as_deref(), Some("ZHIPU_API_KEY"));
        assert_eq!(
            glm.base_url.as_deref(),
            Some("https://api.z.ai/api/paas/v4")
        );
    }

    #[test]
    fn unknown_keys_rejected() {
        let bad = "[dialects.\"x/y\"]\nwire = \"openai_chat\"\ncontext = 1\nbogus_key = true\n";
        let err = Catalog::parse(bad).unwrap_err().to_string();
        assert!(err.contains("bogus_key"), "got: {err}");
    }

    #[test]
    fn unknown_flag_rejected() {
        let bad = "[dialects.\"x/y\"]\nwire = \"openai_chat\"\ncontext = 1\n[dialects.\"x/y\".flags]\nmystery = 1\n";
        let err = Catalog::parse(bad).unwrap_err().to_string();
        assert!(err.contains("mystery"), "got: {err}");
    }

    #[test]
    fn flags_auth_header_and_api_version_parse_and_roundtrip() {
        let c = Catalog::parse(
            "[dialects.\"azure/deploy\"]\nwire = \"openai_chat\"\nbase_url = \"https://x.openai.azure.com/openai/v1\"\n[dialects.\"azure/deploy\".flags]\nauth_header = \"api-key\"\napi_version = \"2025-04-01-preview\"\n",
        )
        .unwrap();
        let d = c.get("azure/deploy").unwrap();
        assert_eq!(d.flags.auth_header.as_deref(), Some("api-key"));
        assert_eq!(d.flags.api_version.as_deref(), Some("2025-04-01-preview"));
        // unknown flags keys stay hard errors
        let err = Catalog::parse(
            "[dialects.\"x/y\"]\nwire = \"openai_chat\"\n[dialects.\"x/y\".flags]\nauth_hder = \"api-key\"\n",
        )
        .unwrap_err();
        assert!(err.to_string().contains("auth_hder"));
    }

    #[test]
    fn overlay_user_wins() {
        let mut c = Catalog::embedded();
        let over = Catalog::parse(
            "[dialects.\"anthropic/claude-sonnet-5\"]\nwire = \"anthropic_messages\"\ncontext = 123\n",
        )
        .unwrap();
        c.overlay(over);
        assert_eq!(c.get("anthropic/claude-sonnet-5").unwrap().context, 123);
    }

    #[test]
    fn partial_user_overlay_keeps_embedded_fields() {
        let c = Catalog::merged_embedded_with_overlays([
            "[dialects.\"anthropic/claude-sonnet-5\"]\ncontext = 123\n",
        ])
        .unwrap();
        let d = c.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(d.wire, Wire::AnthropicMessages);
        assert_eq!(d.base_url.as_deref(), Some("https://api.anthropic.com"));
        assert_eq!(d.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(d.context, 123);
        // unknown selectors create new rows
        let c = Catalog::merged_embedded_with_overlays([
            "[dialects.\"acme/new-model\"]\nwire = \"openai_chat\"\ncontext = 7\n",
        ])
        .unwrap();
        assert_eq!(c.get("acme/new-model").unwrap().context, 7);
        // multiple files compose LEAF-wise: b's merged row must not
        // revert a's context override back to the embedded value
        let c = Catalog::merged_embedded_with_overlays([
            "[dialects.\"anthropic/claude-sonnet-5\"]\ncontext = 123\n",
            "[dialects.\"anthropic/claude-sonnet-5\"]\nmax_output = 456\n",
        ])
        .unwrap();
        let d = c.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(d.context, 123, "earlier file's leaf survives");
        assert_eq!(d.max_output, 456, "later file's leaf applies");
        // a typo'd top-level section is a hard error, never a silent no-op
        let err = Catalog::merged_embedded_with_overlays(["[dialect]\ncontext = 1\n"]).unwrap_err();
        assert!(err.contains("dialect"), "got: {err}");
        // unknown keys still hard-error naming the key
        let err = Catalog::merged_embedded_with_overlays([
            "[dialects.\"acme/new-model\"]\nwire = \"openai_chat\"\nbogus_key = 1\n",
        ])
        .unwrap_err();
        assert!(err.contains("bogus_key"), "got: {err}");
    }

    #[test]
    fn transport_flag_parses_strictly_with_sse_default() {
        let c = Catalog::parse(concat!(
            "[dialects.\"a/default\"]\nwire = \"openai_responses\"\n",
            "[dialects.\"a/ws\"]\nwire = \"openai_responses\"\n",
            "[dialects.\"a/ws\".flags]\ntransport = \"websocket\"\n",
            "[dialects.\"a/auto\"]\nwire = \"openai_responses\"\n",
            "[dialects.\"a/auto\".flags]\ntransport = \"auto\"\n",
        ))
        .unwrap();
        assert_eq!(c.get("a/default").unwrap().flags.transport, Transport::Sse);
        assert_eq!(c.get("a/ws").unwrap().flags.transport, Transport::Websocket);
        assert_eq!(c.get("a/auto").unwrap().flags.transport, Transport::Auto);
        // default Sse stays out of serialized rows (runtime catalog compatibility)
        let text = toml::to_string(c.get("a/default").unwrap()).unwrap();
        assert!(!text.contains("transport"), "{text}");
        let text = toml::to_string(c.get("a/ws").unwrap()).unwrap();
        assert!(text.contains("transport = \"websocket\""), "{text}");
        let err = Catalog::parse(concat!(
            "[dialects.\"a/bad\"]\nwire = \"openai_responses\"\n",
            "[dialects.\"a/bad\".flags]\ntransport = \"grpc\"\n",
        ))
        .unwrap_err();
        assert!(err.to_string().contains("transport"), "{err}");
    }

    #[test]
    fn selectors_parse() {
        let s = parse_selector("openai/gpt-5.1@high").unwrap();
        assert_eq!(s.model_id(), "openai/gpt-5.1");
        assert_eq!(s.effort.as_deref(), Some("high"));
        let tagged = parse_selector("ollama/qwen3:32b").unwrap();
        assert_eq!(tagged.model_id(), "ollama/qwen3:32b");
        assert!(tagged.effort.is_none());
        assert!(parse_selector("nopath").unwrap_err() == SelectorError::MissingVendor);
        assert!(parse_selector("/model").unwrap_err() == SelectorError::EmptyPart);
    }

    #[test]
    fn tool_dialect_and_strict_tools_parse_strictly() {
        let toml = r#"
[dialects."acme/default"]
wire = "openai_chat"

[dialects."acme/claude"]
wire = "anthropic_messages"
[dialects."acme/claude".flags]
tool_dialect = "claude_edit"

[dialects."acme/codex"]
wire = "openai_responses"
[dialects."acme/codex".flags]
tool_dialect = "codex_patch"
strict_tools = true
"#;
        let c = Catalog::parse(toml).unwrap();
        let def = c.get("acme/default").unwrap();
        assert_eq!(def.flags.tool_dialect, ToolDialect::Native);
        assert!(!def.flags.strict_tools);

        let claude = c.get("acme/claude").unwrap();
        assert_eq!(claude.flags.tool_dialect, ToolDialect::ClaudeEdit);
        assert!(!claude.flags.strict_tools);

        let codex = c.get("acme/codex").unwrap();
        assert_eq!(codex.flags.tool_dialect, ToolDialect::CodexPatch);
        assert!(codex.flags.strict_tools);

        // Unknown variant rejected strictly
        let bad_variant = r#"
[dialects."acme/bad"]
wire = "openai_chat"
[dialects."acme/bad".flags]
tool_dialect = "vim_macro"
"#;
        let err = Catalog::parse(bad_variant).unwrap_err().to_string();
        assert!(err.contains("vim_macro"), "got: {err}");

        // Typo in strict_tools key rejected strictly
        let bad_key = r#"
[dialects."acme/bad"]
wire = "openai_chat"
[dialects."acme/bad".flags]
strict_tool = true
"#;
        let err2 = Catalog::parse(bad_key).unwrap_err().to_string();
        assert!(err2.contains("strict_tool"), "got: {err2}");
    }

    #[test]
    fn curated_tool_dialects_match_embedded_catalog() {
        let c = Catalog::embedded();
        for id in [
            "anthropic/claude-sonnet-5",
            "anthropic/claude-opus-4.6",
            "anthropic/claude-sonnet-4.6",
            "anthropic/claude-haiku-4.5",
            "claude-plan/claude-sonnet-5",
            "claude-plan/claude-opus-4",
            "deepseek/deepseek-flash",
            "deepseek/deepseek-v4",
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(d.flags.tool_dialect, ToolDialect::ClaudeEdit, "{id}");
            assert!(!d.flags.strict_tools, "{id}: strict_tools is opt-in");
        }
        for id in ["openai/gpt-5.1", "openai/gpt-5.2", "openai/gpt-5.4"] {
            let d = c.get(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(d.flags.tool_dialect, ToolDialect::CodexPatch, "{id}");
            assert!(!d.flags.strict_tools, "{id}");
        }
        let native = c.get("ollama/qwen3-32b").unwrap();
        assert_eq!(native.flags.tool_dialect, ToolDialect::Native);
    }

    /// The late-2026 first-party rows: vendor-accurate wire, cache mode,
    /// vision, effort levels, tool schema, reasoning replay and list
    /// prices (with cache tiers) — the facts the wires key off.
    #[test]
    fn curated_late_2026_rows_carry_their_vendor_facts() {
        let c = Catalog::embedded();
        let claude =
            |id: &str, wire_model: Option<&str>, input: f64, output: f64, read: f64, write: f64| {
                let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
                assert_eq!(d.wire, Wire::AnthropicMessages, "{id}");
                assert_eq!(d.wire_model.as_deref(), wire_model, "{id}");
                assert_eq!(d.cache, Cache::Control, "{id}");
                assert_eq!(d.input, vec![Modality::Text, Modality::Image], "{id}");
                assert_eq!(d.flags.tool_dialect, ToolDialect::ClaudeEdit, "{id}");
                assert!(d.flags.replay_reasoning, "{id}");
                assert!(d.priced, "{id}");
                assert_eq!(d.price.input_per_mtok, input, "{id}");
                assert_eq!(d.price.output_per_mtok, output, "{id}");
                assert_eq!(d.price.cache_read_per_mtok, Some(read), "{id}");
                assert_eq!(d.price.cache_write_per_mtok, Some(write), "{id}");
                d
            };
        // Claude 5 and 4.6: adaptive thinking, no token budget
        let sonnet5 = claude("anthropic/claude-sonnet-5", None, 2.0, 10.0, 0.2, 2.5);
        assert!(sonnet5.flags.adaptive_thinking);
        assert_eq!(sonnet5.context, 1_000_000);
        assert_eq!(sonnet5.efforts, vec!["low", "medium", "high", "max"]);
        let opus = claude(
            "anthropic/claude-opus-4.6",
            Some("claude-opus-4-6"),
            5.0,
            25.0,
            0.5,
            6.25,
        );
        assert!(opus.flags.adaptive_thinking && opus.effort_budgets.is_empty());
        assert_eq!(opus.context, 1_000_000);
        assert_eq!(opus.max_output, 128_000);
        let sonnet46 = claude(
            "anthropic/claude-sonnet-4.6",
            Some("claude-sonnet-4-6"),
            3.0,
            15.0,
            0.3,
            3.75,
        );
        assert!(sonnet46.flags.adaptive_thinking);
        // Haiku 4.5 rejects adaptive thinking: the manual budget stays
        let haiku = claude(
            "anthropic/claude-haiku-4.5",
            Some("claude-haiku-4-5"),
            1.0,
            5.0,
            0.1,
            1.25,
        );
        assert!(!haiku.flags.adaptive_thinking);
        assert_eq!(haiku.context, 200_000);
        assert_eq!(haiku.effort_budgets.get("medium"), Some(&8_192));
        // the plan tier mirrors the first-party Sonnet 5 row
        let plan = c.get("claude-plan/claude-sonnet-5").unwrap();
        assert!(plan.flags.adaptive_thinking && plan.flags.replay_reasoning);
        assert!(plan.effort_budgets.is_empty());
        assert_eq!(plan.context, 1_000_000);

        // OpenAI GPT-5 on the Responses API: implicit caching keyed per
        // strand, the Codex patch schema, encrypted reasoning replay
        for (id, context, input, output, read, efforts) in [
            (
                "openai/gpt-5.1",
                400_000u32,
                1.25,
                10.0,
                0.125,
                vec!["low", "medium", "high"],
            ),
            (
                "openai/gpt-5.2",
                400_000,
                1.75,
                14.0,
                0.175,
                vec!["low", "medium", "high", "xhigh"],
            ),
            (
                "openai/gpt-5.4",
                1_050_000,
                2.5,
                15.0,
                0.25,
                vec!["low", "medium", "high", "xhigh"],
            ),
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
            assert_eq!(d.wire, Wire::OpenaiResponses, "{id}");
            assert_eq!(
                d.base_url.as_deref(),
                Some("https://api.openai.com/v1"),
                "{id}"
            );
            assert_eq!(d.cache, Cache::Key, "{id}");
            assert_eq!(d.context, context, "{id}");
            assert_eq!(d.max_output, 128_000, "{id}");
            assert_eq!(d.input, vec![Modality::Text, Modality::Image], "{id}");
            assert_eq!(
                efforts.iter().map(|e| e.to_string()).collect::<Vec<_>>(),
                d.efforts,
                "{id}"
            );
            assert_eq!(d.flags.tool_dialect, ToolDialect::CodexPatch, "{id}");
            assert!(d.flags.replay_reasoning, "{id}");
            assert!(d.priced, "{id}");
            assert_eq!(d.price.input_per_mtok, input, "{id}");
            assert_eq!(d.price.output_per_mtok, output, "{id}");
            assert_eq!(d.price.cache_read_per_mtok, Some(read), "{id}");
        }

        // Google speaks the native Gemini wire (v1beta streamGenerateContent)
        for (id, wire_model, input, output, read) in [
            ("google/gemini-2.5-pro", None, 0.75, 3.75, 0.075),
            ("google/gemini-2.5-flash", None, 0.3, 2.5, 0.03),
            (
                "google/gemini-3-pro",
                Some("gemini-3.1-pro-preview"),
                2.0,
                12.0,
                0.2,
            ),
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
            assert_eq!(d.wire, Wire::GoogleGemini, "{id}");
            assert_eq!(d.wire_model.as_deref(), wire_model, "{id}");
            assert_eq!(
                d.base_url.as_deref(),
                Some("https://generativelanguage.googleapis.com"),
                "{id}"
            );
            assert_eq!(d.api_key_env.as_deref(), Some("GEMINI_API_KEY"), "{id}");
            assert_eq!(d.cache, Cache::Key, "{id}");
            assert_eq!(d.context, 1_048_576, "{id}");
            assert_eq!(d.input, vec![Modality::Text, Modality::Image], "{id}");
            assert!(d.flags.replay_reasoning, "{id}");
            assert!(d.priced, "{id}");
            assert_eq!(d.price.input_per_mtok, input, "{id}");
            assert_eq!(d.price.output_per_mtok, output, "{id}");
            assert_eq!(d.price.cache_read_per_mtok, Some(read), "{id}");
        }
        // 2.5 rows steer thinking with token budgets; Gemini 3+ with levels
        assert_eq!(
            c.get("google/gemini-2.5-pro")
                .unwrap()
                .effort_budgets
                .get("high"),
            Some(&24_576)
        );
        assert!(
            c.get("google/gemini-3-pro")
                .unwrap()
                .effort_budgets
                .is_empty()
        );
        // Bedrock Converse Stream rows: model ids stay url-encoded on the wire
        for id in [
            "bedrock/anthropic.claude-sonnet-4-6-v1:0",
            "bedrock/anthropic.claude-opus-4-6-v1:0",
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
            assert_eq!(d.wire, Wire::AwsBedrock, "{id}");
            assert_eq!(
                d.base_url.as_deref(),
                Some("https://bedrock-runtime.{region}.amazonaws.com"),
                "{id}"
            );
            assert_eq!(d.cache, Cache::Key, "{id}");
            assert!(d.input.contains(&Modality::Image), "{id}");
            assert!(!d.priced, "{id}");
        }

        // GLM-5.4 on all three tiers: always-on thinking replayed in tool
        // loops; OpenRouter carries the level in its `reasoning` object
        for (id, priced, endpoint, field) in [
            (
                "zai/glm-5.4",
                true,
                "https://api.z.ai/api/paas/v4",
                "reasoning_effort",
            ),
            (
                "zai-coding-plan/glm-5.4",
                false,
                "https://api.z.ai/api/coding/paas/v4",
                "reasoning_effort",
            ),
            (
                "openrouter/z-ai/glm-5.4",
                true,
                "https://openrouter.ai/api/v1",
                "reasoning",
            ),
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
            assert_eq!(d.wire, Wire::OpenaiChat, "{id}");
            assert_eq!(d.base_url.as_deref(), Some(endpoint), "{id}");
            assert_eq!(d.cache, Cache::Key, "{id}");
            assert!(d.context >= 1_000_000, "{id}: {}", d.context);
            assert_eq!(d.efforts, vec!["low", "high", "max"], "{id}");
            assert_eq!(d.input, vec![Modality::Text, Modality::Image], "{id}");
            assert!(d.flags.replay_reasoning, "{id}");
            assert_eq!(d.flags.reasoning_field.as_deref(), Some(field), "{id}");
            assert_eq!(d.priced, priced, "{id}");
        }
        assert_eq!(
            c.get("openrouter/z-ai/glm-5.3")
                .unwrap()
                .flags
                .reasoning_field
                .as_deref(),
            Some("reasoning")
        );

        // DeepSeek: `reasoning_content` must ride back inside tool loops;
        // V4 is served as deepseek-v4-pro at peak list price
        let v4 = c.get("deepseek/deepseek-v4").unwrap();
        assert_eq!(v4.wire_model.as_deref(), Some("deepseek-v4-pro"));
        assert!(v4.flags.replay_reasoning);
        assert_eq!(
            v4.flags.reasoning_field.as_deref(),
            Some("reasoning_effort")
        );
        assert_eq!(v4.price.input_per_mtok, 1.32);
        assert_eq!(v4.price.cache_read_per_mtok, Some(0.044));
        assert!(
            c.get("deepseek/deepseek-flash")
                .unwrap()
                .flags
                .replay_reasoning
        );

        // Kimi K2.5 and Qwen3 Coder: first-party endpoints, unpriced until
        // the vendors' numbers are verified
        for (id, vision, context) in [
            ("moonshot/kimi-k2.5", true, 262_144u32),
            ("qwen/qwen3-coder", false, 262_144),
        ] {
            let d = c.get(id).unwrap_or_else(|| panic!("{id} missing"));
            assert_eq!(d.wire, Wire::OpenaiChat, "{id}");
            assert_eq!(d.cache, Cache::Key, "{id}");
            assert_eq!(d.context, context, "{id}");
            assert_eq!(d.input.contains(&Modality::Image), vision, "{id}");
            assert!(d.flags.replay_reasoning, "{id}");
            assert!(!d.priced, "{id}");
        }
    }
}
