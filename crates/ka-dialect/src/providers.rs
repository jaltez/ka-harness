//! Provider registry: known vendors with their wire protocol, endpoint,
//! and API-key environment variable. Powers `ka providers`, the settings
//! panel, and synthetic dialects for unseeded models — any
//! `provider/model` selector on a registered provider works without a
//! catalog row. Synthetic rows are conservative-but-usable: tools are
//! enabled (every registered provider speaks them on its wire), while
//! structured output, server search, and reasoning replay stay off
//! until a catalog row confirms them; the context window is unknown (0).
//!
//! Curation (v2): official providers first and FEW — Anthropic, OpenAI,
//! Google, z.ai (API), z.ai (Coding Readonly), Claude plans, Azure OpenAI
//! and Azure AI Foundry — then community/alternative vendors, then local
//! runtimes last. The z.ai family is merged: legacy `zhipu`/`zhipuai`
//! selectors resolve to the z.ai provider (see [`find`]). The final display
//! order for both providers and catalog models is defined by [`vendor_rank`];
//! surfaces sort by it and inherit the order with no per-surface policy.
//!
//! Excluded entirely: Vertex AI and JWT-only flows, and mirrors/duplicates
//! of the first-party providers.

use crate::dialects::{Dialect, Flags, Wire};

/// One known provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provider {
    /// Selector vendor prefix (`groq/llama-…`).
    pub name: &'static str,
    /// Wire protocol spoken at the endpoint.
    pub wire: Wire,
    /// Base URL (OpenAI-compatible path included).
    pub base_url: &'static str,
    /// Env var holding the API key (None = keyless local or passport
    /// auth — see [`Provider::auth`]).
    pub key_env: Option<&'static str>,
    /// Authentication tier for synthetic dialects: `Some("passport")` =
    /// the bearer token comes from a registered `TokenSource`
    /// (ka-passport), never an env var. `None` = the standard
    /// env/dotenv/registry/keyring ladder over [`Provider::key_env`].
    pub auth: Option<&'static str>,
    /// Env var holding the per-resource endpoint (Azure OpenAI / Foundry).
    /// When set in the environment it overrides [`Provider::base_url`] for
    /// synthesized dialects.
    pub base_url_env: Option<&'static str>,
    /// Credential header override for synthesized dialects (`"api-key"` on
    /// Azure); `None` keeps the wire default.
    pub auth_header: Option<&'static str>,
    /// Default `api-version` query value for synthesized dialects.
    pub api_version: Option<&'static str>,
    /// One-line note for listings.
    pub note: &'static str,
}

/// The v2 registry, in display order: official first, community next,
/// local runtimes last (mirrored by [`vendor_rank`]).
pub const PROVIDERS: &[Provider] = &[
    // ── official (first and few) ────────────────────────────────
    Provider {
        name: "anthropic",
        wire: Wire::AnthropicMessages,
        base_url: "https://api.anthropic.com",
        key_env: Some("ANTHROPIC_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Claude models",
    },
    Provider {
        name: "openai",
        wire: Wire::OpenaiChat,
        base_url: "https://api.openai.com/v1",
        key_env: Some("OPENAI_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "GPT models",
    },
    Provider {
        name: "google",
        wire: Wire::GoogleGemini,
        base_url: "https://generativelanguage.googleapis.com",
        key_env: Some("GEMINI_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Gemini native API (thoughtSignature replay)",
    },
    Provider {
        name: "zai",
        wire: Wire::OpenaiChat,
        base_url: "https://api.z.ai/api/paas/v4",
        key_env: Some("ZHIPU_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "z.ai API — GLM models (absorbs the legacy zhipu entry)",
    },
    Provider {
        name: "zai-plan",
        wire: Wire::OpenaiChat,
        base_url: "https://api.z.ai/api/coding/paas/v4",
        key_env: Some("ZHIPU_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "z.ai Coding Readonly subscription endpoint",
    },
    Provider {
        name: "claude-plan",
        wire: Wire::AnthropicMessages,
        base_url: "https://api.anthropic.com",
        key_env: None,
        auth: Some("passport"),
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Claude Pro/Max subscription (OAuth via ka-passport)",
    },
    Provider {
        name: "azure",
        wire: Wire::OpenaiChat,
        base_url: "https://{resource}.openai.azure.com/openai/v1",
        key_env: Some("AZURE_OPENAI_API_KEY"),
        auth: None,
        base_url_env: Some("AZURE_OPENAI_ENDPOINT"),
        auth_header: Some("api-key"),
        api_version: Some("2025-04-01-preview"),
        note: "Azure OpenAI (api-key + api-version; Entra tokens ride Bearer)",
    },
    Provider {
        name: "azure-foundry",
        wire: Wire::OpenaiChat,
        base_url: "https://{resource}.services.ai.azure.com/openai/v1",
        key_env: Some("AZURE_FOUNDRY_API_KEY"),
        auth: None,
        base_url_env: Some("AZURE_FOUNDRY_ENDPOINT"),
        auth_header: Some("api-key"),
        api_version: Some("2025-04-01-preview"),
        note: "Azure AI Foundry (api-key + api-version; Entra tokens ride Bearer)",
    },
    // ── community / alternative ─────────────────────────────────
    Provider {
        name: "deepseek",
        wire: Wire::OpenaiChat,
        base_url: "https://api.deepseek.com",
        key_env: Some("DEEPSEEK_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "DeepSeek models",
    },
    Provider {
        name: "mistral",
        wire: Wire::OpenaiChat,
        base_url: "https://api.mistral.ai/v1",
        key_env: Some("MISTRAL_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Mistral models",
    },
    Provider {
        name: "groq",
        wire: Wire::OpenaiChat,
        base_url: "https://api.groq.com/openai/v1",
        key_env: Some("GROQ_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "ultra-fast open-model inference",
    },
    Provider {
        name: "cerebras",
        wire: Wire::OpenaiChat,
        base_url: "https://api.cerebras.ai/v1",
        key_env: Some("CEREBRAS_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "very fast Llama/Qwen inference",
    },
    Provider {
        name: "qwen",
        wire: Wire::OpenaiChat,
        base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        key_env: Some("DASHSCOPE_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Alibaba Qwen (DashScope)",
    },
    Provider {
        name: "moonshot",
        wire: Wire::OpenaiChat,
        base_url: "https://api.moonshot.cn/v1",
        key_env: Some("MOONSHOT_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Kimi models",
    },
    Provider {
        name: "perplexity",
        wire: Wire::OpenaiChat,
        base_url: "https://api.perplexity.ai",
        key_env: Some("PERPLEXITY_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Perplexity Sonar models (online search)",
    },
    Provider {
        name: "nebius",
        wire: Wire::OpenaiChat,
        base_url: "https://api.tokenfactory.nebius.com/v1",
        key_env: Some("NEBIUS_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Nebius Token Factory — hosted open models",
    },
    Provider {
        name: "sambanova",
        wire: Wire::OpenaiChat,
        base_url: "https://api.sambanova.ai/v1",
        key_env: Some("SAMBANOVA_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "SambaNova fast inference",
    },
    Provider {
        name: "upstage",
        wire: Wire::OpenaiChat,
        base_url: "https://api.upstage.ai/v1/solar",
        key_env: Some("UPSTAGE_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Upstage Solar models",
    },
    Provider {
        name: "xai",
        wire: Wire::OpenaiChat,
        base_url: "https://api.x.ai/v1",
        key_env: Some("XAI_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "Grok models",
    },
    Provider {
        name: "nvidia",
        wire: Wire::OpenaiChat,
        base_url: "https://integrate.api.nvidia.com/v1",
        key_env: Some("NVIDIA_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "NVIDIA AI Foundation models",
    },
    Provider {
        name: "opencode-go",
        wire: Wire::OpenaiChat,
        base_url: "https://opencode.ai/inference/go/openai/v1",
        key_env: Some("OPENCODE_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "OpenCode Go subscription gateway — open coding models",
    },
    Provider {
        name: "openrouter",
        wire: Wire::OpenaiChat,
        base_url: "https://openrouter.ai/api/v1",
        key_env: Some("OPENROUTER_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "gateway to 100+ models",
    },
    Provider {
        name: "together",
        wire: Wire::OpenaiChat,
        base_url: "https://api.together.xyz/v1",
        key_env: Some("TOGETHER_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "hosted open models",
    },
    Provider {
        name: "fireworks",
        wire: Wire::OpenaiChat,
        base_url: "https://api.fireworks.ai/inference/v1",
        key_env: Some("FIREWORKS_API_KEY"),
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "fast open-model inference",
    },
    // ── local runtimes (always last) ────────────────────────────
    Provider {
        name: "ollama",
        wire: Wire::OpenaiChat,
        base_url: "http://127.0.0.1:11434/v1",
        key_env: None,
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "local runtime",
    },
    Provider {
        name: "lmstudio",
        wire: Wire::OpenaiChat,
        base_url: "http://127.0.0.1:1234/v1",
        key_env: None,
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "local server",
    },
    Provider {
        name: "llamacpp",
        wire: Wire::OpenaiChat,
        base_url: "http://127.0.0.1:8080/v1",
        key_env: None,
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "llama.cpp server",
    },
    Provider {
        name: "vllm",
        wire: Wire::OpenaiChat,
        base_url: "http://127.0.0.1:8000/v1",
        key_env: None,
        auth: None,
        base_url_env: None,
        auth_header: None,
        api_version: None,
        note: "vLLM server (key optional at the endpoint)",
    },
];

/// Display tier for a vendor prefix — the stable ordering every catalog
/// listing and the model picker sort by (ascending; ties fall back to
/// the model id). Final order:
///
/// 1. official block — `anthropic` (0), `openai` (1), `google` (2),
///    `zai` (3), `zai-plan`/`zai-coding-plan` (4), `claude-plan` (5),
///    `azure` (6), `azure-foundry` (7)
/// 2. community / alternative vendors (500)
/// 3. local runtimes + discovered endpoints — `ollama`, `lmstudio`,
///    `llamacpp`, `vllm` (900)
pub fn vendor_rank(vendor: &str) -> u32 {
    match vendor {
        "anthropic" => 0,
        "openai" => 1,
        "google" => 2,
        "zai" => 3,
        "zai-plan" | "zai-coding-plan" => 4,
        "claude-plan" => 5,
        "azure" => 6,
        "azure-foundry" => 7,
        "ollama" | "lmstudio" | "llamacpp" | "vllm" => 900,
        _ => 500,
    }
}

/// Look a provider up by vendor prefix. Legacy z.ai aliases merge into
/// the canonical `zai` entry so `zhipu/model` and `zhipuai/model`
/// selectors keep synthesizing against the z.ai endpoint.
pub fn find(vendor: &str) -> Option<&'static Provider> {
    let canonical = match vendor {
        "zhipu" | "zhipuai" => "zai",
        other => other,
    };
    PROVIDERS.iter().find(|p| p.name == canonical)
}

/// Extra per-request header some vendors require on every call, when
/// any — the value is the request's session id (`SpeakRequest.session_id`,
/// usually the active strand). opencode-go routes by conversation and
/// rejects requests without a stable per-session id in
/// `x-opencode-session` (HTTP 400 `MissingSessionID`, observed live).
pub fn session_header(vendor: &str) -> Option<&'static str> {
    match vendor {
        "opencode-go" => Some("x-opencode-session"),
        _ => None,
    }
}

/// OpenRouter app attribution (`HTTP-Referer` + `X-Title`): the gateway
/// ranks apps by these headers, sent on every request to an
/// `openrouter.ai` endpoint.
pub const OPENROUTER_REFERER: &str = "https://github.com/jaltez/ka-harness";
pub const OPENROUTER_TITLE: &str = "ka";

/// Whether `base_url` targets OpenRouter (`openrouter.ai`, any scheme).
pub fn is_openrouter(base_url: &str) -> bool {
    base_url
        .strip_prefix("https://")
        .or_else(|| base_url.strip_prefix("http://"))
        .is_some_and(|rest| {
            rest.split(['/', '?', '#'])
                .next()
                .is_some_and(|host| host == "openrouter.ai" || host.ends_with(".openrouter.ai"))
        })
}

/// The OpenRouter attribution headers for a request: sent when the
/// dialect's endpoint targets `openrouter.ai` or the selector's vendor is
/// ka's `openrouter` registry name (a row routed through a mirror keeps
/// its attribution); empty for every other request.
pub fn attribution_headers(base_url: &str, vendor: &str) -> Vec<(String, String)> {
    if is_openrouter(base_url) || vendor == "openrouter" {
        vec![
            ("HTTP-Referer".to_string(), OPENROUTER_REFERER.to_string()),
            ("X-Title".to_string(), OPENROUTER_TITLE.to_string()),
        ]
    } else {
        Vec::new()
    }
}

/// Request headers a vendor's endpoint reads from the process
/// environment, when set: (header name, env var). OpenAI routes and
/// bills by organization / project when a key belongs to more than one.
pub fn env_headers(vendor: &str) -> &'static [(&'static str, &'static str)] {
    match vendor {
        "openai" => &[
            ("OpenAI-Organization", "OPENAI_ORG_ID"),
            ("OpenAI-Project", "OPENAI_PROJECT"),
        ],
        _ => &[],
    }
}

/// [`env_headers`] resolved against the process environment: one header
/// per variable that is set to a non-blank value.
pub fn resolved_env_headers(vendor: &str) -> Vec<(String, String)> {
    env_headers_with(vendor, |env| std::env::var(env).ok())
}

/// [`env_headers`] against an explicit variable lookup (the testable core).
pub fn env_headers_with(
    vendor: &str,
    lookup: impl Fn(&str) -> Option<String>,
) -> Vec<(String, String)> {
    env_headers(vendor)
        .iter()
        .filter_map(|(header, env)| {
            lookup(env)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .map(|value| (header.to_string(), value))
        })
        .collect()
}

/// Lowercased host of an `http(s)://host[:port]/...` URL.
fn url_host(url: &str) -> &str {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))
        .unwrap_or(url);
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    host_port
        .strip_prefix('[')
        .and_then(|b| b.split(']').next())
        .unwrap_or_else(|| host_port.split(':').next().unwrap_or(""))
}

/// Whether `base_url` / `vendor` names an Azure OpenAI or Azure AI Foundry
/// endpoint: those route credentials through `api-key` (Entra JWTs still
/// ride `Authorization: Bearer`) and usually append `api-version`.
pub fn is_azure_endpoint(base_url: &str, vendor: &str) -> bool {
    if matches!(vendor, "azure" | "azure-foundry") {
        return true;
    }
    let host = url_host(base_url).to_ascii_lowercase();
    host == "openai.azure.com"
        || host.ends_with(".openai.azure.com")
        || host == "services.ai.azure.com"
        || host.ends_with(".services.ai.azure.com")
        || host.ends_with(".cognitiveservices.azure.com")
        || host.ends_with(".ai.azure.com")
}

/// An Entra ID access token is a compact JWT (`header.payload.signature`,
/// header base64url of `{` → `eyJ`). Azure accepts one through
/// `Authorization: Bearer`, never through `api-key`.
pub fn is_entra_token(token: &str) -> bool {
    let token = token.trim();
    token.starts_with("eyJ")
        && token.split('.').count() == 3
        && token.split('.').all(|part| !part.is_empty())
}

/// Credential header + value prefix for one request. `default_header` is
/// the wire's native header (`"authorization"` for OpenAI-shaped wires,
/// `"x-api-key"` for Anthropic). `flags.auth_header` overrides it
/// (`"api-key"` / `"authorization"` / `"bearer"`); Azure endpoints default
/// to `api-key`, switching to `Authorization: Bearer` for Entra JWTs.
pub fn auth_header_for(
    default_header: &'static str,
    dialect: &Dialect,
    base_url: &str,
    vendor: &str,
    token: &str,
) -> (&'static str, &'static str) {
    let flag = dialect
        .flags
        .auth_header
        .as_deref()
        .map(str::trim)
        .filter(|f| !f.is_empty());
    if let Some(flag) = flag {
        if flag.eq_ignore_ascii_case("authorization") || flag.eq_ignore_ascii_case("bearer") {
            return ("authorization", "Bearer ");
        }
        if flag.eq_ignore_ascii_case("api-key") {
            return if is_entra_token(token) {
                ("authorization", "Bearer ")
            } else {
                ("api-key", "")
            };
        }
    }
    if flag.is_none() && is_azure_endpoint(base_url, vendor) {
        return if is_entra_token(token) {
            ("authorization", "Bearer ")
        } else {
            ("api-key", "")
        };
    }
    match default_header {
        "authorization" => ("authorization", "Bearer "),
        "x-api-key" => ("x-api-key", ""),
        other => (other, ""),
    }
}

/// Append `?api-version=<ver>` (or `&api-version=`) to `url` when the
/// dialect configures one; an existing query or `api-version` is kept.
pub fn with_api_version(url: String, dialect: &Dialect) -> String {
    let Some(version) = dialect
        .flags
        .api_version
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
    else {
        return url;
    };
    if url.contains("api-version=") {
        return url;
    }
    let sep = if url.contains('?') { '&' } else { '?' };
    format!("{url}{sep}api-version={}", encode_query_value(version))
}

fn encode_query_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Synthesize a dialect for `provider/model` when the catalog has no row.
/// Context window unknown (0); tools enabled (every registered provider
/// accepts tool calls on its wire); everything else conservative. A
/// provider's endpoint env var (`base_url_env`) overrides the static
/// default when set, and provider auth/version metadata rides `flags`.
pub fn synthetic_dialect(provider: &Provider, model: &str) -> Dialect {
    let base_url = provider
        .base_url_env
        .and_then(|var| std::env::var(var).ok())
        .map(|v| v.trim().trim_end_matches('/').to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| provider.base_url.to_string());
    Dialect {
        wire: provider.wire,
        base_url: Some(base_url),
        doc_url: None,
        api_key_env: provider.key_env.map(str::to_string),
        auth: provider.auth.map(str::to_string),
        wire_model: Some(model.to_string()),
        discovery: None,
        context: 0,
        max_output: 8_192,
        efforts: Vec::new(),
        input: Vec::new(),
        cache: Default::default(),
        ratio: 3.6,
        price: Default::default(),
        priced: false,
        flags: Flags {
            tools: true,
            auth_header: provider.auth_header.map(str::to_string),
            api_version: provider.api_version.map(str::to_string),
            ..Flags::default()
        },
        effort_budgets: Default::default(),
        first_byte_timeout_ms: 120_000,
        stream_idle_timeout_ms: 300_000,
        cache_ttl: None,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn registry_covers_expected_vendors() {
        for name in [
            "openai",
            "anthropic",
            "google",
            "groq",
            "deepseek",
            "qwen",
            "opencode-go",
            "openrouter",
            "ollama",
        ] {
            assert!(find(name).is_some(), "missing provider {name}");
        }
    }

    #[test]
    fn every_provider_name_is_unique() {
        let mut names: Vec<_> = PROVIDERS.iter().map(|p| p.name).collect();
        names.sort_unstable();
        let n = names.len();
        names.dedup();
        assert_eq!(n, names.len());
    }

    #[test]
    fn synthetic_dialect_carries_endpoint_and_key() {
        let p = find("groq").unwrap();
        let d = synthetic_dialect(p, "llama-3.3-70b-versatile");
        assert_eq!(
            d.base_url.as_deref(),
            Some("https://api.groq.com/openai/v1")
        );
        assert_eq!(d.api_key_env.as_deref(), Some("GROQ_API_KEY"));
        assert_eq!(d.wire, Wire::OpenaiChat);
        assert_eq!(d.wire_model.as_deref(), Some("llama-3.3-70b-versatile"));
    }

    #[test]
    fn opencode_go_selector_synthesizes_without_catalog_row() {
        // any opencode-go/<model> selector must resolve even when the
        // catalog has no row (gateway models churn faster than seeds)
        let p = find("opencode-go").unwrap();
        let d = synthetic_dialect(p, "some-future-model");
        assert_eq!(
            d.base_url.as_deref(),
            Some("https://opencode.ai/inference/go/openai/v1")
        );
        assert_eq!(d.api_key_env.as_deref(), Some("OPENCODE_API_KEY"));
        assert_eq!(d.wire, Wire::OpenaiChat);
    }

    #[test]
    fn synthetic_dialect_flags_are_conservative() {
        let p = find("groq").unwrap();
        let d = synthetic_dialect(p, "llama-3.3-70b-versatile");
        assert!(d.flags.tools, "registered providers accept tool calls");
        assert!(
            !d.flags.structured,
            "structured output stays off without a row"
        );
        assert!(
            !d.flags.server_search,
            "server search stays off without a row"
        );
        assert!(
            !d.flags.replay_reasoning,
            "reasoning replay stays off without a row"
        );
        assert_eq!(d.context, 0, "context window unknown without a row");
    }

    #[test]
    fn openrouter_attribution_targets_the_gateway_only() {
        let sent = attribution_headers("https://openrouter.ai/api/v1", "acme");
        assert_eq!(
            sent,
            vec![
                ("HTTP-Referer".to_string(), OPENROUTER_REFERER.to_string()),
                ("X-Title".to_string(), OPENROUTER_TITLE.to_string()),
            ]
        );
        assert_eq!(OPENROUTER_REFERER, "https://github.com/jaltez/ka-harness");
        // subdomains and either scheme count; look-alikes do not
        assert!(is_openrouter("http://openrouter.ai"));
        assert!(is_openrouter("https://api.openrouter.ai/api/v1?x=1"));
        for other in [
            "https://openrouter.ai.evil.example/v1",
            "https://notopenrouter.ai/api/v1",
            "https://example.com/openrouter.ai/v1",
            "",
        ] {
            assert!(!is_openrouter(other), "{other}");
            assert!(attribution_headers(other, "acme").is_empty(), "{other}");
        }
        // a row behind a mirror keeps its attribution through the vendor name
        assert_eq!(
            attribution_headers("https://mirror.example/v1", "openrouter").len(),
            2
        );
        assert!(attribution_headers("https://mirror.example/v1", "openai").is_empty());
    }

    #[test]
    fn openai_organization_and_project_headers_follow_the_environment() {
        // the mapping is data; a vendor without an entry never sends one
        assert_eq!(
            env_headers("openai"),
            [
                ("OpenAI-Organization", "OPENAI_ORG_ID"),
                ("OpenAI-Project", "OPENAI_PROJECT"),
            ]
        );
        assert!(env_headers("anthropic").is_empty());
        assert!(env_headers("openrouter").is_empty());
        let lookup = |env: &str| match env {
            "OPENAI_ORG_ID" => Some(" org-123 ".to_string()),
            "OPENAI_PROJECT" => Some("  ".to_string()),
            _ => None,
        };
        // set → sent trimmed; blank or unset → absent
        assert_eq!(
            env_headers_with("openai", lookup),
            vec![("OpenAI-Organization".to_string(), "org-123".to_string())]
        );
        assert!(env_headers_with("openai", |_| None).is_empty());
    }
    #[test]
    fn session_header_maps_opencode_go_only() {
        assert_eq!(session_header("opencode-go"), Some("x-opencode-session"));
        assert_eq!(session_header("openai"), None);
        assert_eq!(session_header("openrouter"), None);
    }

    #[test]
    fn keyless_locals_have_no_env() {
        for name in ["ollama", "lmstudio", "llamacpp", "vllm"] {
            assert!(find(name).unwrap().key_env.is_none());
        }
    }

    #[test]
    fn official_block_comes_first_and_locals_last() {
        let official: Vec<_> = PROVIDERS.iter().take(5).map(|p| p.name).collect();
        assert_eq!(
            official,
            ["anthropic", "openai", "google", "zai", "zai-plan"]
        );
        let last = PROVIDERS.last().unwrap().name;
        assert_eq!(last, "vllm");
        for p in PROVIDERS.iter().skip(PROVIDERS.len() - 4) {
            assert_eq!(vendor_rank(p.name), 900, "{} must be local-tier", p.name);
        }
        for name in ["anthropic", "openai", "google", "zai", "zai-plan"] {
            assert!(vendor_rank(name) < 500, "{name} must be official-tier");
        }
    }

    #[test]
    fn community_vendors_lote11_carry_endpoint_and_key() {
        let cases = [
            (
                "perplexity",
                "https://api.perplexity.ai",
                "PERPLEXITY_API_KEY",
            ),
            (
                "nebius",
                "https://api.tokenfactory.nebius.com/v1",
                "NEBIUS_API_KEY",
            ),
            (
                "sambanova",
                "https://api.sambanova.ai/v1",
                "SAMBANOVA_API_KEY",
            ),
            (
                "upstage",
                "https://api.upstage.ai/v1/solar",
                "UPSTAGE_API_KEY",
            ),
        ];
        for (name, base, key) in cases {
            let p = find(name).unwrap_or_else(|| panic!("missing provider {name}"));
            assert_eq!(p.base_url, base, "{name} base_url");
            assert_eq!(p.key_env, Some(key), "{name} key env");
            assert_eq!(p.wire, Wire::OpenaiChat, "{name} speaks openai_chat");
            assert_eq!(p.auth, None, "{name} uses the env-key ladder");
            assert_eq!(vendor_rank(name), 500, "{name} is community-tier");
            // synthetic dialects for the vendor keep the same shape
            let d = synthetic_dialect(p, "any-model");
            assert_eq!(d.base_url.as_deref(), Some(base));
            assert_eq!(d.api_key_env.as_deref(), Some(key));
            assert_eq!(d.auth, None);
        }
    }

    #[test]
    fn claude_plan_is_a_passport_vendor() {
        let p = find("claude-plan").expect("claude-plan registered");
        assert_eq!(p.wire, Wire::AnthropicMessages);
        assert_eq!(p.base_url, "https://api.anthropic.com");
        assert_eq!(p.key_env, None, "subscription rows carry no env key");
        assert_eq!(p.auth, Some("passport"), "token comes from ka-passport");
        // official tier (anthropic's plan vendor), after the z.ai family
        assert_eq!(vendor_rank("claude-plan"), 5);
        // the synthetic dialect mirrors the catalog row: passport auth,
        // no env key, subscription (unpriced) conservativeness
        let d = synthetic_dialect(p, "claude-sonnet-9");
        assert_eq!(d.auth.as_deref(), Some("passport"));
        assert_eq!(d.api_key_env, None);
        assert_eq!(d.wire, Wire::AnthropicMessages);
        assert!(!d.priced, "subscription: no per-token cost display");
    }

    #[test]
    fn zai_aliases_merge_into_canonical_provider() {
        for legacy in ["zhipu", "zhipuai"] {
            let p = find(legacy).unwrap();
            assert_eq!(p.name, "zai", "{legacy} must resolve to zai");
            assert_eq!(p.key_env, Some("ZHIPU_API_KEY"));
        }
    }

    #[test]
    fn vendor_rank_orders_catalog_listing() {
        let mut ids = [
            "zai-coding-plan/glm-4.7",
            "ollama/qwen3",
            "deepseek/deepseek-v3",
            "anthropic/claude-sonnet-5",
            "openai/gpt-5.1",
            "zai/glm-4.7",
            "google/gemini-3-pro",
        ];
        ids.sort_by_key(|id| {
            let vendor = id.split('/').next().unwrap_or(id);
            (vendor_rank(vendor), *id)
        });
        assert_eq!(
            ids,
            [
                "anthropic/claude-sonnet-5",
                "openai/gpt-5.1",
                "google/gemini-3-pro",
                "zai/glm-4.7",
                "zai-coding-plan/glm-4.7",
                "deepseek/deepseek-v3",
                "ollama/qwen3",
            ]
        );
    }
}
