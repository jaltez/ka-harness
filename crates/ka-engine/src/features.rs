//! Session feature toggles: the runtime overlay that decides which
//! capabilities the model sees. One grammar everywhere (CLI
//! `--disable`/`--enable`, `[features] disable` in ka.toml, `/features`
//! in the TUI, `Record::Change` snapshots in the strand) — the parsed
//! form is [`ka_protocol::FeatureSpec`].
//!
//! Disabling is fail-closed: the tool vanishes from the model-facing
//! specs AND a stray call is rejected by name at admit time. Disabling
//! never weakens the permission tiers — it only removes capabilities.
//! Bare mode (`--safe-mode`) outranks every toggle: nothing disabled by
//! bare mode can be re-enabled.

use std::collections::BTreeSet;

use ka_protocol::FeatureSpec;

/// Shared toggle state: the voice filters specs/admits through it, and
/// the hands that validate dynamically (delegate roster, lazy MCP calls)
/// hold a clone so their def()/execute() stay truthful.
pub type FeatureSlot = std::sync::Arc<parking_lot::RwLock<FeatureToggles>>;

/// Parse + validate `[features] disable` / `--disable` spec strings.
/// Unknown specs are a hard error naming them — strict-config culture,
/// same as unknown TOML keys.
pub fn parse_specs(specs: &[String]) -> Result<Vec<FeatureSpec>, String> {
    let mut parsed = Vec::with_capacity(specs.len());
    let mut bad = Vec::new();
    for s in specs {
        match s.parse() {
            Ok(spec) => parsed.push(spec),
            Err(_) => bad.push(s.clone()),
        }
    }
    if bad.is_empty() {
        Ok(parsed)
    } else {
        Err(format!(
            "unknown feature spec(s) {} — expected \
             agents|skills|mcp|hooks|web|lsp|debug|cron|monitor|generate_image \
             or mcp:<server>|skill:<name>|tool:<name>|agent:<name>",
            bad.join(", ")
        ))
    }
}

/// The live toggle set. `disabled` is a snapshot (persisted whole); the
/// live-MCP names feed the `server__tool` prefix matching. `allow` is
/// the positive allowlist (`[features] allow`): empty = everything,
/// non-empty = only those hands; `disable` wins over `allow`.
#[derive(Debug, Clone, Default)]
pub struct FeatureToggles {
    disabled: BTreeSet<FeatureSpec>,
    allow: Vec<String>,
    live_mcp: Vec<String>,
    sandbox: Option<String>,
}

impl FeatureToggles {
    /// A slot primed with the given disabled specs (engine bootstrap).
    pub fn slot(disabled: Vec<FeatureSpec>) -> FeatureSlot {
        Self::slot_with(disabled, Vec::new())
    }

    /// A slot primed with disabled specs AND the positive allowlist
    /// (engine bootstrap: `[features] disable` + `[features] allow`).
    pub fn slot_with(disabled: Vec<FeatureSpec>, allow: Vec<String>) -> FeatureSlot {
        std::sync::Arc::new(parking_lot::RwLock::new(Self {
            disabled: disabled.into_iter().collect(),
            allow,
            live_mcp: Vec::new(),
            sandbox: None,
        }))
    }

    /// The disabled specs, display-ordered (snapshot form).
    pub fn disabled_specs(&self) -> Vec<String> {
        self.disabled.iter().map(|s| s.to_string()).collect()
    }

    /// The positive allowlist entries (snapshot form; empty = no
    /// restriction).
    pub fn allow_entries(&self) -> Vec<String> {
        self.allow.clone()
    }

    /// Whether a spec is switched off.
    pub fn is_disabled(&self, spec: &FeatureSpec) -> bool {
        self.disabled.contains(spec)
    }

    /// Set one spec; returns whether the set changed.
    pub fn set(&mut self, spec: &FeatureSpec, enabled: bool) -> bool {
        if enabled {
            self.disabled.remove(spec)
        } else {
            self.disabled.insert(spec.clone())
        }
    }

    /// Replace the whole toggle snapshot + allowlist (strand restore).
    /// Live MCP names describe the world, not the toggles — they stay.
    pub fn replace_snapshot(
        &mut self,
        disabled: Vec<FeatureSpec>,
        allow: Vec<String>,
        sandbox: Option<String>,
    ) {
        self.disabled = disabled.into_iter().collect();
        self.allow = allow;
        self.sandbox = sandbox;
    }

    /// Snapshot strings for the strand `Change` record: the disabled
    /// specs plus one `allow:<entry>` string per allowlist entry.
    /// `allow:` is not a feature-spec grammar prefix, so the combined
    /// list round-trips unambiguously ([`split_snapshot`]).
    pub fn snapshot_specs(&self) -> Vec<String> {
        encode_snapshot(&self.disabled_specs(), &self.allow)
    }

    /// Names of the connected MCP servers (prefix matching for eager
    /// hands). Maintained by the engine as servers come and go.
    pub fn set_live_mcp(&mut self, names: Vec<String>) {
        self.live_mcp = names;
    }

    /// Whether one MCP server is usable (`mcp` and `mcp:<name>` both off).
    /// The disable spelling is matched through [`crate::mcp::wire_prefix`],
    /// so `mcp:my_srv` (the sanitized form the model sees) also disables
    /// a server configured as `my.srv`.
    pub fn server_enabled(&self, name: &str) -> bool {
        if self.disabled.contains(&FeatureSpec::Mcp) {
            return false;
        }
        let want = crate::mcp::wire_prefix(name);
        !self.disabled.iter().any(
            |spec| matches!(spec, FeatureSpec::McpServer(d) if crate::mcp::wire_prefix(d) == want),
        )
    }

    /// Whether the skills block of the system prompt is live, and one
    /// named skill within it.
    pub fn skills_enabled(&self) -> bool {
        !self.is_disabled(&FeatureSpec::Skills)
    }

    /// Whether the web tools (client or provider-native search) are
    /// offered at all — the fail-closed gate the wires honor for
    /// server-side search injection.
    pub fn web_enabled(&self) -> bool {
        !self.is_disabled(&FeatureSpec::Web)
    }

    /// Whether one named skill is offered.
    pub fn skill_enabled(&self, name: &str) -> bool {
        self.skills_enabled() && !self.is_disabled(&FeatureSpec::Skill(name.into()))
    }

    /// Whether one named subagent is offered.
    pub fn agent_enabled(&self, name: &str) -> bool {
        !self.is_disabled(&FeatureSpec::Agent(name.into()))
    }

    /// Whether config + file hooks run at all.
    pub fn hooks_enabled(&self) -> bool {
        !self.is_disabled(&FeatureSpec::Hooks)
    }

    /// The live sandbox-mode override (None = follows config).
    pub fn sandbox_override(&self) -> Option<&str> {
        self.sandbox.as_deref()
    }

    /// Record a sandbox-mode override.
    pub fn set_sandbox_override(&mut self, mode: Option<String>) {
        self.sandbox = mode;
    }

    /// Which disabled spec hides this tool, if any. `None` = visible.
    /// Prompt-side toggles (skills, hooks, individual agents) never hide
    /// a tool and are not consulted here.
    pub fn hidden_reason(&self, tool: &str) -> Option<FeatureSpec> {
        for spec in &self.disabled {
            let hit = match spec {
                FeatureSpec::Tool(name) => tool == name,
                FeatureSpec::Agents => {
                    tool == "delegate"
                        || tool == "tasks"
                        || tool == "external_agent"
                        || tool == "team"
                        || tool == "pathfinder"
                }
                FeatureSpec::Web => tool == "web_search" || tool == "web_fetch",
                FeatureSpec::Lsp => tool.starts_with("lsp_"),
                FeatureSpec::Debug => tool == "debug",
                FeatureSpec::Cron => tool == "cron",
                FeatureSpec::Monitor => tool == "monitor",
                FeatureSpec::GenerateImage => tool == "generate_image",
                // the meta hand is named `mcp`; lazy calls go through
                // `mcp_call`; eager hands are `server__tool` wire names
                FeatureSpec::Mcp => tool == "mcp" || tool == "mcp_call" || self.is_eager_mcp(tool),
                FeatureSpec::McpServer(server) => {
                    tool.starts_with(&crate::mcp::wire_prefix(server))
                }
                FeatureSpec::Skills
                | FeatureSpec::Hooks
                | FeatureSpec::Skill(_)
                | FeatureSpec::Agent(_) => false,
            };
            if hit {
                return Some(spec.clone());
            }
        }
        None
    }

    fn is_eager_mcp(&self, tool: &str) -> bool {
        self.live_mcp
            .iter()
            .any(|s| tool.starts_with(&crate::mcp::wire_prefix(s)))
    }

    /// Whether the positive allowlist admits this tool (`[features]
    /// allow`; empty = everything). Server entries admit the whole
    /// server: `mcp:<name>` admits that server's eager `server__tool`
    /// hands plus the lazy `mcp_call`/meta front hands (their
    /// per-call server validation stays with the dynamic hands), bare
    /// `mcp` admits all of MCP.
    pub fn tool_allowed(&self, tool: &str) -> bool {
        if self.allow.is_empty() {
            return true;
        }
        self.allow
            .iter()
            .any(|entry| match entry.strip_prefix("mcp:") {
                Some(server) => {
                    tool == "mcp"
                        || tool == "mcp_call"
                        || tool.starts_with(&crate::mcp::wire_prefix(server))
                }
                None if entry == "mcp" => {
                    tool == "mcp" || tool == "mcp_call" || self.is_eager_mcp(tool)
                }
                None => entry == tool,
            })
    }

    /// Whether the positive allowlist admits MCP for `name`'s hands at
    /// all: bare `mcp`, `mcp:<name>`, or one of its eager `server__tool`
    /// entries. An empty allowlist admits every server.
    pub fn server_allowed(&self, name: &str) -> bool {
        if self.allow.is_empty() {
            return true;
        }
        let prefix = crate::mcp::wire_prefix(name);
        self.allow.iter().any(|entry| {
            if entry == "mcp" {
                return true;
            }
            if let Some(raw) = entry.strip_prefix("mcp:") {
                return crate::mcp::wire_prefix(raw) == prefix;
            }
            entry.starts_with(&prefix)
        })
    }

    /// Whether the model may see this hand at all: not feature-toggled
    /// away and admitted by the allowlist. `disable` wins over
    /// `allow` (a tool in both is hidden).
    pub fn tool_visible(&self, tool: &str) -> bool {
        self.hidden_reason(tool).is_none() && self.tool_allowed(tool)
    }
}

/// Snapshot strings for the strand `Change` record: disabled specs
/// plus one `allow:<entry>` string per `[features] allow` entry.
/// `allow:` is not a feature-spec grammar prefix, so the combined list
/// round-trips unambiguously ([`split_snapshot`]).
pub fn encode_snapshot(disabled: &[String], allow: &[String]) -> Vec<String> {
    let mut out = disabled.to_vec();
    out.extend(allow.iter().map(|a| format!("allow:{a}")));
    out
}

/// Split a recorded snapshot list back into (disabled specs,
/// allowlist entries) — inverse of [`encode_snapshot`].
pub fn split_snapshot(list: &[String]) -> (Vec<String>, Vec<String>) {
    let mut specs = Vec::new();
    let mut allow = Vec::new();
    for s in list {
        match s.strip_prefix("allow:") {
            Some(entry) if !entry.is_empty() => allow.push(entry.to_string()),
            _ => specs.push(s.clone()),
        }
    }
    (specs, allow)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn toggles(specs: &[FeatureSpec]) -> FeatureToggles {
        FeatureToggles {
            disabled: specs.iter().cloned().collect(),
            allow: Vec::new(),
            live_mcp: vec!["github".into(), "jira".into()],
            sandbox: None,
        }
    }

    fn allowed(specs: &[FeatureSpec], allow: &[&str]) -> FeatureToggles {
        FeatureToggles {
            disabled: specs.iter().cloned().collect(),
            allow: allow.iter().map(|s| s.to_string()).collect(),
            live_mcp: vec!["github".into(), "jira".into()],
            sandbox: None,
        }
    }

    #[test]
    fn allowlist_gates_visibility_and_disable_wins() {
        // empty allow = no restriction at all
        let none = toggles(&[]);
        for tool in ["read", "bash", "delegate"] {
            assert!(none.tool_visible(tool), "{tool} visible without allow");
            assert!(none.tool_allowed(tool));
        }
        // non-empty allow: only listed hands survive
        let t = allowed(&[], &["read"]);
        assert!(t.tool_visible("read"));
        for tool in ["bash", "edit", "grep", "delegate", "web_search"] {
            assert!(!t.tool_visible(tool), "{tool} hidden outside the allowlist");
            assert!(!t.tool_allowed(tool));
        }
        // disable wins over allow: `read` listed but disabled → hidden
        let t = allowed(&[FeatureSpec::Tool("read".into())], &["read"]);
        assert!(
            !t.tool_visible("read"),
            "disabled tool stays hidden despite allow"
        );
        assert!(!t.tool_visible("grep"), "unlisted tools stay hidden too");
        // a listed+enabled hand shows next to a listed+disabled one
        let t = allowed(&[FeatureSpec::Tool("read".into())], &["read", "grep"]);
        assert!(t.tool_visible("grep"));
        assert!(!t.tool_visible("read"), "disable wins over allow per tool");
    }

    #[test]
    fn allow_with_mcp_server_entries() {
        let github = crate::mcp::wire_name("github", "create_issue");
        let jira = crate::mcp::wire_name("jira", "search");
        // `mcp:github` admits github's eager hands + the meta fronts,
        // nothing else
        let t = allowed(&[], &["mcp:github"]);
        assert!(t.tool_allowed(&github));
        assert!(t.tool_allowed("mcp_call"));
        assert!(t.tool_allowed("mcp"));
        assert!(!t.tool_allowed(&jira), "other servers stay rejected");
        assert!(!t.tool_allowed("read"));
        assert!(t.tool_visible(&github));
        // bare `mcp` admits every live server's hands
        let t = allowed(&[], &["mcp"]);
        assert!(t.tool_allowed(&github));
        assert!(t.tool_allowed(&jira));
        assert!(t.tool_allowed("mcp_call"));
        assert!(!t.tool_allowed("read"));
        // disable wins: `mcp:github` allowed but the server disabled
        let t = allowed(&[FeatureSpec::McpServer("github".into())], &["mcp:github"]);
        assert!(
            !t.tool_visible(&github),
            "disabled server stays hidden despite allow"
        );
        // and FeatureSpec::Mcp disabled hides the meta fronts
        let t = allowed(&[FeatureSpec::Mcp], &["mcp:github"]);
        assert!(!t.tool_visible("mcp_call"));
    }

    #[test]
    fn allow_covers_conditional_hands() {
        // conditional hands follow the same name rules: exact entry for
        // `debug`, exact or `mcp:`-style entries for lsp_* hands
        let t = allowed(&[], &["debug", "lsp_symbols"]);
        assert!(t.tool_visible("debug"));
        assert!(t.tool_visible("lsp_symbols"));
        assert!(!t.tool_visible("lsp_rename"), "only listed hands show");
        // the lsp feature word disabled: the whole lsp family hides,
        // even hands the allowlist names
        let t = allowed(&[FeatureSpec::Lsp], &["lsp_symbols", "debug"]);
        assert!(!t.tool_visible("lsp_symbols"), "disable wins over allow");
        assert!(
            t.tool_visible("debug"),
            "unrelated listed hands keep showing"
        );
    }

    #[test]
    fn snapshot_roundtrip_carries_allow() {
        let mut t = allowed(&[FeatureSpec::Agents], &["read", "mcp:github"]);
        t.set_live_mcp(vec!["github".into()]);
        let snap = t.snapshot_specs();
        assert!(snap.contains(&"agents".to_string()));
        assert!(snap.contains(&"allow:read".to_string()));
        assert!(snap.contains(&"allow:mcp:github".to_string()));
        // `allow:` is not spec grammar: it can't be confused with a
        // disabled spec on decode
        assert!("allow:read".parse::<FeatureSpec>().is_err());
        let (specs, allow) = split_snapshot(&snap);
        assert_eq!(specs, vec!["agents".to_string()]);
        assert_eq!(allow, vec!["read".to_string(), "mcp:github".to_string()]);
        // replace_snapshot restores both halves
        let parsed: Vec<FeatureSpec> = specs.iter().map(|s| s.parse().unwrap()).collect();
        let mut restored = FeatureToggles::default();
        restored.set_live_mcp(vec!["github".into()]);
        restored.replace_snapshot(parsed, allow, None);
        assert!(restored.tool_visible("read"));
        assert!(!restored.tool_visible("bash"));
        assert!(!restored.tool_visible("delegate"), "agents toggle restored");
        // a legacy snapshot without allow entries restores empty (all-on)
        let (specs, allow) = split_snapshot(&["tool:bash".to_string()]);
        assert!(allow.is_empty());
        assert_eq!(specs, vec!["tool:bash".to_string()]);
    }

    #[test]
    fn feature_words_hide_their_hands() {
        let t = toggles(&[FeatureSpec::Agents, FeatureSpec::Web, FeatureSpec::Debug]);
        for tool in [
            "delegate",
            "tasks",
            "external_agent",
            "team",
            "pathfinder",
            "web_search",
            "web_fetch",
            "debug",
        ] {
            assert!(
                t.hidden_reason(tool).is_some(),
                "{tool} must be hidden by its feature word"
            );
        }
        for tool in ["read", "bash", "mcp_call", "lsp_symbols"] {
            assert!(t.hidden_reason(tool).is_none(), "{tool} stays visible");
        }
    }

    #[test]
    fn lsp_hides_by_prefix() {
        let t = toggles(&[FeatureSpec::Lsp]);
        assert!(t.hidden_reason("lsp_symbols").is_some());
        assert!(t.hidden_reason("lsp_rename").is_some());
        assert!(t.hidden_reason("read").is_none());
    }

    #[test]
    fn mcp_feature_and_per_server_hide_eager_hands() {
        // toggles filter the wire names the model sees (`server__tool`),
        // derived exactly the way mcp.rs builds them
        let github = crate::mcp::wire_name("github", "create_issue");
        let jira = crate::mcp::wire_name("jira", "search");
        let all = toggles(&[FeatureSpec::Mcp]);
        for tool in [github.as_str(), jira.as_str(), "mcp_call", "mcp"] {
            assert!(all.hidden_reason(tool).is_some(), "{tool} hidden by `mcp`");
        }
        // a prefix collision with a server name must not hide base tools
        assert!(all.hidden_reason("read").is_none());

        let one = toggles(&[FeatureSpec::McpServer("github".into())]);
        assert!(one.hidden_reason(&github).is_some());
        assert!(one.hidden_reason(&jira).is_none());
        // lazy/meta hands stay visible: they front other servers and
        // reject the disabled one per-call
        assert!(one.hidden_reason("mcp_call").is_none());
        assert!(one.hidden_reason("mcp").is_none());
        assert!(!one.server_enabled("github"));
        assert!(one.server_enabled("jira"));
    }

    #[test]
    fn per_server_hiding_follows_wire_name_cleaning() {
        // wire_name cleans off-pattern server names; hiding must match
        // the cleaned prefix or `mcp:my.srv` would hide nothing at all
        let t = toggles(&[FeatureSpec::McpServer("my.srv".into())]);
        let wire = crate::mcp::wire_name("my.srv", "create_issue");
        assert_eq!(wire, "my_srv__create_issue");
        assert!(
            t.hidden_reason(&wire).is_some(),
            "`{wire}` hidden by mcp:my.srv"
        );
        assert!(
            t.hidden_reason(&crate::mcp::wire_name("other", "call"))
                .is_none()
        );
    }

    #[test]
    fn per_tool_and_prompt_side_specs() {
        let t = toggles(&[
            FeatureSpec::Tool("bash".into()),
            FeatureSpec::Skills,
            FeatureSpec::Skill("pdf".into()),
            FeatureSpec::Hooks,
            FeatureSpec::Agent("reviewer".into()),
        ]);
        assert!(t.hidden_reason("bash").is_some());
        assert!(t.hidden_reason("read").is_none());
        assert!(!t.skills_enabled());
        assert!(!t.skill_enabled("pdf"));
        assert!(!t.hooks_enabled());
        assert!(!t.agent_enabled("reviewer"));
        assert!(t.agent_enabled("coder"));
    }

    #[test]
    fn set_reports_changes_and_snapshots_orderedly() {
        let mut t = FeatureToggles::default();
        assert!(t.set(&FeatureSpec::McpServer("z".into()), false));
        assert!(t.set(&FeatureSpec::Agents, false));
        assert!(
            !t.set(&FeatureSpec::Agents, false),
            "no-op set reports false"
        );
        assert!(t.set(&FeatureSpec::Agents, true));
        assert_eq!(t.disabled_specs(), vec!["mcp:z".to_string()]);
    }

    #[test]
    fn server_allowed_follows_the_allowlist() {
        let all = FeatureToggles::slot_with(Vec::new(), Vec::new());
        assert!(all.read().server_allowed("github"));
        let narrow = FeatureToggles::slot_with(
            Vec::new(),
            vec!["read".to_string(), "mcp:github".to_string()],
        );
        let narrow = narrow.read();
        assert!(
            narrow.server_allowed("github"),
            "`mcp:github` admits github"
        );
        assert!(
            !narrow.server_allowed("gitlab"),
            "other servers stay hidden"
        );
        let bare = FeatureToggles::slot_with(Vec::new(), vec!["bash".into(), "mcp".into()]);
        assert!(
            bare.read().server_allowed("anything"),
            "bare `mcp` admits all"
        );
    }
}
