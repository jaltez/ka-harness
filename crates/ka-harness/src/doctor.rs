//! `ka doctor`: environment health checks. Pass/fail table over the
//! build, config layers, provider keys, trust store, local data,
//! (with `--net`) live provider + MCP reachability, and (with `--decay`)
//! harness-decay audits (bloated `AGENTS.md`, unused skills, dead/expired
//! rules, and untested `.ka/` rules/hooks). Any failure exits 1.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ka_dialect::Catalog;
use ka_engine::config::Config;
use ka_engine::conventions::Skill;
use ka_engine::metrics::{DEFAULT_LOOKBACK_DAYS, MetricSummary, summarize_metrics};

/// Line ceiling for project instruction files (`AGENTS.md` / `CLAUDE.md`)
/// before `ka doctor --decay` warns of context bloat.
const AGENTS_MD_MAX_LINES: usize = 150;
/// Byte ceiling (16 KiB) for project instruction files.
const AGENTS_MD_MAX_BYTES: usize = 16 * 1024;

/// One health check row.
pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

/// Run all checks; print the table (or JSON) and return the exit code.
pub async fn run(net: bool, json: bool, decay: bool) -> Result<ExitCode, String> {
    let mut checks: Vec<Check> = Vec::new();

    // build identity: version + signing-pubkey presence (unsigned dev
    // builds are fine; the detail is what matters)
    checks.push(Check {
        name: "version",
        ok: true,
        detail: match crate::PUBLIC_KEY {
            Some(_) => format!("{} (signed build)", env!("KA_VERSION")),
            None => format!(
                "{} (unsigned build — `ka update` verifies sha256 only)",
                env!("KA_VERSION")
            ),
        },
    });

    // config layers: strict parse of every existing layer
    let (cfg, cfg_detail, cfg_ok) = match load_layers() {
        Ok((cfg, layers, ok)) => (cfg, layers, ok),
        Err(e) => (Config::default(), e, false),
    };
    checks.push(Check {
        name: "config",
        ok: cfg_ok,
        detail: cfg_detail,
    });

    // provider keys: every selector the config pins (model + roles) must
    // resolve to a dialect whose key is present
    checks.push(provider_keys_check(&cfg));

    // trust store: entry count
    checks.push(trust_check());

    // local data: strand count + spills size
    checks.push(local_data_check());

    // lsp: every configured language server command must exist on PATH
    checks.push(lsp_check(&cfg));

    // sandbox: which fs-mode enforcement engine is active (and whether
    // the configured mode has one at all)
    checks.push(sandbox_check(&cfg));

    if net {
        checks.push(provider_net_check().await);
        checks.push(mcp_net_check(&cfg).await);
    }

    if decay {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let root = ka_engine::project_root(&cwd);
        let data_dir = ka_strand::data_dir();
        let skills = discover_skills_for_decay(&root);
        checks.extend(decay_checks(
            &cfg,
            &root,
            &data_dir,
            &skills,
            DEFAULT_LOOKBACK_DAYS,
        ));
    }

    if json {
        let rows: Vec<serde_json::Value> = checks
            .iter()
            .map(|c| {
                serde_json::json!({
                    "check": c.name,
                    "ok": c.ok,
                    "detail": c.detail,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&rows).map_err(|e| format!("json: {e}"))?
        );
    } else {
        let width = checks.iter().map(|c| c.name.len()).max().unwrap_or(0);
        for c in &checks {
            let mark = if c.ok { "ok  " } else { "FAIL" };
            println!("{mark} {:<width$}  {}", c.name, c.detail, width = width);
        }
    }

    let failed = checks.iter().any(|c| !c.ok);
    Ok(if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// Parse global + project layers, reporting every failure.
fn load_layers() -> Result<(Config, String, bool), String> {
    let mut layers: Vec<(String, PathBuf)> = vec![(
        "user".to_string(),
        dirs_next()
            .map(|d| d.join("config/ka/ka.toml"))
            .unwrap_or_else(|| PathBuf::from("~/.config/ka/ka.toml")),
    )];
    if let Ok(cwd) = std::env::current_dir() {
        layers.push((
            "project".to_string(),
            ka_engine::project_root(&cwd).join(".ka/ka.toml"),
        ));
    }
    let mut cfg = Config::default();
    let mut detail = String::new();
    let mut ok = true;
    for (name, path) in layers {
        match std::fs::read_to_string(&path) {
            Ok(text) => match Config::parse_layer(&text, &name) {
                Ok(layer) => {
                    if !merge_layer(&mut cfg, layer, &name, &mut detail) {
                        ok = false;
                    }
                }
                Err(e) => {
                    ok = false;
                    detail.push_str(&format!("{name}:ERROR "));
                    detail.push_str(&e.to_string());
                }
            },
            Err(_) => detail.push_str(&format!("{name}:absent ")),
        }
    }
    Ok((cfg, detail.trim_end().to_string(), ok))
}

/// Merge one parsed layer into `cfg`, re-validating the merged config
/// (cross-layer invariants such as the classifier threshold ordering
/// only hold after the overlay). Appends the layer's status to
/// `detail`; returns `false` when the merged config is invalid.
fn merge_layer(cfg: &mut Config, layer: Config, name: &str, detail: &mut String) -> bool {
    match cfg.overlay_checked(layer) {
        Ok(()) => {
            detail.push_str(&format!("{name}:ok "));
            true
        }
        Err(e) => {
            detail.push_str(&format!("{name}:ERROR "));
            detail.push_str(&e.to_string());
            false
        }
    }
}

fn dirs_next() -> Option<PathBuf> {
    std::env::var("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".config")))
        .ok()
}

/// Every model selector the config pins must have its provider key.
fn provider_keys_check(cfg: &Config) -> Check {
    let catalog = Catalog::embedded();
    let mut selectors: Vec<&String> = Vec::new();
    if let Some(m) = &cfg.model {
        selectors.push(m);
    }
    if let Some(f) = &cfg.roles.fast {
        selectors.push(f);
    }
    if let Some(d) = &cfg.roles.default {
        selectors.push(d);
    }
    if selectors.is_empty() {
        return Check {
            name: "keys",
            ok: true,
            detail: "no model configured (nothing needs a key)".to_string(),
        };
    }
    let mut missing: Vec<String> = Vec::new();
    for sel in &selectors {
        let parsed = match ka_dialect::parse_selector(sel) {
            Ok(p) => p,
            Err(_) => {
                missing.push(format!("{sel} (invalid selector)"));
                continue;
            }
        };
        let model_id = parsed.model_id();
        let Some(dialect) = catalog.get(&model_id) else {
            missing.push(format!("{model_id} (not in catalog)"));
            continue;
        };
        let Some(env_var) = &dialect.api_key_env else {
            continue; // local/keyless model
        };
        if !ka_dialect::auth::key_is_set(env_var) {
            missing.push(format!("{model_id} needs ${env_var}"));
        }
    }
    if missing.is_empty() {
        Check {
            name: "keys",
            ok: true,
            detail: format!("all {} configured selector(s) have keys", selectors.len()),
        }
    } else {
        Check {
            name: "keys",
            ok: false,
            detail: format!("missing: {}", missing.join(", ")),
        }
    }
}

/// Trust store entry count.
fn trust_check() -> Check {
    let path = std::env::var("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HOME").map(|h| PathBuf::from(h).join(".local/state")))
        .unwrap_or_else(|_| std::env::temp_dir())
        .join("ka/trust.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let entries = text.matches("\"path\"").count();
            Check {
                name: "trust",
                ok: true,
                detail: format!("{} trusted path(s) at {}", entries, path.display()),
            }
        }
        Err(_) => Check {
            name: "trust",
            ok: true,
            detail: "no trust store yet (fresh install)".to_string(),
        },
    }
}

/// Strand count + spills disk usage.
fn local_data_check() -> Check {
    let data = ka_strand::data_dir();

    // strands live at <data>/strands/<encoded-cwd>/<id>.jsonl: count
    // the FILES one level down (the old read_dir counted project
    // directories and called them strands)
    let strands = data
        .join("strands")
        .read_dir()
        .map(|entries| {
            entries
                .flatten()
                .filter_map(|e| e.path().read_dir().ok())
                .map(|files| files.filter_map(|f| f.ok()).count())
                .sum::<usize>()
        })
        .unwrap_or(0);
    let spills_bytes = dir_size(&data.join("spills"));
    Check {
        name: "data",
        ok: true,
        detail: format!(
            "{} strand file(s), {:.1} MB spills at {}",
            strands,
            spills_bytes as f64 / (1024.0 * 1024.0),
            data.display()
        ),
    }
}

fn dir_size(path: &Path) -> u64 {
    let mut total = 0;
    if let Ok(entries) = path.read_dir() {
        for e in entries.filter_map(|e| e.ok()) {
            let Ok(meta) = e.metadata() else { continue };
            if meta.is_file() {
                total += meta.len();
            } else if meta.is_dir() {
                total += dir_size(&e.path());
            }
        }
    }
    total
}

/// LSP health: when enabled, every configured language server command
/// must resolve on PATH (first whitespace token is the binary).
fn lsp_check(cfg: &Config) -> Check {
    if cfg.lsp.enable != Some(true) {
        return Check {
            name: "lsp",
            ok: true,
            detail: "disabled ([lsp] enable = true to turn on)".to_string(),
        };
    }
    let Some(commands) = cfg.lsp.commands.as_ref() else {
        return Check {
            name: "lsp",
            ok: true,
            detail: "enabled, no [lsp.commands] configured".to_string(),
        };
    };
    let mut parts: Vec<String> = Vec::with_capacity(commands.len());
    let mut ok = true;
    for (lang, command) in commands {
        let Some(bin) = command.split_whitespace().next() else {
            parts.push(format!("{lang}: (empty command)"));
            ok = false;
            continue;
        };
        let found = on_path(bin);
        ok &= found;
        parts.push(format!(
            "{lang}: {bin}{}",
            if found { "" } else { " (not on PATH)" }
        ));
    }
    Check {
        name: "lsp",
        ok,
        detail: parts.join("; "),
    }
}

/// Whether `bin` exists as a file on PATH (or is an explicit path).
fn on_path(bin: &str) -> bool {
    if bin.contains('/') {
        return std::path::Path::new(bin).exists();
    }
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(bin).is_file()))
        .unwrap_or(false)
}

/// Which fs-mode enforcement engine this host offers. A configured
/// `[sandbox] mode = "fs"` with no engine is a failure: every bash
/// call will refuse at runtime.
fn sandbox_check(cfg: &Config) -> Check {
    let engine = match ka_sandbox::detect_tool() {
        Some(ka_sandbox::Tool::Bubblewrap) => "bubblewrap (bwrap)",
        Some(ka_sandbox::Tool::Firejail) => "firejail",
        Some(ka_sandbox::Tool::Landlock) => "kernel landlock (re-exec trampoline)",
        Some(ka_sandbox::Tool::Seatbelt) => "macOS seatbelt (sandbox-exec)",
        None => "none",
    };
    let fs_configured = cfg.sandbox.mode.as_deref() == Some("fs");
    let ok = !(fs_configured && engine == "none");
    Check {
        name: "sandbox",
        ok,
        detail: if fs_configured && engine == "none" {
            "mode \"fs\" configured but no engine (bwrap, firejail, landlock, seatbelt) — bash will refuse"
                .to_string()
        } else if fs_configured {
            format!("mode \"fs\" via {engine}")
        } else {
            format!("{engine} (mode \"fs\" would use it)")
        },
    }
}

/// Live `/v1/models` reachability for cloud providers with keys set.
async fn provider_net_check() -> Check {
    let catalog = Catalog::embedded();
    let mut rows: Vec<(String, String, bool)> = Vec::new(); // vendor, base, reachable
    let mut seen = std::collections::HashSet::new();
    for dialect in catalog.dialects.values() {
        let (Some(base), Some(env_var)) = (&dialect.base_url, &dialect.api_key_env) else {
            continue;
        };
        if !seen.insert(base.clone()) {
            continue;
        }
        if !ka_dialect::auth::key_is_set(env_var) {
            continue; // no key: not configured, not a failure
        }
        let url = format!("{}/v1/models", base.trim_end_matches('/'));
        let client = reqwest::Client::new();
        let token = ka_dialect::auth::resolve_token(env_var).unwrap_or_default();
        let ok = client
            .get(&url)
            .timeout(std::time::Duration::from_secs(5))
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        let vendor = base
            .split_once("://")
            .and_then(|(_, rest)| rest.split('.').next())
            .unwrap_or(base)
            .to_string();
        rows.push((vendor, url, ok));
    }
    if rows.is_empty() {
        return Check {
            name: "net:providers",
            ok: true,
            detail: "no keyed providers to probe".to_string(),
        };
    }
    let failed: Vec<String> = rows
        .iter()
        .filter(|(_, _, ok)| !ok)
        .map(|(v, _, _)| v.clone())
        .collect();
    Check {
        name: "net:providers",
        ok: failed.is_empty(),
        detail: format!(
            "{}/{} reachable{}",
            rows.iter().filter(|(_, _, ok)| *ok).count(),
            rows.len(),
            if failed.is_empty() {
                String::new()
            } else {
                format!(" (unreachable: {})", failed.join(", "))
            }
        ),
    }
}

/// Spawn probe for every configured MCP server.
async fn mcp_net_check(cfg: &Config) -> Check {
    if cfg.mcp.is_empty() {
        return Check {
            name: "net:mcp",
            ok: true,
            detail: "no MCP servers configured".to_string(),
        };
    }
    let mut results: Vec<String> = Vec::new();
    let mut failures = 0usize;
    for server in &cfg.mcp {
        match tokio::time::timeout(
            std::time::Duration::from_secs(20),
            ka_engine::mcp::McpClient::spawn_connect(server),
        )
        .await
        {
            Ok(Ok((_client, tools))) => {
                results.push(format!("{} ok ({} tools)", server.name, tools.len()));
            }
            Ok(Err(e)) => {
                failures += 1;
                results.push(format!("{} FAIL ({e})", server.name));
            }
            Err(_) => {
                failures += 1;
                results.push(format!("{} FAIL (timeout)", server.name));
            }
        }
    }
    Check {
        name: "net:mcp",
        ok: failures == 0,
        detail: results.join("; "),
    }
}

/// Read-only skill discovery for `ka doctor --decay`: inspects both project
/// skill roots (`.ka/skills`, `.agents/skills`, `.claude/skills`) and user
/// skill roots without requiring a prior trust write.
fn discover_skills_for_decay(project_root: &Path) -> Vec<Skill> {
    let project = vec![
        project_root.join(".ka/skills"),
        project_root.join(".agents/skills"),
        project_root.join(".claude/skills"),
    ];
    let user = match std::env::var("HOME").map(PathBuf::from).ok() {
        Some(h) => vec![
            h.join(".config/ka/skills"),
            h.join(".agents/skills"),
            h.join(".claude/skills"),
        ],
        None => Vec::new(),
    };
    ka_engine::conventions::discover_skills_scoped(project, user, true)
}

/// Run all four harness-decay checks against explicit inputs (pure & testable).
pub fn decay_checks(
    cfg: &Config,
    project_root: &Path,
    data_dir: &Path,
    skills: &[Skill],
    lookback_days: u64,
) -> Vec<Check> {
    let summary = summarize_metrics(data_dir, lookback_days);
    vec![
        agents_md_size_check(cfg, project_root),
        unused_skills_check(cfg, skills, &summary, lookback_days),
        dead_or_unjustified_rules_check(cfg, &summary, lookback_days),
        untested_harness_check(project_root),
    ]
}

/// Format byte size concisely for decay reports.
fn fmt_size(bytes: usize) -> String {
    if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Decay check 1: project `AGENTS.md` / `CLAUDE.md` line count & byte ceiling.
fn agents_md_size_check(cfg: &Config, project_root: &Path) -> Check {
    let mut names: Vec<&str> = vec!["AGENTS.override.md", "AGENTS.md", "CLAUDE.md"];
    for extra in &cfg.project_doc_fallback_filenames {
        if !names.contains(&extra.as_str()) {
            names.push(extra.as_str());
        }
    }

    let mut present = Vec::new();
    let mut bloated = Vec::new();
    for name in names {
        let path = project_root.join(name);
        let Ok(content) = std::fs::read_to_string(&path) else {
            continue;
        };
        let lines = content.lines().count();
        let bytes = content.len();
        let entry = format!("{name} ({lines} lines, {})", fmt_size(bytes));
        if lines > AGENTS_MD_MAX_LINES || bytes > AGENTS_MD_MAX_BYTES {
            bloated.push(entry.clone());
        }
        present.push(entry);
    }

    if present.is_empty() {
        return Check {
            name: "agents_md_size",
            ok: true,
            detail: "no AGENTS.md or CLAUDE.md in project root".to_string(),
        };
    }
    if bloated.is_empty() {
        Check {
            name: "agents_md_size",
            ok: true,
            detail: format!(
                "{} (within {}-line / 16 KiB ceiling)",
                present.join(", "),
                AGENTS_MD_MAX_LINES
            ),
        }
    } else {
        Check {
            name: "agents_md_size",
            ok: false,
            detail: format!(
                "bloated: {} — exceeds {} lines or 16 KiB (OpenAI ~100-line ceiling; ETH Zurich context-bloat finding: trim or split into scoped .ka/rules/*.md / skills)",
                bloated.join(", "),
                AGENTS_MD_MAX_LINES
            ),
        }
    }
}

/// Decay check 2: discovered skills with zero activations over the lookback window.
fn unused_skills_check(
    cfg: &Config,
    skills: &[Skill],
    summary: &MetricSummary,
    lookback_days: u64,
) -> Check {
    if skills.is_empty() {
        return Check {
            name: "unused_skills",
            ok: true,
            detail: "no skills discovered".to_string(),
        };
    }
    let unused: Vec<&str> = skills
        .iter()
        .filter(|s| summary.skill_hits(&s.name) == 0)
        .map(|s| s.name.as_str())
        .collect();
    if unused.is_empty() {
        Check {
            name: "unused_skills",
            ok: true,
            detail: format!(
                "all {} discovered skill(s) activated in last {}d",
                skills.len(),
                lookback_days
            ),
        }
    } else {
        let log_note = if !cfg.metrics.effective_local_log() {
            " ([metrics] local_log = false)"
        } else if !summary.log_present {
            " [no metrics.jsonl yet]"
        } else {
            ""
        };
        Check {
            name: "unused_skills",
            ok: false,
            detail: format!(
                "{}/{} skill(s) had 0 activations in last {}d: {} (Vercel 56% uninvoked-skill risk — prune or tighten descriptions){}",
                unused.len(),
                skills.len(),
                lookback_days,
                unused.join(", "),
                log_note
            ),
        }
    }
}

/// Decay check 3: configured rules with 0 hits in `metrics.jsonl` or rules/hooks
/// whose `expires_after_model` matches/is superseded by the configured model.
fn dead_or_unjustified_rules_check(
    cfg: &Config,
    summary: &MetricSummary,
    lookback_days: u64,
) -> Check {
    let rules = cfg.effective_rules();
    let current_model = cfg.model.as_deref().or(cfg.roles.default.as_deref());

    let mut expired = Vec::new();
    let mut dead = Vec::new();
    let mut with_incident = 0usize;

    for rule in &rules {
        if rule
            .incident
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            with_incident += 1;
        }
        let key = rule.metric_name();
        if summary.rule_hits(&key) == 0 {
            dead.push(key.clone());
        }
        if let (Some(cur), Some(exp)) = (current_model, rule.expires_after_model.as_deref()) {
            if model_meets_or_exceeds(cur, exp) {
                expired.push(format!("{key} (expires_after_model={exp})"));
            }
        }
    }

    for hook in &cfg.hooks {
        if let (Some(cur), Some(exp)) = (current_model, hook.expires_after_model.as_deref()) {
            if model_meets_or_exceeds(cur, exp) {
                expired.push(format!(
                    "hook {} (expires_after_model={exp})",
                    hook.metric_name()
                ));
            }
        }
    }

    if rules.is_empty() && expired.is_empty() {
        return Check {
            name: "dead_or_unjustified_rules",
            ok: true,
            detail: "no rules configured".to_string(),
        };
    }

    let ok = dead.is_empty() && expired.is_empty();
    let rationale = format!(
        "{with_incident}/{} rule(s) carry incident rationale",
        rules.len()
    );
    if ok {
        return Check {
            name: "dead_or_unjustified_rules",
            ok: true,
            detail: format!(
                "all {} rule(s) active in last {}d; {rationale}",
                rules.len(),
                lookback_days
            ),
        };
    }

    let mut parts = Vec::new();
    if !expired.is_empty() {
        parts.push(format!(
            "expired for {}: {}",
            current_model.unwrap_or(""),
            expired.join(", ")
        ));
    }
    if !dead.is_empty() {
        let log_note = if !cfg.metrics.effective_local_log() {
            " ([metrics] local_log = false)"
        } else if !summary.log_present {
            " [no metrics.jsonl yet]"
        } else {
            ""
        };
        parts.push(format!(
            "{} rule(s) with 0 hits in last {}d: {}{}",
            dead.len(),
            lookback_days,
            dead.join(", "),
            log_note
        ));
    }
    if !rules.is_empty() {
        parts.push(rationale);
    }

    Check {
        name: "dead_or_unjustified_rules",
        ok: false,
        detail: parts.join("; "),
    }
}

/// Whether `current_model` matches or supersedes `expires_after`:
/// - strips `@effort` suffixes from both selectors,
/// - matches exact model ids (case-insensitively) or vendorless short names,
/// - compares numeric version tuples within the same vendor + model family
///   (e.g. `anthropic/claude-sonnet-5` meets `anthropic/claude-sonnet-4.6`
///   and `anthropic/claude-sonnet-5`, but not `anthropic/claude-opus-4`).
pub fn model_meets_or_exceeds(current_model: &str, expires_after: &str) -> bool {
    fn strip_effort(s: &str) -> &str {
        s.trim().split('@').next().unwrap_or("").trim()
    }
    fn split_vendor(s: &str) -> (Option<&str>, &str) {
        match s.split_once('/') {
            Some((v, m)) => (Some(v), m),
            None => (None, s),
        }
    }
    let cur = strip_effort(current_model);
    let exp = strip_effort(expires_after);
    if cur.is_empty() || exp.is_empty() {
        return false;
    }
    if cur.eq_ignore_ascii_case(exp) {
        return true;
    }
    let (cur_vendor, cur_name) = split_vendor(cur);
    let (exp_vendor, exp_name) = split_vendor(exp);

    if let (Some(v1), Some(v2)) = (cur_vendor, exp_vendor) {
        if !v1.eq_ignore_ascii_case(v2) {
            return false;
        }
    }
    if cur_name.eq_ignore_ascii_case(exp_name) {
        return true;
    }

    let (cur_family, cur_ver) = parse_model_family_version(cur_name);
    let (exp_family, exp_ver) = parse_model_family_version(exp_name);
    if cur_family.is_empty() || cur_family != exp_family || cur_ver.is_empty() || exp_ver.is_empty()
    {
        return false;
    }

    let max_len = cur_ver.len().max(exp_ver.len());
    for i in 0..max_len {
        let a = cur_ver.get(i).copied().unwrap_or(0);
        let b = exp_ver.get(i).copied().unwrap_or(0);
        if a > b {
            return true;
        }
        if a < b {
            return false;
        }
    }
    true
}

/// Split a model name into lowercase alphabetic family tokens and numeric version components.
fn parse_model_family_version(name: &str) -> (Vec<String>, Vec<u64>) {
    let mut family = Vec::new();
    let mut version = Vec::new();
    let mut cur_alpha = String::new();
    let mut cur_digits = String::new();

    fn flush(alpha: &mut String, digits: &mut String, fam: &mut Vec<String>, ver: &mut Vec<u64>) {
        if !alpha.is_empty() {
            fam.push(std::mem::take(alpha));
        }
        if !digits.is_empty() {
            if let Ok(n) = digits.parse::<u64>() {
                ver.push(n);
            }
            digits.clear();
        }
    }

    for ch in name.chars() {
        if ch.is_ascii_alphabetic() {
            if !cur_digits.is_empty() {
                flush(&mut cur_alpha, &mut cur_digits, &mut family, &mut version);
            }
            cur_alpha.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_digit() {
            if !cur_alpha.is_empty() {
                flush(&mut cur_alpha, &mut cur_digits, &mut family, &mut version);
            }
            cur_digits.push(ch);
        } else {
            flush(&mut cur_alpha, &mut cur_digits, &mut family, &mut version);
        }
    }
    flush(&mut cur_alpha, &mut cur_digits, &mut family, &mut version);
    (family, version)
}

/// Decay check 4: project `.ka/ka.toml` defines rules or hooks without any
/// `*.toml` rule-test fixture file (`[[cases]]`) under `.ka/`.
fn untested_harness_check(project_root: &Path) -> Check {
    let ka_dir = project_root.join(".ka");
    let project_cfg_path = ka_dir.join("ka.toml");
    let Ok(text) = std::fs::read_to_string(&project_cfg_path) else {
        return Check {
            name: "untested_harness",
            ok: true,
            detail: "no project rules or hooks in .ka/ka.toml".to_string(),
        };
    };
    let Ok(project_cfg) = Config::parse_layer(&text, "project") else {
        return Check {
            name: "untested_harness",
            ok: true,
            detail: "skipped (.ka/ka.toml failed to parse — see config check)".to_string(),
        };
    };

    let rule_count = project_cfg.effective_rules().len();
    let hook_count = project_cfg.hooks.len();
    if rule_count == 0 && hook_count == 0 {
        return Check {
            name: "untested_harness",
            ok: true,
            detail: "no project rules or hooks in .ka/ka.toml".to_string(),
        };
    }

    let (fixture_files, total_cases) = count_rule_test_fixtures(&ka_dir, 0);
    if fixture_files > 0 {
        Check {
            name: "untested_harness",
            ok: true,
            detail: format!(
                "{fixture_files} rule-test fixture(s) ({total_cases} case(s)) under .ka/ covering {rule_count} rule(s), {hook_count} hook(s)"
            ),
        }
    } else {
        Check {
            name: "untested_harness",
            ok: false,
            detail: format!(
                ".ka/ka.toml defines {rule_count} rule(s) and {hook_count} hook(s) without any *.toml rule-test cases under .ka/ — add cases and run `ka rules test <cases.toml>`"
            ),
        }
    }
}

/// Recursively scan `.ka/` (depth <= 3) for valid `ka rules test` TOML fixtures.
fn count_rule_test_fixtures(dir: &Path, depth: usize) -> (usize, usize) {
    if depth > 3 {
        return (0, 0);
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut files = 0usize;
    let mut cases = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let (f, c) = count_rule_test_fixtures(&path, depth + 1);
            files += f;
            cases += c;
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        if depth == 0 && path.file_name().and_then(|n| n.to_str()) == Some("ka.toml") {
            continue;
        }
        if let Ok(suite) = crate::rules_test::parse_suite_file(&path) {
            if !suite.cases.is_empty() {
                files += 1;
                cases += suite.cases.len();
            }
        }
    }
    (files, cases)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use ka_engine::config::{Hook, HookEvent, Rule, Verdict};
    use ka_engine::metrics::{MetricEntry, MetricKind, MetricOutcome, record_metric};

    #[test]
    fn inverted_cross_layer_threshold_fails_merge_layer() {
        let mut cfg = Config::default();
        let mut detail = String::new();
        let user = Config::parse_layer(
            "[classifier]\nsoft_deny_threshold = 0.70\nhard_deny_threshold = 0.85\n",
            "user",
        )
        .unwrap();
        assert!(merge_layer(&mut cfg, user, "user", &mut detail));

        let overlay =
            Config::parse_layer("[classifier]\nhard_deny_threshold = 0.60\n", "project").unwrap();
        assert!(
            !merge_layer(&mut cfg, overlay, "project", &mut detail),
            "inverted merged thresholds must fail the doctor merge"
        );
        assert!(detail.contains("project:ERROR"), "detail was: {detail}");
        assert!(
            detail.contains("hard_deny_threshold"),
            "error must name the inverted key: {detail}"
        );
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ka-doctor-decay-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn find_check<'a>(checks: &'a [Check], name: &str) -> &'a Check {
        checks
            .iter()
            .find(|c| c.name == name)
            .expect("expected check to exist")
    }

    #[test]
    fn clean_repo_passes_all_decay_checks() {
        let root = temp_dir("clean-root");
        let data = temp_dir("clean-data");
        std::fs::write(
            root.join("AGENTS.md"),
            "# Concise guide\n- Keep it short.\n",
        )
        .unwrap();

        let cfg = Config::default();
        let checks = decay_checks(&cfg, &root, &data, &[], 30);
        assert_eq!(checks.len(), 4);
        for check in &checks {
            assert!(
                check.ok,
                "clean repo check {} should pass: {}",
                check.name, check.detail
            );
        }

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn bloated_agents_md_is_flagged_for_lines_and_bytes() {
        let root = temp_dir("bloated-lines");
        let data = temp_dir("bloated-data");
        let many_lines = (0..160)
            .map(|i| format!("- Rule {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(root.join("AGENTS.md"), many_lines).unwrap();

        let checks = decay_checks(&Config::default(), &root, &data, &[], 30);
        let agents = find_check(&checks, "agents_md_size");
        assert!(
            !agents.ok,
            "160-line AGENTS.md must fail: {}",
            agents.detail
        );
        assert!(agents.detail.contains("AGENTS.md"));
        assert!(agents.detail.contains("160 lines"));

        // Short line count but > 16 KiB single-line CLAUDE.md also fails
        let root_bytes = temp_dir("bloated-bytes");
        std::fs::write(root_bytes.join("CLAUDE.md"), "a".repeat(17 * 1024)).unwrap();
        let checks_bytes = decay_checks(&Config::default(), &root_bytes, &data, &[], 30);
        let claude = find_check(&checks_bytes, "agents_md_size");
        assert!(!claude.ok, "17 KiB CLAUDE.md must fail: {}", claude.detail);
        assert!(claude.detail.contains("CLAUDE.md"));

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root_bytes);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn unused_skill_is_flagged_and_activated_skill_passes() {
        let root = temp_dir("skills-root");
        let data = temp_dir("skills-data");
        let skills = vec![
            Skill {
                name: "used-skill".into(),
                path: root.join(".ka/skills/used-skill/SKILL.md"),
                source: String::new(),
                description: "active".into(),
                disable_model_invocation: false,
                paths: None,
                max_tokens: None,
            },
            Skill {
                name: "dusty-skill".into(),
                path: root.join(".ka/skills/dusty-skill/SKILL.md"),
                source: String::new(),
                description: "never called".into(),
                disable_model_invocation: false,
                paths: None,
                max_tokens: None,
            },
        ];

        record_metric(
            &data,
            &MetricEntry::now(
                MetricKind::Skill,
                "used-skill",
                MetricOutcome::Activated,
                "anthropic/claude-sonnet-5",
            ),
        );

        let checks = decay_checks(&Config::default(), &root, &data, &skills, 30);
        let sk = find_check(&checks, "unused_skills");
        assert!(!sk.ok, "unused skill must fail: {}", sk.detail);
        assert!(sk.detail.contains("dusty-skill"));
        assert!(!sk.detail.contains("used-skill"));

        // Once dusty-skill fires, the check passes
        record_metric(
            &data,
            &MetricEntry::now(
                MetricKind::Skill,
                "dusty-skill",
                MetricOutcome::Activated,
                "anthropic/claude-sonnet-5",
            ),
        );
        let checks_after = decay_checks(&Config::default(), &root, &data, &skills, 30);
        let sk_after = find_check(&checks_after, "unused_skills");
        assert!(
            sk_after.ok,
            "all skills active should pass: {}",
            sk_after.detail
        );

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn dead_rules_expired_models_and_incident_counts_are_reported() {
        let root = temp_dir("rules-root");
        let data = temp_dir("rules-data");

        let mut cfg = Config {
            model: Some("anthropic/claude-sonnet-5@high".into()),
            ..Config::default()
        };
        cfg.rules = vec![
            Rule {
                tool: "bash".into(),
                pattern: Some("git push --force*".into()),
                verdict: Verdict::Deny,
                incident: Some("2026-11-04: model force-pushed during rebase".into()),
                expires_after_model: Some("anthropic/claude-sonnet-5".into()),
            },
            Rule {
                tool: "bash".into(),
                pattern: Some("rm -rf *".into()),
                verdict: Verdict::Deny,
                incident: None,
                expires_after_model: Some("anthropic/claude-sonnet-6".into()),
            },
        ];
        // Record a hit on the first rule so only expiration flags it, while the second is dead (0 hits)
        record_metric(
            &data,
            &MetricEntry::now(
                MetricKind::Rule,
                "bash:git push --force*",
                MetricOutcome::Deny,
                "anthropic/claude-sonnet-5",
            ),
        );

        let checks = decay_checks(&cfg, &root, &data, &[], 30);
        let rules_check = find_check(&checks, "dead_or_unjustified_rules");
        assert!(
            !rules_check.ok,
            "expired + dead rules must fail: {}",
            rules_check.detail
        );
        assert!(
            rules_check
                .detail
                .contains("expires_after_model=anthropic/claude-sonnet-5")
        );
        assert!(rules_check.detail.contains("bash:rm -rf *"));
        assert!(
            rules_check
                .detail
                .contains("1/2 rule(s) carry incident rationale")
        );

        // If the expired rule is updated to a future model and the dead rule fires, the check passes
        cfg.rules[0].expires_after_model = Some("anthropic/claude-sonnet-6".into());
        record_metric(
            &data,
            &MetricEntry::now(
                MetricKind::Rule,
                "bash:rm -rf *",
                MetricOutcome::Deny,
                "anthropic/claude-sonnet-5",
            ),
        );
        let checks_ok = decay_checks(&cfg, &root, &data, &[], 30);
        let rules_ok = find_check(&checks_ok, "dead_or_unjustified_rules");
        assert!(
            rules_ok.ok,
            "active unexpired rules should pass: {}",
            rules_ok.detail
        );
        assert!(
            rules_ok
                .detail
                .contains("1/2 rule(s) carry incident rationale")
        );

        // Expired hook is flagged too
        cfg.hooks = vec![Hook {
            event: HookEvent::PreToolUse,
            tool: Some("bash".into()),
            command: "check.sh".into(),
            timeout_secs: None,
            async_: None,
            url: None,
            incident: Some("legacy workaround".into()),
            expires_after_model: Some("anthropic/claude-sonnet-4.6".into()),
        }];
        let checks_hook = decay_checks(&cfg, &root, &data, &[], 30);
        let hook_exp = find_check(&checks_hook, "dead_or_unjustified_rules");
        assert!(
            !hook_exp.ok,
            "superseded hook expires_after_model must fail: {}",
            hook_exp.detail
        );
        assert!(hook_exp.detail.contains("hook pre_tool_use:bash:check.sh"));

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn untested_harness_flags_project_rules_without_cases_and_passes_with_fixture() {
        let root = temp_dir("untested-root");
        let data = temp_dir("untested-data");
        std::fs::create_dir_all(root.join(".ka")).unwrap();
        std::fs::write(
            root.join(".ka/ka.toml"),
            "[[rules]]\ntool = \"bash\"\npattern = \"rm -rf *\"\nverdict = \"deny\"\n",
        )
        .unwrap();

        let checks = decay_checks(&Config::default(), &root, &data, &[], 30);
        let untested = find_check(&checks, "untested_harness");
        assert!(
            !untested.ok,
            "untested .ka/ka.toml must fail: {}",
            untested.detail
        );
        assert!(untested.detail.contains("ka rules test"));

        // Adding a valid rule-test suite TOML under .ka/ makes the check pass
        std::fs::write(
            root.join(".ka/rules.test.toml"),
            r#"
[[cases]]
name = "block rm -rf"
tool = "bash"
arg = "rm -rf /tmp/foo"
expect = "deny"
"#,
        )
        .unwrap();
        let checks_ok = decay_checks(&Config::default(), &root, &data, &[], 30);
        let tested = find_check(&checks_ok, "untested_harness");
        assert!(
            tested.ok,
            "fixture under .ka/ should pass: {}",
            tested.detail
        );
        assert!(tested.detail.contains("1 rule-test fixture"));

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn model_version_matching_handles_exact_superseding_and_distinct_families() {
        assert!(model_meets_or_exceeds(
            "anthropic/claude-sonnet-5@high",
            "anthropic/claude-sonnet-5"
        ));
        assert!(model_meets_or_exceeds(
            "anthropic/claude-sonnet-5",
            "claude-sonnet-5"
        ));
        assert!(model_meets_or_exceeds(
            "anthropic/claude-sonnet-5",
            "anthropic/claude-sonnet-4-5"
        ));
        assert!(model_meets_or_exceeds("openai/gpt-5.4", "openai/gpt-5"));
        assert!(!model_meets_or_exceeds(
            "anthropic/claude-sonnet-4-5",
            "anthropic/claude-sonnet-5"
        ));
        assert!(!model_meets_or_exceeds(
            "anthropic/claude-opus-5",
            "anthropic/claude-sonnet-4"
        ));
        assert!(!model_meets_or_exceeds(
            "openai/gpt-5",
            "anthropic/claude-sonnet-4"
        ));
    }
}
