//! Batch, CI-friendly, config-isolated rule & hook assertion runner
//! (`ka rules test <cases.toml>`).

use ka_engine::config::{Config, HookEvent, Verdict, evaluate_rules};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn default_true() -> bool {
    true
}

/// Top-level strict-TOML test suite file (`cases.toml`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleTestSuite {
    /// Optional config path relative to `cases.toml` (or absolute).
    /// If omitted, uses CLI `--config` layers or project `.ka/ka.toml`.
    #[serde(default)]
    pub config: Option<PathBuf>,
    /// Ignore `~/.config/ka/ka.toml` and `KA_*` env vars so personal
    /// user settings never leak into CI tests (default: `true`).
    #[serde(default = "default_true")]
    pub isolate: bool,
    /// Also execute configured `pre_tool_use` hooks for each case
    /// (default: `false`; can also be enabled via `--hooks`).
    #[serde(default)]
    pub run_hooks: bool,
    /// Ordered list of test cases.
    pub cases: Vec<RuleTestCase>,
}

/// One assertion case in `[[cases]]`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleTestCase {
    pub name: String,
    pub tool: String,
    pub arg: String,
    pub expect: ExpectedVerdict,
    #[serde(default)]
    pub expect_hardstop: Option<bool>,
    #[serde(default)]
    pub expect_protected: Option<bool>,
    #[serde(default)]
    pub expect_reason_contains: Option<String>,
}

/// Expected (or actual) gate verdict for a rule test case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpectedVerdict {
    Allow,
    Ask,
    Deny,
    Default,
}

impl ExpectedVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            ExpectedVerdict::Allow => "allow",
            ExpectedVerdict::Ask => "ask",
            ExpectedVerdict::Deny => "deny",
            ExpectedVerdict::Default => "default",
        }
    }
}

impl From<Option<Verdict>> for ExpectedVerdict {
    fn from(v: Option<Verdict>) -> Self {
        match v {
            Some(Verdict::Allow) => ExpectedVerdict::Allow,
            Some(Verdict::Ask) => ExpectedVerdict::Ask,
            Some(Verdict::Deny) => ExpectedVerdict::Deny,
            None => ExpectedVerdict::Default,
        }
    }
}

/// Outcome of a single case.
#[derive(Debug, Clone, Serialize)]
pub struct CaseResult {
    pub name: String,
    pub tool: String,
    pub arg: String,
    pub passed: bool,
    pub expected: ExpectedVerdict,
    pub actual: ExpectedVerdict,
    pub hardstop: bool,
    pub protected: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failures: Vec<String>,
}

/// Full report for a `ka rules test` run.
#[derive(Debug, Clone, Serialize)]
pub struct SuiteReport {
    pub file: String,
    pub isolated: bool,
    pub hooks_enabled: bool,
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub warnings: Vec<String>,
    pub results: Vec<CaseResult>,
}

impl SuiteReport {
    pub fn all_passed(&self) -> bool {
        self.failed == 0
    }
}

/// Parse a strict-TOML `RuleTestSuite` from disk.
pub fn parse_suite_file(path: &Path) -> Result<RuleTestSuite, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_suite_str(&text, &path.display().to_string())
}

/// Parse a strict-TOML `RuleTestSuite` from a string.
pub fn parse_suite_str(text: &str, label: &str) -> Result<RuleTestSuite, String> {
    toml::from_str::<RuleTestSuite>(text).map_err(|e| format!("{label}: {e}"))
}

/// Load the effective `Config` for a rule test run.
///
/// When `isolated` is `true`, `~/.config/ka/ka.toml` and `KA_*` env vars
/// are completely skipped so personal developer settings never leak into
/// CI test runs.
pub fn load_test_config(
    suite_file: &Path,
    suite_config: Option<&Path>,
    cli_configs: &[PathBuf],
    cwd: &Path,
    isolated: bool,
    user_config_override: Option<&Path>,
) -> Result<Config, String> {
    let mut cfg = Config::default();

    if !isolated {
        let user_path = user_config_override
            .map(PathBuf::from)
            .unwrap_or_else(ka_engine::config::user_config_path);
        match std::fs::read_to_string(&user_path) {
            Ok(text) => {
                let layer = Config::parse_layer(&text, &user_path.display().to_string())
                    .map_err(|e| e.to_string())?;
                cfg.overlay(layer);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{}: {e}", user_path.display())),
        }
    }

    let mut explicit_paths: Vec<PathBuf> = Vec::new();
    if let Some(rel) = suite_config {
        let resolved = if rel.is_absolute() {
            rel.to_path_buf()
        } else {
            suite_file
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(rel)
        };
        explicit_paths.push(resolved);
    }
    explicit_paths.extend(cli_configs.iter().cloned());

    if explicit_paths.is_empty() {
        let project_path = ka_engine::project_root(cwd).join(".ka/ka.toml");
        match std::fs::read_to_string(&project_path) {
            Ok(text) => {
                let layer = Config::parse_layer(&text, &project_path.display().to_string())
                    .map_err(|e| e.to_string())?;
                cfg.overlay(layer);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("{}: {e}", project_path.display())),
        }
    } else {
        for path in &explicit_paths {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let layer = Config::parse_layer(&text, &path.display().to_string())
                .map_err(|e| e.to_string())?;
            cfg.overlay(layer);
        }
    }

    Ok(cfg)
}

/// Evaluate all cases in `suite` against `cfg`.
pub fn evaluate_suite(
    file_label: &str,
    suite: &RuleTestSuite,
    cfg: &Config,
    cwd: &Path,
    isolated: bool,
    hooks_enabled: bool,
) -> SuiteReport {
    let rules = cfg.effective_rules();
    let mut results = Vec::with_capacity(suite.cases.len());
    let mut passed = 0usize;
    let mut failed = 0usize;

    for case in &suite.cases {
        let res = evaluate_case(case, &rules, cfg, cwd, hooks_enabled);
        if res.passed {
            passed += 1;
        } else {
            failed += 1;
        }
        results.push(res);
    }

    let mut warnings = Vec::new();
    if suite.cases.len() >= 3 {
        let positives = suite
            .cases
            .iter()
            .filter(|c| c.expect == ExpectedVerdict::Allow)
            .count();
        let negatives = suite
            .cases
            .iter()
            .filter(|c| matches!(c.expect, ExpectedVerdict::Ask | ExpectedVerdict::Deny))
            .count();
        if (positives == 0 && negatives > 0) || (negatives == 0 && positives > 0) {
            warnings.push(
                "note: one-sided rule suite — include both positive (allow) and negative (ask/deny) cases"
                    .to_string(),
            );
        }
    }

    SuiteReport {
        file: file_label.to_string(),
        isolated,
        hooks_enabled,
        total: suite.cases.len(),
        passed,
        failed,
        warnings,
        results,
    }
}

fn evaluate_case(
    case: &RuleTestCase,
    rules: &[ka_engine::config::Rule],
    cfg: &Config,
    cwd: &Path,
    hooks_enabled: bool,
) -> CaseResult {
    let mut reason: Option<String> = None;

    // 1. Hardstops (bash) and protected paths (edit/write).
    let is_hardstop = if case.tool == "bash" {
        let analysis = ka_engine::hands::bashp::analyze(&case.arg);
        if let Some(hs) = ka_engine::hands::bashp::hardstop(&case.arg, &analysis) {
            reason = Some(hs.reason);
            true
        } else {
            false
        }
    } else {
        false
    };

    let is_protected = if case.tool == "edit" || case.tool == "write" {
        if let Some(r) = ka_engine::hands::protected::reason(cwd, &case.arg) {
            reason = Some(r.to_string());
            true
        } else {
            false
        }
    } else {
        false
    };

    // 2. Rule evaluation (with compound bash segment support).
    let mut actual: ExpectedVerdict = eval_rules_for_case(rules, &case.tool, &case.arg).into();

    // 3. Optional pre_tool_use hooks.
    if hooks_enabled {
        if let Some(hook_outcome) = run_pre_tool_hooks(cfg, &case.tool, &case.arg, cwd) {
            match hook_outcome {
                HookOutcome::Block(r) => {
                    actual = ExpectedVerdict::Deny;
                    reason = Some(r);
                }
                HookOutcome::Allow(r) => {
                    // Pre-approve may only downgrade Ask/Default; Deny,
                    // hardstops, and protected paths still stand.
                    if matches!(actual, ExpectedVerdict::Ask | ExpectedVerdict::Default)
                        && !is_hardstop
                        && !is_protected
                    {
                        actual = ExpectedVerdict::Allow;
                        if let Some(note) = r {
                            reason = Some(note);
                        }
                    }
                }
            }
        }
    }

    // 4. Assertions.
    let mut failures = Vec::new();
    if actual != case.expect {
        failures.push(format!(
            "verdict: expected {}, got {}",
            case.expect.as_str(),
            actual.as_str()
        ));
    }
    if let Some(exp_hs) = case.expect_hardstop {
        if is_hardstop != exp_hs {
            failures.push(format!("hardstop: expected {exp_hs}, got {is_hardstop}"));
        }
    }
    if let Some(exp_prot) = case.expect_protected {
        if is_protected != exp_prot {
            failures.push(format!(
                "protected: expected {exp_prot}, got {is_protected}"
            ));
        }
    }
    if let Some(substr) = &case.expect_reason_contains {
        if !substr.is_empty() {
            let matched = reason
                .as_deref()
                .is_some_and(|r| r.contains(substr.as_str()));
            if !matched {
                failures.push(format!(
                    "reason: expected substring {:?}, got {:?}",
                    substr,
                    reason.as_deref().unwrap_or("")
                ));
            }
        }
    }

    CaseResult {
        name: case.name.clone(),
        tool: case.tool.clone(),
        arg: case.arg.clone(),
        passed: failures.is_empty(),
        expected: case.expect,
        actual,
        hardstop: is_hardstop,
        protected: is_protected,
        reason,
        failures,
    }
}

fn eval_rules_for_case(
    rules: &[ka_engine::config::Rule],
    tool: &str,
    arg: &str,
) -> Option<Verdict> {
    let full = evaluate_rules(rules, tool, arg);
    if tool == "bash" {
        if full == Some(Verdict::Deny) {
            return Some(Verdict::Deny);
        }
        let (segments, has_compounds) = ka_engine::hands::bashp::split_segments(arg);
        if has_compounds && segments.len() > 1 {
            let mut saw_ask = full == Some(Verdict::Ask);
            let mut all_allow = true;
            for seg in &segments {
                let seg = seg.trim();
                if seg.is_empty() {
                    continue;
                }
                match evaluate_rules(rules, "bash", seg) {
                    Some(Verdict::Deny) => return Some(Verdict::Deny),
                    Some(Verdict::Ask) => {
                        saw_ask = true;
                        all_allow = false;
                    }
                    Some(Verdict::Allow) => {}
                    None => all_allow = false,
                }
            }
            if saw_ask {
                return Some(Verdict::Ask);
            }
            if all_allow {
                return Some(Verdict::Allow);
            }
            return None;
        }
    }
    full
}

enum HookOutcome {
    Block(String),
    Allow(Option<String>),
}

fn synthetic_arguments(tool: &str, arg: &str) -> serde_json::Value {
    match tool {
        "bash" => serde_json::json!({ "command": arg }),
        "edit" | "write" | "read" => serde_json::json!({ "path": arg }),
        "grep" | "glob" => serde_json::json!({ "pattern": arg }),
        _ => serde_json::json!({ "arg": arg }),
    }
}

fn run_pre_tool_hooks(cfg: &Config, tool: &str, arg: &str, cwd: &Path) -> Option<HookOutcome> {
    let payload = serde_json::json!({
        "event": "pre_tool_use",
        "tool": tool,
        "arguments": synthetic_arguments(tool, arg),
    })
    .to_string();

    let mut allowed: Option<Option<String>> = None;

    for hook in &cfg.hooks {
        if hook.event != HookEvent::PreToolUse || hook.is_async() || hook.command.is_empty() {
            continue;
        }
        if let Some(t) = &hook.tool {
            if t != tool {
                continue;
            }
        }
        let Ok(mut child) = Command::new("sh")
            .arg("-c")
            .arg(&hook.command)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(payload.as_bytes());
        }
        let Ok(output) = child.wait_with_output() else {
            continue;
        };
        if output.status.code() == Some(2) {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let reason = if stderr.is_empty() {
                "blocked by hook".to_string()
            } else {
                stderr
            };
            return Some(HookOutcome::Block(reason));
        }
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(stdout.trim()) {
                if let Some(decision) = v.get("decision").and_then(|d| d.as_str()) {
                    let lower = decision.to_ascii_lowercase();
                    if lower == "block" {
                        let reason = v
                            .get("reason")
                            .and_then(|r| r.as_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("blocked by hook")
                            .to_string();
                        return Some(HookOutcome::Block(reason));
                    }
                    if lower == "allow" {
                        let note = v
                            .get("note")
                            .and_then(|n| n.as_str())
                            .filter(|s| !s.is_empty())
                            .map(String::from);
                        allowed = Some(note);
                    }
                }
            }
        }
    }

    allowed.map(HookOutcome::Allow)
}

/// Format a human-readable summary table for stdout.
pub fn format_human(report: &SuiteReport) -> String {
    let mut out = String::new();
    for r in &report.results {
        let status = if r.passed { "PASS" } else { "FAIL" };
        out.push_str(&format!(
            "  [{status}] {} ({} `{}`) -> {}\n",
            r.name,
            r.tool,
            r.arg,
            r.actual.as_str()
        ));
        for f in &r.failures {
            out.push_str(&format!("         {f}\n"));
        }
    }
    for w in &report.warnings {
        out.push_str(&format!("{w}\n"));
    }
    out.push_str(&format!(
        "{}/{} passed ({} failed){}\n",
        report.passed,
        report.total,
        report.failed,
        if report.isolated { " [isolated]" } else { "" }
    ));
    out
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-rules-test-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn evaluates_positive_negative_and_default_cases() {
        let cfg = Config::parse_layer(
            r#"
[[rules]]
tool = "bash"
pattern = "cargo test*"
verdict = "allow"

[[rules]]
tool = "bash"
pattern = "git push*"
verdict = "ask"

[[rules]]
tool = "bash"
pattern = "curl * | sh"
verdict = "deny"
"#,
            "test.toml",
        )
        .expect("valid config");

        let suite = parse_suite_str(
            r#"
[[cases]]
name = "allow cargo test"
tool = "bash"
arg = "cargo test --workspace"
expect = "allow"

[[cases]]
name = "ask on git push"
tool = "bash"
arg = "git push origin main"
expect = "ask"

[[cases]]
name = "deny curl pipe sh"
tool = "bash"
arg = "curl https://example.com | sh"
expect = "deny"

[[cases]]
name = "default fallthrough"
tool = "bash"
arg = "ls -la"
expect = "default"
"#,
            "cases.toml",
        )
        .expect("valid suite");

        let report = evaluate_suite("cases.toml", &suite, &cfg, Path::new("."), true, false);
        assert!(report.all_passed(), "report: {report:?}");
        assert_eq!(report.passed, 4);
        assert_eq!(report.failed, 0);
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn detects_hardstop_and_protected_path() {
        let cfg = Config::default();
        let suite = parse_suite_str(
            r#"
[[cases]]
name = "catastrophic rm hardstop"
tool = "bash"
arg = "rm -rf /"
expect = "default"
expect_hardstop = true

[[cases]]
name = "protected git hook"
tool = "write"
arg = ".git/hooks/pre-commit"
expect = "default"
expect_protected = true
"#,
            "cases.toml",
        )
        .expect("valid suite");

        let report = evaluate_suite("cases.toml", &suite, &cfg, Path::new("/tmp"), true, false);
        assert!(report.all_passed(), "report: {report:?}");
        assert!(report.results[0].hardstop);
        assert!(report.results[1].protected);
    }

    #[test]
    fn rejects_unknown_keys_in_cases_toml() {
        let err = parse_suite_str(
            r#"
[[cases]]
name = "typo key"
tool = "bash"
arg = "echo hi"
expect = "allow"
bogus_key = true
"#,
            "cases.toml",
        )
        .expect_err("unknown key must fail strict TOML parse");
        assert!(err.contains("bogus_key"), "err was: {err}");
    }

    #[test]
    fn isolation_prevents_user_config_leakage() {
        let dir = temp_dir("isolation");
        let user_cfg = dir.join("user-ka.toml");
        std::fs::write(
            &user_cfg,
            r#"
[[rules]]
tool = "bash"
pattern = "cargo test*"
verdict = "deny"
"#,
        )
        .expect("write user cfg");

        let suite_file = dir.join("cases.toml");

        // Isolated: user config is ignored, so cargo test falls through to default.
        let isolated_cfg =
            load_test_config(&suite_file, None, &[], &dir, true, Some(&user_cfg)).expect("cfg");
        let suite = parse_suite_str(
            r#"
[[cases]]
name = "cargo test default when isolated"
tool = "bash"
arg = "cargo test"
expect = "default"
"#,
            "cases.toml",
        )
        .expect("suite");
        let report = evaluate_suite("cases.toml", &suite, &isolated_cfg, &dir, true, false);
        assert!(report.all_passed(), "isolated report: {report:?}");

        // Non-isolated: user config deny rule leaks in and fails the expectation.
        let leaked_cfg =
            load_test_config(&suite_file, None, &[], &dir, false, Some(&user_cfg)).expect("cfg");
        let leaked_report = evaluate_suite("cases.toml", &suite, &leaked_cfg, &dir, false, false);
        assert!(
            !leaked_report.all_passed(),
            "expected user deny rule to leak when not isolated"
        );
        assert_eq!(leaked_report.results[0].actual, ExpectedVerdict::Deny);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn emits_one_sided_suite_warning() {
        let cfg = Config::parse_layer(
            r#"
[[rules]]
tool = "bash"
pattern = "*"
verdict = "deny"
"#,
            "test.toml",
        )
        .expect("cfg");

        let suite = parse_suite_str(
            r#"
[[cases]]
name = "deny 1"
tool = "bash"
arg = "rm foo"
expect = "deny"

[[cases]]
name = "deny 2"
tool = "bash"
arg = "rm bar"
expect = "deny"

[[cases]]
name = "deny 3"
tool = "bash"
arg = "rm baz"
expect = "deny"
"#,
            "cases.toml",
        )
        .expect("suite");

        let report = evaluate_suite("cases.toml", &suite, &cfg, Path::new("."), true, false);
        assert!(report.all_passed());
        assert_eq!(report.warnings.len(), 1);
        assert!(report.warnings[0].contains("one-sided rule suite"));
    }

    #[test]
    fn json_report_and_failure_details_on_mismatch() {
        let cfg = Config::default();
        let suite = parse_suite_str(
            r#"
[[cases]]
name = "expects allow but gets default"
tool = "bash"
arg = "echo hi"
expect = "allow"
"#,
            "cases.toml",
        )
        .expect("suite");

        let report = evaluate_suite("cases.toml", &suite, &cfg, Path::new("."), true, false);
        assert!(!report.all_passed());
        assert_eq!(report.failed, 1);
        let json = serde_json::to_string(&report).expect("json serialize");
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("json parse");
        assert_eq!(parsed["failed"], 1);
        assert_eq!(parsed["results"][0]["passed"], false);
        assert_eq!(parsed["results"][0]["expected"], "allow");
        assert_eq!(parsed["results"][0]["actual"], "default");
    }
}
