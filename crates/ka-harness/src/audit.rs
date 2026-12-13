//! `ka audit [strand] [--last N] [--json]` — the harness-tax auditor's
//! CLI face over `ka_strand::audit`, the analyzer the TUI's `/tax`
//! runs through the engine. Reads strands only: no config, no model.

use std::path::Path;
use std::process::ExitCode;

use ka_strand::audit::{
    AuditAggregate, AuditReport, aggregate, analyze_records, format_aggregate, format_report,
};

/// Options for `ka audit`.
#[derive(Debug, Clone, Default)]
pub struct AuditOpts {
    /// Session to audit: id prefix, memorable name, or strand file path.
    pub strand: Option<String>,
    /// Fold the newest `N` sessions of this directory into one report.
    /// Wins over `strand` when both are set (the CLI rejects the pair).
    pub last: Option<usize>,
    /// Emit JSON instead of the text card.
    pub json: bool,
}

/// What one run settled on: a single strand, or a fold over several.
#[derive(Debug, Clone, PartialEq)]
pub enum Audited {
    /// One strand's report.
    Strand(AuditReport),
    /// Several strands, totaled.
    Strands(AuditAggregate),
}

/// Execute `ka audit`.
pub fn run(opts: AuditOpts) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let audited = collect(&cwd, &opts)?;
    println!("{}", render(&audited, opts.json)?);
    Ok(ExitCode::SUCCESS)
}

/// Resolve what to audit and analyze it: `--last N` folds the newest N
/// sessions of `cwd`, a session reference picks one strand, and bare
/// `ka audit` takes the newest.
fn collect(cwd: &Path, opts: &AuditOpts) -> Result<Audited, String> {
    if let Some(n) = opts.last {
        if n == 0 {
            return Err("--last needs at least 1 session".to_string());
        }
        let newest_first = ka_strand::list(cwd).map_err(|e| format!("listing sessions: {e}"))?;
        if newest_first.is_empty() {
            return Err(format!("no sessions to audit for {}", cwd.display()));
        }
        let reports = newest_first
            .iter()
            .take(n)
            .map(|summary| read(&summary.path))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(Audited::Strands(aggregate(&reports)));
    }
    let path = match &opts.strand {
        Some(id) => crate::resolve_session_path(cwd, id, false)?,
        None => {
            ka_strand::latest(cwd)
                .map_err(|e| format!("listing sessions: {e}"))?
                .ok_or_else(|| format!("no sessions to audit for {}", cwd.display()))?
                .path
        }
    };
    Ok(Audited::Strand(read(&path)?))
}

/// One strand off disk, analyzed.
fn read(path: &Path) -> Result<AuditReport, String> {
    let records = ka_strand::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(analyze_records("", &records))
}

/// The output: pretty JSON, or the text card.
fn render(audited: &Audited, json: bool) -> Result<String, String> {
    match (audited, json) {
        (Audited::Strand(report), true) => serde_json::to_string_pretty(report),
        (Audited::Strands(folded), true) => serde_json::to_string_pretty(folded),
        (Audited::Strand(report), false) => Ok(format_report(report)),
        (Audited::Strands(folded), false) => Ok(format_aggregate(folded)),
    }
    .map_err(|e| format!("serialize: {e}"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn json_and_card_render_both_shapes() {
        let report = analyze_records("s1", &[]);
        let folded = aggregate(&[report.clone(), report.clone()]);
        let json = |audited: &Audited| render(audited, true).unwrap();
        assert!(json(&Audited::Strand(report.clone())).starts_with("{\n  \"strand_id\": \"s1\","));
        assert!(json(&Audited::Strands(folded.clone())).starts_with("{\n  \"strands\": 2,"));
        let card = |audited: &Audited| render(audited, false).unwrap();
        assert_eq!(
            card(&Audited::Strand(report)),
            "Harness Tax · s1\n  nothing to audit yet — no turns recorded"
        );
        assert_eq!(
            card(&Audited::Strands(folded)),
            "Harness Tax · 2 strands\n  nothing to audit yet — no turns recorded"
        );
    }
}
