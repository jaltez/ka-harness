//! Data-driven test & compiler failure digests (`failure_digests.toml`).
//!
//! When a `bash` command exits non-zero with verbose output (> 2 KB or > 40
//! lines), this extractor collapses noisy runner logs into a dense ≤24-line
//! `<failure-digest>` header (failing tests, assertion diffs, compiler errors,
//! and in-repo frames) while the full raw output stays intact or parks in
//! `spill://`.

use serde::Deserialize;

const PROFILES_TOML: &str = include_str!("failure_digests.toml");

/// Minimum raw byte size before a failure digest is prepended (short outputs
/// already fit comfortably verbatim).
const MIN_DIGEST_BYTES: usize = 2_000;
/// Minimum raw line count before a failure digest is prepended.
const MIN_DIGEST_LINES: usize = 40;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfileFile {
    profiles: Vec<Profile>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    name: String,
    detect: Vec<String>,
    error_prefixes: Vec<String>,
    frame_contains: Vec<String>,
    max_lines: usize,
}

fn load_profiles() -> &'static [Profile] {
    static PROFILES: std::sync::OnceLock<Vec<Profile>> = std::sync::OnceLock::new();
    PROFILES.get_or_init(|| {
        toml::from_str::<ProfileFile>(PROFILES_TOML)
            .map(|f| f.profiles)
            .unwrap_or_default()
    })
}

/// Extract a compact `<failure-digest>` card from a failed command's output.
/// Returns `None` if the output is short or matches no known failure profile.
pub fn extract(command: &str, raw_output: &str) -> Option<String> {
    let clean = crate::hands::bash::strip_ansi(raw_output);
    let line_count = clean.lines().count();
    if clean.len() < MIN_DIGEST_BYTES && line_count < MIN_DIGEST_LINES {
        return None;
    }
    extract_unconditional(command, &clean)
}

/// Like [`extract`], without the size floor (used by tests and callers that
/// want a structured digest regardless of output length).
pub fn extract_unconditional(command: &str, clean: &str) -> Option<String> {
    let profiles = load_profiles();
    let profile = profiles.iter().find(|p| {
        p.detect
            .iter()
            .any(|needle| clean.contains(needle.as_str()) || command.contains(needle.as_str()))
    })?;

    let mut picked: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let cap = profile.max_lines.max(6);

    for line in clean.lines() {
        if picked.len() >= cap {
            break;
        }
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            continue;
        }
        let lead = trimmed.trim_start();
        let is_error = profile.error_prefixes.iter().any(|pref| {
            if pref == "test " {
                lead.starts_with("test ") && lead.contains("FAILED")
            } else {
                lead.starts_with(pref.as_str()) || trimmed.starts_with(pref.as_str())
            }
        });
        // Skip noisy framework/dependency paths when selecting source frames
        let is_in_repo_frame = !lead.contains("/.cargo/registry/")
            && !lead.contains("/site-packages/")
            && !lead.contains("/node_modules/")
            && profile
                .frame_contains
                .iter()
                .any(|tok| lead.contains(tok.as_str()));

        if is_error || is_in_repo_frame {
            let cut: String = trimmed.chars().take(180).collect();
            if seen.insert(cut.clone()) {
                picked.push(cut);
            }
        }
    }

    if picked.is_empty() {
        return None;
    }
    Some(format!(
        "<failure-digest profile=\"{}\">\n{}\n</failure-digest>\n",
        profile.name,
        picked.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn embedded_profiles_parse_strictly() {
        let profiles = load_profiles();
        assert!(profiles.len() >= 4, "expected built-in failure profiles");
    }

    #[test]
    fn extracts_cargo_failure_and_filters_registry_noise() {
        let mut raw = String::new();
        for i in 0..60 {
            raw.push_str(&format!("   Compiling dep-{i} v0.1.0\n"));
        }
        raw.push_str(
            "thread 'voice::tests::boom' panicked at crates/ka-engine/src/voice.rs:42:9:\n",
        );
        raw.push_str("assertion `left == right` failed\n");
        raw.push_str("  left: 1\n");
        raw.push_str(" right: 2\n");
        raw.push_str("   at /root/.cargo/registry/src/foo/bar.rs:99:1\n");
        raw.push_str("test voice::tests::boom ... FAILED\n");
        raw.push_str("test result: FAILED. 10 passed; 1 failed\n");

        let digest = extract("cargo test", &raw).expect("cargo failure should digest");
        assert!(digest.contains("profile=\"cargo\""), "{digest}");
        assert!(
            digest.contains("panicked at crates/ka-engine/src/voice.rs:42:9"),
            "{digest}"
        );
        assert!(digest.contains("left: 1"), "{digest}");
        assert!(digest.contains("right: 2"), "{digest}");
        assert!(
            digest.contains("test voice::tests::boom ... FAILED"),
            "{digest}"
        );
        assert!(!digest.contains("/.cargo/registry/"), "{digest}");
    }

    #[test]
    fn short_output_skips_digest() {
        assert!(extract("cargo test", "error[E0425]: short").is_none());
    }
}
