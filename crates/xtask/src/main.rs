//! Repo automation for ka, following the cargo-xtask convention.
//! Usage: `cargo xtask <task>` — see `help` for the task list.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Binary-size contract from the design docs (MB).
const SIZE_BUDGET_MB: f64 = 10.0;

fn main() {
    let task = env::args().nth(1).unwrap_or_else(|| "help".to_string());
    let rest: Vec<String> = env::args().skip(2).collect();
    let code = match task.as_str() {
        "install" => install(),
        "publish" => publish(&rest),
        "link" => finish(link()),
        "unlink" => unlink(),
        "dev" => dev(&rest),
        "ci" => ci(),
        "size" => size(&rest),
        "deps" => deps(),
        "models-sync" => models_sync(),
        "keygen" => keygen(&rest),
        "sign" => sign(&rest),
        "release" => release(),
        "bench" => bench(&rest),
        "redteam" => redteam(),
        "live-smoke" => live_smoke(),
        "help" | "--help" | "-h" => {
            print_help();
            0
        }
        other => {
            eprintln!("xtask: unknown task {other:?}\n");
            print_help();
            2
        }
    };
    std::process::exit(code);
}

/// Exit code of a task that reports its own failure as a message.
fn finish(result: Result<(), String>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(message) => {
            eprintln!("xtask: {message}");
            1
        }
    }
}

fn print_help() {
    println!(
        "ka repo automation (cargo xtask <task>)

  install   install STABLE ka globally (cargo install --path, --locked)
  publish   publish the workspace crates to crates.io in dependency
            order; skips crates already live at the current version, so
            a rate-limited run resumes with the same command
            (--dry-run verifies without uploading)
  link      build release + symlink kad -> ./target/release/ka in ~/.cargo/bin (DEV binary)
  unlink    remove the kad symlink
  dev [...] rebuild release, then run the dev binary with any args
            (hint: KA_DATA_DIR=/tmp/ka-dev cargo xtask dev -- models)
  ci        fmt --check + clippy -D warnings + tests (what CI runs)
  models-sync  regenerate crates/ka-dialect/models-dev.toml from models.dev
  keygen    generate ka-harness-release.key/.pub (ed25519, refused if keys exist;
            --force overwrites)
  sign <file>  sign with ka-harness-release.key (or $KA_SIGNING_KEY base64) -> <file>.sig
  release   build musl release, tar.gz it, sign, print artifact paths
  size [--bin <path>]
            release binary size vs the 10 MB contract (default
            target/release/ka; --bin gates any artifact, e.g. musl)
  deps      ka binary dependency-graph allowlist gate — fails on any new
            crate name (list: crates/xtask/deps-allowlist.txt)
  bench [--update] [--bin <path>] [--quick]
            version p50 + peak RSS vs baselines.json, plus the session
            bench (bench/session_bench.py: TUI/headless against the mock
            provider — startup, per-prompt CPU, memory, streaming,
            syscalls, idle guard). ±30%-style gates; --update rewrites
            baselines on this machine (do it on the release machine)
  live-smoke  scripted one-turn conversations against real providers
            (ANTHROPIC_API_KEY / OPENAI_API_KEY / KA_LM_URL; never in CI)
  redteam   run all red-team security regression test suites across crates
  help      this message"
    );
}

/// Repo root (parent of crates/xtask).
fn repo_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/crates/xtask → two levels up
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    manifest
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

fn cargo_bin_dir() -> PathBuf {
    let home = env::var("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|_| env::var("HOME").map(|h| PathBuf::from(h).join(".cargo")))
        .unwrap_or_else(|_| PathBuf::from(".cargo"));
    home.join("bin")
}

fn run(cmd: &mut Command) -> i32 {
    println!("$ {:?}", cmd);
    match cmd.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("xtask: failed to run {:?}: {e}", cmd.get_program());
            1
        }
    }
}

/// `cargo install --path crates/ka-harness --locked` — the stable channel.
fn install() -> i32 {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(repo_root())
        .args(["install", "--path", "crates/ka-harness", "--locked"]);
    let code = run(&mut cmd);
    if code == 0 {
        println!("\nstable `ka` installed to {}", cargo_bin_dir().display());
    }
    code
}

/// Publish the workspace crates to crates.io in dependency order
/// (leaf first, the `ka-harness` binary last). Crates already live at
/// the current version are skipped, so a run interrupted by a
/// crates.io rate limit resumes with the same command.
/// `--dry-run` packages and verifies every crate without uploading.
fn publish(args: &[String]) -> i32 {
    const ORDER: [&str; 9] = [
        "ka-protocol",
        "ka-strand",
        "ka-dialect",
        "ka-sandbox",
        "ka-engine",
        "ka-index",
        "ka-passport",
        "ka-term",
        "ka-harness",
    ];
    let dry = args.iter().any(|a| a == "--dry-run");
    for name in ORDER {
        if !dry && published_version(name) == Some(current_version()) {
            println!("skip {name} {} (already on crates.io)", current_version());
            continue;
        }
        let mut cmd = Command::new("cargo");
        cmd.current_dir(repo_root())
            .args(["publish", "-p", name, "--locked"]);
        if dry {
            // verification runs against the working tree; the real publish
            // stays strict so a release always ships committed state
            cmd.args(["--dry-run", "--allow-dirty"]);
        }
        let code = run(&mut cmd);
        if code != 0 {
            eprintln!("xtask: publish stopped at {name}");
            return code;
        }
    }
    if dry {
        println!("\ndry-run passed for all workspace crates");
    } else {
        println!("\nall workspace crates published to crates.io");
    }
    0
}

/// The workspace version every crate inherits — xtask shares it via
/// `version.workspace = true`.
fn current_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Latest version of `name` on crates.io, or None when unpublished or
/// unreachable (a network hiccup then just defers to cargo publish's
/// own error).
fn published_version(name: &str) -> Option<String> {
    let out = Command::new("cargo")
        .args(["search", name, "--limit", "1"])
        .output()
        .ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    // first matching line: `ka-protocol = "0.1.0"    # description`
    let line = stdout
        .lines()
        .find(|l| l.starts_with(&format!("{name} = \"")))?;
    line.split('"').nth(1).map(str::to_string)
}

/// Build release and symlink `kad` → repo's target/release/ka (dev channel).
fn link() -> Result<(), String> {
    let build = run(Command::new("cargo")
        .args(["build", "--release", "-p", "ka-harness"])
        .current_dir(repo_root()));
    if build != 0 {
        return Err(format!("release build failed (exit {build})"));
    }
    let target = repo_root().join("target/release/ka");
    if !target.exists() {
        return Err(format!("{} missing after build", target.display()));
    }
    let link = cargo_bin_dir().join("kad");
    // a symlink is a Unix primitive: say so instead of printing a `kad`
    // path that was never created
    #[cfg(not(unix))]
    {
        return Err(format!(
            "link needs a Unix symlink — copy the binary instead:\n  cp {} {}",
            target.display(),
            link.display()
        ));
    }
    #[cfg(unix)]
    {
        if link.exists() || link.symlink_metadata().is_ok() {
            fs::remove_file(&link).map_err(|e| format!("cannot remove old kad link: {e}"))?;
        }
        std::os::unix::fs::symlink(&target, &link)
            .map_err(|e| format!("symlink {} -> {}: {e}", link.display(), target.display()))?;
        println!("dev `kad` -> {}", target.display());
        println!("tip: KA_DATA_DIR=/tmp/ka-dev kad ... isolates dev sessions");
        Ok(())
    }
}

/// Remove the kad symlink.
fn unlink() -> i32 {
    let link = cargo_bin_dir().join("kad");
    if link.symlink_metadata().is_ok() {
        if let Err(e) = fs::remove_file(&link) {
            eprintln!("xtask: {e}");
            return 1;
        }
        println!("removed {}", link.display());
    } else {
        println!("nothing to remove at {}", link.display());
    }
    0
}

/// Rebuild and execute the dev binary with passthrough args.
fn dev(rest: &[String]) -> i32 {
    let build = run(Command::new("cargo")
        .args(["build", "--release", "-p", "ka-harness"])
        .current_dir(repo_root()));
    if build != 0 {
        return build;
    }
    let bin = repo_root().join("target/release/ka");
    let mut cmd = Command::new(&bin);
    cmd.args(rest);
    run(&mut cmd)
}

/// The full CI gate locally.
fn ci() -> i32 {
    let fmt = run(Command::new("cargo")
        .args(["fmt", "--all", "--check"])
        .current_dir(repo_root()));
    if fmt != 0 {
        return fmt;
    }
    let clippy = run(Command::new("cargo")
        .args([
            "clippy",
            "--workspace",
            "--all-targets",
            "--all-features",
            "--",
            "-D",
            "warnings",
        ])
        .current_dir(repo_root()));
    if clippy != 0 {
        return clippy;
    }
    // the CI check job also tests the isolated optional features — run
    // the same matrix here so a feature-only break fails locally too
    let feature_tests: [&[&str]; 4] = [
        &["test", "-p", "ka-harness", "--no-default-features"],
        &["test", "-p", "ka-harness", "--features", "index"],
        &["test", "-p", "ka-harness", "--features", "passport"],
        &["test", "-p", "ka-engine", "--features", "code"],
    ];
    for args in feature_tests {
        let mut cmd = Command::new("cargo");
        cmd.args(args).current_dir(repo_root());
        let code = run(&mut cmd);
        if code != 0 {
            return code;
        }
    }
    let graph_gate = deps();
    if graph_gate != 0 {
        return graph_gate;
    }
    run(Command::new("cargo")
        .args(["test", "--workspace", "--all-features"])
        .current_dir(repo_root()))
}

/// Run the red-team security regression test suites across all crates.
fn redteam() -> i32 {
    let suites = [
        ("ka-sandbox", "red_team_sandbox"),
        ("ka-engine", "red_team_security"),
        ("ka-harness", "red_team_surfaces"),
    ];
    for (pkg, test) in suites {
        let code = run(Command::new("cargo")
            .args(["test", "-p", pkg, "--all-features", "--test", test])
            .current_dir(repo_root()));
        if code != 0 {
            return code;
        }
    }
    0
}

/// Release binary size vs the footprint contract (`--bin <path>` gates any
/// artifact, e.g. the musl build CI ships).
fn size(rest: &[String]) -> i32 {
    let bin = match rest.iter().position(|a| a == "--bin") {
        Some(i) => {
            let Some(path) = rest.get(i + 1) else {
                eprintln!("xtask: size --bin missing a path");
                return 2;
            };
            PathBuf::from(path)
        }
        None => repo_root().join("target/release/ka"),
    };
    if !bin.exists() {
        if rest.iter().any(|a| a == "--bin") {
            eprintln!("xtask: {} missing — build it first", bin.display());
            return 2;
        }
        let build = run(Command::new("cargo")
            .args(["build", "--release", "-p", "ka-harness"])
            .current_dir(repo_root()));
        if build != 0 {
            return build;
        }
    }
    let bytes = fs::metadata(&bin).map(|m| m.len()).unwrap_or(0);
    let mb = bytes as f64 / 1024.0 / 1024.0;
    let verdict = if mb <= SIZE_BUDGET_MB {
        "OK"
    } else {
        "OVER BUDGET"
    };
    println!(
        "{:.2} MB / {:.0} MB contract — {verdict}",
        mb, SIZE_BUDGET_MB
    );
    if mb <= SIZE_BUDGET_MB { 0 } else { 1 }
}

/// `xtask deps`: the `ka` binary's dependency-graph allowlist — the guard
/// that keeps resident-agent concerns (messaging channels, web
/// frameworks, schedulers, plugin runtimes; see
/// research/ka-harness/agent-boundary.md) out of the shipped binary, and makes
/// any new dependency a deliberate, reviewed act. Compares the union of
/// `cargo tree -p ka-harness` with and without `--features ka-engine/code`
/// (normal edges) against `crates/xtask/deps-allowlist.txt` (crate names,
/// one per line). The opt-in feature graph is included so its entries
/// enforce something and never read as stale. Unknown names in the graph
/// fail; names gone from BOTH graphs are reported as stale
/// (platform-specific entries, prune when real).
fn deps() -> i32 {
    let allowlist = repo_root().join("crates/xtask/deps-allowlist.txt");
    let Ok(text) = fs::read_to_string(&allowlist) else {
        eprintln!("xtask: {} missing", allowlist.display());
        return 2;
    };
    let allowed: BTreeSet<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect();
    let mut graph: BTreeSet<String> = BTreeSet::new();
    for features in ["", "--features ka-engine/code"] {
        let mut args = vec![
            "tree".to_string(),
            "-p".to_string(),
            "ka-harness".to_string(),
            "--edges".to_string(),
            "normal".to_string(),
            "--prefix".to_string(),
            "none".to_string(),
            "--format".to_string(),
            "{p}".to_string(),
        ];
        if !features.is_empty() {
            args.push("--features".to_string());
            args.push("ka-engine/code".to_string());
        }
        let Ok(output) = Command::new("cargo")
            .args(&args)
            .current_dir(repo_root())
            .output()
        else {
            eprintln!("xtask: cargo tree failed to start");
            return 2;
        };
        if !output.status.success() {
            eprintln!("xtask: cargo tree failed");
            return 2;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        graph.extend(
            stdout
                .lines()
                .filter_map(|l| l.split_whitespace().next())
                .map(|spec| spec.split_once(' ').map_or(spec, |(name, _)| name))
                .map(String::from),
        );
    }
    let added: Vec<String> = graph.difference(&allowed).cloned().collect();
    let stale: Vec<String> = allowed.difference(&graph).cloned().collect();
    if !stale.is_empty() {
        println!(
            "stale allowlist entries (not in today's graph — platform-specific or pruned): {}",
            stale.join(", ")
        );
    }
    if added.is_empty() {
        println!(
            "deps OK — {} crate names allowed, graph matches",
            allowed.len()
        );
        0
    } else {
        eprintln!(
            "new crates in the ka binary graph: {}\n  not in {} — review against the footprint contract, then add deliberately",
            added.join(", "),
            allowlist.display()
        );
        1
    }
}

/// The cargo that drives the release build: the one running `cargo xtask`
/// (`$CARGO`), else `$CARGO_HOME/bin/cargo` when it exists (a distro or
/// rustup-managed cargo elsewhere on PATH still works), else bare `cargo`.
fn cargo_program() -> PathBuf {
    if let Some(cargo) = env::var_os("CARGO") {
        return PathBuf::from(cargo);
    }
    let home = cargo_bin_dir().join("cargo");
    if home.exists() {
        home
    } else {
        PathBuf::from("cargo")
    }
}

/// Base64 (standard alphabet) encoder — keeps xtask dependency-light.
fn b64(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = ((chunk[0] as u32) << 16)
            | ((*chunk.get(1).unwrap_or(&0) as u32) << 8)
            | (*chunk.get(2).unwrap_or(&0) as u32);
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

/// Base64 decode (ignores whitespace and '=' padding).
fn unb64(text: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let cleaned: Vec<u8> = text
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'=')
        .collect();
    let mut out = Vec::with_capacity(cleaned.len() * 3 / 4);
    for chunk in cleaned.chunks(4) {
        if chunk.len() == 1 {
            return None;
        }
        let mut n = 0u32;
        for (i, c) in chunk.iter().enumerate() {
            n |= val(*c)? << (18 - 6 * i);
        }
        out.push((n >> 16) as u8);
        if chunk.len() > 2 {
            out.push((n >> 8) as u8);
        }
        if chunk.len() > 3 {
            out.push(n as u8);
        }
    }
    Some(out)
}

/// 32 random bytes from the OS CSPRNG — the OS source on every platform
/// (`getrandom`/`urandom` on Linux, `arc4random` on macOS,
/// `BCryptGenRandom` on Windows), so keygen is not Unix-only.
fn os_random_32() -> Result<[u8; 32], String> {
    let mut key = [0u8; 32];
    getrandom::fill(&mut key).map_err(|e| format!("OS random source unavailable: {e}"))?;
    Ok(key)
}

fn key_paths() -> (PathBuf, PathBuf) {
    (
        repo_root().join("ka-harness-release.key"),
        repo_root().join("ka-harness-release.pub"),
    )
}

/// `xtask keygen [--force]`: write ka-harness-release.key/.pub (base64), print pub.
fn keygen(rest: &[String]) -> i32 {
    let force = rest.iter().any(|a| a == "--force");
    let (key_path, pub_path) = key_paths();
    if !force && (key_path.exists() || pub_path.exists()) {
        eprintln!(
            "xtask: {} already exists (use --force to overwrite)",
            key_path.display()
        );
        return 2;
    }
    let seed = match os_random_32() {
        Ok(seed) => seed,
        Err(e) => {
            eprintln!("xtask: {e}");
            return 2;
        }
    };
    let signing = ed25519_dalek::SigningKey::from_bytes(&seed);
    let secret = b64(signing.as_bytes());
    let public = b64(signing.verifying_key().as_bytes());
    if let Err(e) = std::fs::write(&key_path, secret + "\n") {
        eprintln!("xtask: write {}: {e}", key_path.display());
        return 2;
    }
    if let Err(e) = std::fs::write(&pub_path, public.clone() + "\n") {
        eprintln!("xtask: write {}: {e}", pub_path.display());
        return 2;
    }
    println!("wrote {} and {}", key_path.display(), pub_path.display());
    println!("public key: {public}");
    println!(
        "keep the .key private; set KA_SIGNING_KEY or leave the file at the repo root to sign"
    );
    0
}

/// The signing key: $KA_SIGNING_KEY (base64) or ka-harness-release.key at the root.
fn load_signing_key() -> Option<ed25519_dalek::SigningKey> {
    let text = match env::var("KA_SIGNING_KEY") {
        Ok(k) if !k.trim().is_empty() => k,
        _ => std::fs::read_to_string(key_paths().0).ok()?,
    };
    let seed: [u8; 32] = unb64(text.trim())?.try_into().ok()?;
    Some(ed25519_dalek::SigningKey::from_bytes(&seed))
}

/// `xtask sign <file>`: write <file>.sig (base64 ed25519 signature).
fn sign(rest: &[String]) -> i32 {
    let Some(file) = rest.first() else {
        eprintln!("xtask: sign <file> required");
        return 2;
    };
    let Some(signing) = load_signing_key() else {
        eprintln!("xtask: no signing key (set KA_SIGNING_KEY or run `cargo xtask keygen`)");
        return 2;
    };
    let Ok(bytes) = std::fs::read(file) else {
        eprintln!("xtask: cannot read {file}");
        return 2;
    };
    use ed25519_dalek::Signer;
    let sig = signing.sign(&bytes);
    let sig_path = format!("{file}.sig");
    if let Err(e) = std::fs::write(&sig_path, b64(&sig.to_bytes()) + "\n") {
        eprintln!("xtask: write {sig_path}: {e}");
        return 2;
    }
    println!("signed {file} -> {sig_path}");
    0
}

/// `xtask release`: musl build -> tar.gz -> signature -> print artifacts.
fn release() -> i32 {
    let target = "x86_64-unknown-linux-musl";
    let code = run(Command::new(cargo_program())
        .args(["build", "-p", "ka-harness", "--release", "--target", target])
        .current_dir(repo_root()));
    if code != 0 {
        return code;
    }
    let bin = repo_root()
        .join("target")
        .join(target)
        .join("release")
        .join("ka");
    let artifact = format!("ka-{target}.tar.gz");
    let code = run(Command::new("tar")
        .args([
            "czf",
            &artifact,
            "-C",
            bin.parent().and_then(Path::to_str).unwrap_or("."),
            "ka",
        ])
        .current_dir(repo_root()));
    if code != 0 {
        return code;
    }
    let code = sign(std::slice::from_ref(&artifact));
    if code != 0 {
        return code;
    }
    println!("artifacts: {artifact} ({artifact}.sig)");
    println!(
        "CI release job embeds KA_PUBKEY into the binary so `ka update` verifies {artifact}.sig"
    );
    0
}

/// Footprint-contract ceilings (README "Footprint contract"): cold start
/// and session memory may not exceed these on any machine, whatever the
/// per-machine baselines.json says.
const HARD_CEILINGS: &[(&str, f64)] = &[("ready_ms", 50.0), ("long_own_mb", 15.0)];

/// The contract ceiling of `metric`, when it has one.
fn hard_ceiling(metric: &str) -> Option<f64> {
    HARD_CEILINGS
        .iter()
        .find(|(name, _)| *name == metric)
        .map(|(_, ceiling)| *ceiling)
}

/// One measured perf baseline.
#[derive(serde::Serialize, serde::Deserialize)]
struct Baselines {
    /// p50 of 5 `ka --version` runs, microseconds (fresh process each).
    version_p50_us: u64,
    /// Peak RSS of one `ka --version` run in KB (None: no GNU time).
    peak_rss_kb: Option<u64>,
    /// Session-bench baselines (`cargo xtask bench`): metric name ->
    /// recorded p50 (`base`) and the gate ceiling (`max`). Baselines are
    /// per-machine: refresh on the release machine with `--update`.
    #[serde(default)]
    session: std::collections::BTreeMap<String, SessionBaseline>,
}

/// One gated session metric: fail when a run exceeds `max`.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy)]
struct SessionBaseline {
    base: f64,
    max: f64,
}

/// Absolute slack added to base*1.3 when `--update` recomputes a gate:
/// small values need room for scheduler jitter, not just 30%.
fn session_floor(metric: &str) -> f64 {
    match metric {
        "idle_cpu_pct" => 2.0,
        "tty_writes_turn" => 150.0,
        "sess5_peak_mb" | "long_own_mb" => 4.0,
        "write200k_ms" | "stream60k_cpu_ms" => 50.0,
        "sess5_cpu_ms" => 40.0,
        _ => 15.0,
    }
}

/// µs timer around one fresh-process run; returns (duration µs, peak RSS KB).
fn time_run(bin: &str) -> (u64, Option<u64>) {
    let start = std::time::Instant::now();
    let output = Command::new("/usr/bin/time")
        .args(["-v", bin, "--version"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    let elapsed_us = start.elapsed().as_micros() as u64;
    let rss = output.ok().and_then(|o| {
        String::from_utf8_lossy(&o.stderr)
            .lines()
            .find_map(|l| l.trim().strip_prefix("Maximum resident set size (kbytes):"))
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    (elapsed_us, rss)
}

/// ±30% regression gate: only upward drift fails.
fn within_tolerance(baseline: u64, current: u64) -> bool {
    current <= baseline.saturating_add(baseline * 30 / 100)
}

/// `xtask bench [--update] [--bin <path>] [--quick]`: measure and gate.
///
/// Two layers: `ka --version` p50 + peak RSS (always), and the session
/// bench (`bench/session_bench.py`: TUI + headless against the mock
/// provider — startup, per-prompt CPU, memory, streaming, syscall
/// count, idle livelock guard). `--quick` skips the session part.
fn bench(rest: &[String]) -> i32 {
    let update = rest.iter().any(|a| a == "--update");
    let quick = rest.iter().any(|a| a == "--quick");
    let bin = rest
        .iter()
        .position(|a| a == "--bin")
        .and_then(|i| rest.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "target/release/ka".to_string());

    let bin_path = repo_root().join(&bin);
    if !bin_path.exists() {
        eprintln!(
            "xtask: {} missing — build it first (cargo build --release -p ka-harness or --bin <path>)",
            bin_path.display()
        );
        return 2;
    }

    // 5 fresh runs, p50 (sorted[2]); RSS from the median run
    let mut runs: Vec<(u64, Option<u64>)> = (0..5).map(|_| time_run(&bin)).collect();
    runs.sort_by_key(|(us, _)| *us);
    let (p50_us, rss) = runs[2];

    // session bench: metric name -> measured value (None: unavailable)
    let session = if quick {
        None
    } else {
        run_session_bench(&bin_path)
    };

    let baseline_path = repo_root().join("baselines.json");
    if update || !baseline_path.exists() {
        let mut b = Baselines {
            version_p50_us: p50_us,
            peak_rss_kb: rss,
            session: std::collections::BTreeMap::new(),
        };
        if let Some(results) = &session {
            for (metric, value) in results {
                if let Some(v) = value {
                    let floor = session_floor(metric);
                    // a gate never relaxes past the contract
                    let max = (v * 1.3 + floor).min(hard_ceiling(metric).unwrap_or(f64::MAX));
                    b.session
                        .insert(metric.clone(), SessionBaseline { base: *v, max });
                }
            }
        }
        let json = serde_json::to_string_pretty(&b).unwrap_or_else(|_| "{}".into());
        if let Err(e) = std::fs::write(&baseline_path, json + "\n") {
            eprintln!("xtask: write {}: {e}", baseline_path.display());
            return 2;
        }
        println!(
            "baseline written: p50 {p50_us}µs, rss {}, session metrics {}",
            rss.map(|k| format!("{k} KB"))
                .unwrap_or_else(|| "n/a".into()),
            b.session.len()
        );
        return 0;
    }

    let parsed: Baselines =
        match serde_json::from_str(&std::fs::read_to_string(&baseline_path).unwrap_or_default()) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("xtask: parse {}: {e}", baseline_path.display());
                return 2;
            }
        };

    let mut failed = false;
    if !within_tolerance(parsed.version_p50_us, p50_us) {
        failed = true;
    }
    println!(
        "version p50: {p50_us}µs (baseline {}µs) {}",
        parsed.version_p50_us,
        if within_tolerance(parsed.version_p50_us, p50_us) {
            "ok"
        } else {
            "REGRESSION"
        }
    );
    match (parsed.peak_rss_kb, rss) {
        (Some(base), Some(cur)) => {
            let ok = within_tolerance(base, cur);
            failed |= !ok;
            println!(
                "peak rss: {cur} KB (baseline {base} KB) {}",
                if ok { "ok" } else { "REGRESSION" }
            );
        }
        (base, cur) => {
            println!(
                "peak rss: {} (baseline {}) — skipped",
                cur.map(|k| format!("{k} KB"))
                    .unwrap_or_else(|| "n/a".into()),
                base.map(|k| format!("{k} KB"))
                    .unwrap_or_else(|| "n/a".into()),
            );
        }
    }

    // session gates: fail only when a measured value exceeds its ceiling
    match (&session, parsed.session.is_empty()) {
        (None, false) if !quick => {
            println!("session bench: skipped (unavailable) — baselines not verified");
        }
        _ => {}
    }
    if let Some(results) = &session {
        if parsed.session.is_empty() {
            println!(
                "session bench: {} metrics measured, no baselines yet — rerun with --update",
                results.len()
            );
        }
        let mut names: Vec<&String> = results.keys().collect();
        names.sort();
        for name in names {
            let Some(value) = results[name] else {
                println!("session {name}: not measured — skipped");
                continue;
            };
            let contract = hard_ceiling(name);
            let verdict = match contract {
                Some(ceiling) if value > ceiling => {
                    failed = true;
                    format!("OVER CONTRACT (ceiling {ceiling})")
                }
                _ => match parsed.session.get(name) {
                    Some(b) if value > b.max => {
                        failed = true;
                        "REGRESSION".to_string()
                    }
                    Some(_) => "ok".to_string(),
                    None => "no baseline".to_string(),
                },
            };
            let ceiling = contract.map_or(String::new(), |c| format!(", contract {c}"));
            match parsed.session.get(name) {
                Some(b) => println!(
                    "session {name}: {value} (base {}, max {}{ceiling}) {verdict}",
                    b.base, b.max
                ),
                None => println!("session {name}: {value}{ceiling} — {verdict}"),
            }
        }
    }
    if failed {
        eprintln!("xtask: perf regression vs baselines.json (investigate or --update)");
        return 1;
    }
    0
}

/// Run `bench/session_bench.py`, parse its results JSON: metric -> value.
/// `None` marks unavailable measurements (e.g. no strace).
fn run_session_bench(
    bin: &std::path::Path,
) -> Option<std::collections::BTreeMap<String, Option<f64>>> {
    let python_ok = Command::new("python3")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if !python_ok {
        println!("session bench: skipped (no python3)");
        return None;
    }
    let out_path = repo_root().join("target/session-bench.json");
    println!(
        "$ python3 bench/session_bench.py --ka {} --out {}",
        bin.display(),
        out_path.display()
    );
    let status = Command::new("python3")
        .arg(repo_root().join("bench/session_bench.py"))
        .arg("--ka")
        .arg(bin)
        .arg("--out")
        .arg(&out_path)
        .status();
    if !status.map(|s| s.success()).unwrap_or(false) {
        eprintln!("xtask: session bench failed (see output above)");
        std::process::exit(3);
    }
    let text = std::fs::read_to_string(&out_path).unwrap_or_default();
    let parsed: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("xtask: parse {}: {e}", out_path.display());
            return None;
        }
    };
    let mut results = std::collections::BTreeMap::new();
    if let Some(map) = parsed.as_object() {
        for (k, v) in map {
            // null = measured-unavailable (e.g. no strace); the "host"
            // string is metadata, not a metric — kept as None and skipped
            // by the gate and by --update
            let value = v.as_f64();
            if k != "host" {
                results.insert(k.clone(), value);
            }
        }
    }
    Some(results)
}

/// One live-smoke scenario.
struct Smoke {
    name: &'static str,
    model: String,
    prompt: &'static str,
    /// Substrings the NDJSON stream must contain (text markers).
    expect_text: &'static str,
    /// Whether a tool call must round-trip.
    expect_tool: bool,
    /// Extra `--dialects` overlay contents (local servers).
    overlay: Option<String>,
}

/// `xtask live-smoke`: scripted one-turn conversations through `ka run`.
/// Requires ANTHROPIC_API_KEY / OPENAI_API_KEY / KA_LM_URL; refuses to
/// run in CI. Exit 1 on the first failure, printing the NDJSON tail.
fn live_smoke() -> i32 {
    if env::var("CI").is_ok() {
        eprintln!("xtask: live-smoke never runs in CI");
        return 2;
    }
    let mut scenarios: Vec<Smoke> = Vec::new();
    if env::var("ANTHROPIC_API_KEY").is_ok_and(|v| !v.is_empty()) {
        scenarios.push(Smoke {
            name: "anthropic-text",
            model: "anthropic/claude-sonnet-5".into(),
            prompt: "Reply with exactly SMOKE-OK and nothing else.",
            expect_text: "SMOKE-OK",
            expect_tool: false,
            overlay: None,
        });
        scenarios.push(Smoke {
            name: "anthropic-tool",
            model: "anthropic/claude-sonnet-5".into(),
            prompt: "Use the read tool on Cargo.toml, then reply with exactly SMOKE-READ.",
            expect_text: "SMOKE-READ",
            expect_tool: true,
            overlay: None,
        });
    }
    if env::var("OPENAI_API_KEY").is_ok_and(|v| !v.is_empty()) {
        scenarios.push(Smoke {
            name: "openai-text",
            model: "openai/gpt-5.1".into(),
            prompt: "Reply with exactly SMOKE-OK and nothing else.",
            expect_text: "SMOKE-OK",
            expect_tool: false,
            overlay: None,
        });
    }
    if let Ok(base) = env::var("KA_LM_URL") {
        let base = base.trim_end_matches('/').to_string();
        scenarios.push(Smoke {
            name: "local-text",
            model: "local/smoke".into(),
            prompt: "Reply with exactly SMOKE-OK and nothing else.",
            expect_text: "SMOKE-OK",
            expect_tool: false,
            overlay: Some(format!(
                "[dialects.\"local/smoke\"]\nwire = \"openai_chat\"\nbase_url = \"{base}/v1\"\ncontext = 32768\n"
            )),
        });
    }
    if scenarios.is_empty() {
        eprintln!(
            "xtask: live-smoke needs ANTHROPIC_API_KEY, OPENAI_API_KEY or KA_LM_URL in the environment"
        );
        return 2;
    }

    let root = repo_root();
    let ka_bin = root.join("target/release/ka");
    if !ka_bin.exists() {
        eprintln!("xtask: build the release binary first (target/release/ka)");
        return 2;
    }

    for smoke in &scenarios {
        println!("── {} ({})…", smoke.name, smoke.model);
        let mut overlay_path = None;
        let mut cmd = Command::new(&ka_bin);
        cmd.arg("run")
            .arg("--model")
            .arg(&smoke.model)
            .arg(smoke.prompt);
        if let Some(overlay) = &smoke.overlay {
            let path = root.join("target/live-smoke-dialects.toml");
            if std::fs::write(&path, overlay).is_err() {
                eprintln!("xtask: cannot write overlay");
                return 2;
            }
            overlay_path = Some(path.clone());
            cmd.arg("--dialects").arg(path);
        }
        let output = cmd.current_dir(&root).output();
        let lines: Vec<String> = match output {
            Ok(o) => String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::to_string)
                .collect(),
            Err(e) => {
                eprintln!("FAIL {}: spawn ka: {e}", smoke.name);
                return 1;
            }
        };
        let joined = lines.join("\n");
        let mut problems: Vec<String> = Vec::new();
        if !joined.contains(smoke.expect_text) {
            problems.push(format!("missing text {:?} in stream", smoke.expect_text));
        }
        if smoke.expect_tool
            && !joined.contains("\"call_started\"")
            && !joined.contains("\"call_output\"")
        {
            problems.push("no tool call round-trip in stream".to_string());
        }
        if !joined.contains("\"turn_finished\"") {
            problems.push("stream never finished (no turn_finished event)".to_string());
        }
        match problems.is_empty() {
            true => println!("   ok"),
            false => {
                eprintln!("FAIL {}: {}", smoke.name, problems.join("; "));
                let tail: Vec<String> = lines.iter().rev().take(20).rev().cloned().collect();
                eprintln!(
                    "--- NDJSON tail ---\n{}\n-------------------",
                    tail.join("\n")
                );
                return 1;
            }
        }
        if let Some(path) = overlay_path {
            let _ = fs::remove_file(path);
        }
    }
    println!("live-smoke: all scenarios passed");
    0
}

/// Regenerate `crates/ka-dialect/models-dev.toml` from https://models.dev:
/// the same rows `ka models --update` converts for the runtime catalog
/// (`ka_dialect::dialects::convert_models_dev_json_at` — one selection
/// policy, one row shape for both), rendered as TOML. Curated
/// `dialects.toml` selectors are never emitted (the converter skips them:
/// their flags and effort budgets win); every tool-capable model on a
/// static endpoint lands with vision, cache mode, effort levels, reasoning
/// replay, tool schema and every published price tier.
fn models_sync() -> i32 {
    let url = "https://models.dev/api.json";
    eprintln!("models-sync: fetching {url}");
    let out = Command::new("curl")
        .args(["-sSL", "--max-time", "60", url])
        .output();
    let bytes = match out {
        Ok(o) if o.status.success() => o.stdout,
        Ok(o) => {
            eprintln!("models-sync: curl failed: {}", o.status);
            return 1;
        }
        Err(e) => {
            eprintln!("models-sync: curl not available: {e}");
            return 1;
        }
    };
    let root: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("models-sync: bad json: {e}");
            return 1;
        }
    };

    // the embedded file carries no version; the runtime converter wants
    // one, so hand it a marker that reads as "embedded"
    let catalog = match ka_dialect::dialects::convert_models_dev_json_at(&root, "embedded") {
        Ok(c) => c,
        Err(e) => {
            eprintln!("models-sync: {e}");
            return 1;
        }
    };
    let Some(dialects) = catalog.get("dialects").and_then(|d| d.as_object()) else {
        eprintln!("models-sync: converter returned no dialects");
        return 1;
    };
    let toml = render_models_dev(dialects);
    // the embedded reader is strict: prove the output parses before it
    // replaces the old file
    if let Err(e) = ka_dialect::dialects::Catalog::parse(&toml) {
        eprintln!("models-sync: rendered catalog does not parse: {e}");
        return 1;
    }
    let rows_written = dialects.len();
    let providers_written = dialects
        .keys()
        .filter_map(|k| k.split_once('/').map(|(p, _)| p.to_string()))
        .collect::<std::collections::BTreeSet<String>>()
        .len();
    let out_path = repo_root().join("crates/ka-dialect/models-dev.toml");
    if let Err(e) = fs::write(&out_path, &toml) {
        eprintln!("models-sync: write failed: {e}");
        return 1;
    }
    eprintln!(
        "models-sync: {} providers, {} models, {} bytes -> {}",
        providers_written,
        rows_written,
        toml.len(),
        out_path.display()
    );
    0
}

/// Render converted catalog rows (the `dialects` object of
/// `convert_models_dev_json`) as `models-dev.toml`, one `[dialects."…"]`
/// block per selector in sorted order and a canonical key order inside
/// each block, so regenerating only ever moves data.
fn render_models_dev(dialects: &serde_json::Map<String, serde_json::Value>) -> String {
    let mut toml = String::new();
    toml.push_str("# ka dialect catalog — generated from https://models.dev (api.json).\n");
    toml.push_str("# Regenerate with: cargo xtask models-sync\n");
    toml.push_str("# Curated rows in dialects.toml win for the same selector; this file only\n");
    toml.push_str("# adds providers and models (real pricing where published, subscription\n");
    toml.push_str("# plans carry priced = false so costs are never fabricated). Each row also\n");
    toml.push_str("# carries the vendor facts models.dev publishes: vision (`input`), prompt\n");
    toml.push_str("# caching (`cache`), effort levels, reasoning replay, the edit-tool schema\n");
    toml.push_str("# and the cache-read / cache-write price tiers.\n\n");
    for (selector, row) in dialects {
        toml.push_str(&format!("[dialects.\"{}\"]\n", toml_string(selector)));
        for key in ["wire", "base_url", "api_key_env", "doc_url"] {
            if let Some(v) = row.get(key).and_then(serde_json::Value::as_str) {
                toml.push_str(&format!("{key} = \"{}\"\n", toml_string(v)));
            }
        }
        if let Some(v) = row.get("context").and_then(serde_json::Value::as_u64) {
            toml.push_str(&format!("context = {v}\n"));
        }
        if let Some(v) = row.get("max_output").and_then(serde_json::Value::as_u64) {
            toml.push_str(&format!("max_output = {v}\n"));
        }
        if let Some(input) = row.get("input").and_then(serde_json::Value::as_array) {
            let mods: Vec<String> = input
                .iter()
                .filter_map(|m| m.as_str().map(|m| format!("\"{}\"", toml_string(m))))
                .collect();
            toml.push_str(&format!("input = [{}]\n", mods.join(", ")));
        }
        // `off` is the default: leave it out, the way the catalog reads it
        if let Some(cache) = row.get("cache").and_then(serde_json::Value::as_str)
            && cache != "off"
        {
            toml.push_str(&format!("cache = \"{cache}\"\n"));
        }
        if let Some(efforts) = row.get("efforts").and_then(serde_json::Value::as_array)
            && !efforts.is_empty()
        {
            let list: Vec<String> = efforts
                .iter()
                .filter_map(|e| e.as_str().map(|e| format!("\"{}\"", toml_string(e))))
                .collect();
            toml.push_str(&format!("efforts = [{}]\n", list.join(", ")));
        }
        if let Some(priced) = row.get("priced").and_then(serde_json::Value::as_bool) {
            toml.push_str(&format!("priced = {priced}\n"));
        }
        if let Some(price) = row.get("price").and_then(serde_json::Value::as_object) {
            toml.push_str(&format!("[dialects.\"{}\".price]\n", toml_string(selector)));
            for key in [
                "input_per_mtok",
                "output_per_mtok",
                "cache_read_per_mtok",
                "cache_write_per_mtok",
            ] {
                if let Some(v) = price.get(key).and_then(serde_json::Value::as_f64) {
                    toml.push_str(&format!("{key} = {}\n", toml_float(v)));
                }
            }
        }
        if let Some(flags) = row.get("flags").and_then(serde_json::Value::as_object)
            && !flags.is_empty()
        {
            toml.push_str(&format!("[dialects.\"{}\".flags]\n", toml_string(selector)));
            if let Some(v) = flags
                .get("reasoning_field")
                .and_then(serde_json::Value::as_str)
            {
                toml.push_str(&format!("reasoning_field = \"{}\"\n", toml_string(v)));
            }
            if flags
                .get("replay_reasoning")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
            {
                toml.push_str("replay_reasoning = true\n");
            }
            if let Some(v) = flags
                .get("tool_dialect")
                .and_then(serde_json::Value::as_str)
                && v != "native"
            {
                toml.push_str(&format!("tool_dialect = \"{v}\"\n"));
            }
            // defaults inside a `[flags]` table: `structured` on, `tools` off
            if flags.get("structured").and_then(serde_json::Value::as_bool) == Some(false) {
                toml.push_str("structured = false\n");
            }
            if flags.get("tools").and_then(serde_json::Value::as_bool) == Some(true) {
                toml.push_str("tools = true\n");
            }
        }
        toml.push('\n');
    }
    toml
}

/// A TOML basic string's escaped body.
fn toml_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// A price as TOML: whole-dollar rates keep a decimal point so they read
/// as floats (`3.0`), everything else in Rust's shortest form.
fn toml_float(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{render_models_dev, toml_float};

    /// models.dev rows → runtime catalog → TOML → typed catalog: the
    /// embedded file and a refresh carry the same facts.
    #[test]
    fn models_dev_render_roundtrips_through_the_strict_catalog() {
        let root = serde_json::json!({
            "deepseek": { "id": "deepseek", "api": "https://api.deepseek.com",
                "env": ["DEEPSEEK_API_KEY"], "doc": "https://doc.example/x",
                "models": {
                    "deepseek-v4-pro": { "id": "deepseek-v4-pro", "tool_call": true, "reasoning": true,
                        "reasoning_options": [{"type": "effort", "values": ["low", "max"]}],
                        "modalities": {"input": ["text"]},
                        "limit": {"context": 1048576, "output": 393216},
                        "cost": {"input": 0.66, "output": 1.98, "cache_read": 0.022, "cache_write": 0} },
                    "deepseek-flash": { "id": "deepseek-flash", "tool_call": true }
                } },
            "openrouter": { "id": "openrouter", "api": "https://openrouter.ai/api/v1",
                "env": ["OPENROUTER_API_KEY"],
                "models": {
                    "anthropic/claude-sonnet-4.6": { "id": "anthropic/claude-sonnet-4.6", "tool_call": true,
                        "reasoning": true, "structured_output": false,
                        "reasoning_options": [{"type": "effort", "values": ["none", "high"]}],
                        "modalities": {"input": ["text", "image"]},
                        "cost": {"input": 3, "output": 15, "cache_read": 0.3, "cache_write": 3.75} }
                } },
            "acme-plan": { "id": "acme-plan", "api": "https://acme.example/plan/v1", "env": ["ACME_API_KEY"],
                "models": { "m": { "id": "m", "tool_call": true, "cost": {"input": 0, "output": 0} } } }
        });
        let catalog = ka_dialect::dialects::convert_models_dev_json_at(&root, "embedded").unwrap();
        let dialects = catalog["dialects"].as_object().unwrap();
        // the curated `deepseek/deepseek-flash` row is never re-emitted
        assert!(!dialects.contains_key("deepseek/deepseek-flash"));
        let text = render_models_dev(dialects);
        assert!(text.contains("[dialects.\"deepseek/deepseek-v4-pro\"]\nwire = \"openai_chat\"\n"));
        assert!(text.contains(
            "input = [\"text\"]\ncache = \"key\"\nefforts = [\"low\", \"max\"]\npriced = true\n"
        ));
        assert!(text.contains("cache_read_per_mtok = 0.022\n"));
        assert!(text.contains(
            "reasoning_field = \"reasoning_effort\"\nreplay_reasoning = true\ntools = true\n"
        ));
        assert!(text.contains(
            "input = [\"text\", \"image\"]\ncache = \"control\"\nefforts = [\"high\"]\n"
        ));
        assert!(text.contains("input_per_mtok = 3.0\noutput_per_mtok = 15.0\ncache_read_per_mtok = 0.3\ncache_write_per_mtok = 3.75\n"));
        assert!(text.contains(
            "reasoning_field = \"reasoning\"\nreplay_reasoning = true\ntool_dialect = \
             \"claude_edit\"\nstructured = false\ntools = true\n"
        ));
        assert!(text.contains("[dialects.\"acme-plan/m\"]\nwire = \"openai_chat\"\nbase_url = \"https://acme.example/plan/v1\"\napi_key_env = \"ACME_API_KEY\"\ncontext = 0\ninput = [\"text\"]\npriced = false\n[dialects.\"acme-plan/m\".flags]\ntools = true\n"));
        // strict parse back: every row typed, every enrichment field intact
        let parsed = ka_dialect::dialects::Catalog::parse(&text).unwrap();
        let pro = parsed.get("deepseek/deepseek-v4-pro").unwrap();
        assert_eq!(pro.cache, ka_dialect::dialects::Cache::Key);
        assert_eq!(pro.efforts, vec!["low".to_string(), "max".to_string()]);
        assert_eq!(pro.price.cache_read_per_mtok, Some(0.022));
        assert!(pro.flags.replay_reasoning && pro.flags.tools);
        assert_eq!(
            pro.flags.reasoning_field.as_deref(),
            Some("reasoning_effort")
        );
        let claude = parsed
            .get("openrouter/anthropic/claude-sonnet-4.6")
            .unwrap();
        assert_eq!(claude.cache, ka_dialect::dialects::Cache::Control);
        assert_eq!(claude.price.cache_write_per_mtok, Some(3.75));
        assert_eq!(
            claude.flags.tool_dialect,
            ka_dialect::dialects::ToolDialect::ClaudeEdit
        );
        assert!(!claude.flags.structured);
        let plan = parsed.get("acme-plan/m").unwrap();
        assert!(!plan.priced);
        assert_eq!(plan.cache, ka_dialect::dialects::Cache::Off);
        // whole rates keep a float marker, the rest print shortest
        assert_eq!(toml_float(3.0), "3.0");
        assert_eq!(toml_float(0.075), "0.075");
    }

    #[test]
    fn tolerance_gates_upward_drift_only() {
        use super::within_tolerance;
        assert!(within_tolerance(1000, 1000));
        assert!(within_tolerance(1000, 1299));
        assert!(within_tolerance(1000, 1300));
        assert!(!within_tolerance(1000, 1301));
        // improvements always pass
        assert!(within_tolerance(1000, 100));
    }
}
