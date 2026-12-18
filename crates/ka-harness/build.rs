use std::path::{Path, PathBuf};

fn main() {
    // stamp version + git hash into --version (release tarballs without
    // .git build fine; the hash is omitted)
    let pkg = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_string());
    let root = workspace_root();
    let full = match git_hash(&root) {
        Some(hash) => format!("{pkg} ({hash})"),
        None => pkg,
    };
    println!("cargo:rustc-env=KA_VERSION={full}");
    // release signing pubkey: `KA_PUBKEY=<base64> cargo build` embeds it so
    // `ka update` can verify release signatures (absent = unsigned build)
    if let Ok(pubkey) = std::env::var("KA_PUBKEY") {
        println!("cargo:rustc-env=KA_PUBKEY={pubkey}");
    }
    // the stamp's inputs, so the next build carries each one: the package
    // version, the signing key, and the commit the branch points at (a
    // commit rewrites `.git/refs/…`, not `.git/HEAD`)
    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");
    println!("cargo:rerun-if-env-changed=KA_PUBKEY");
    println!(
        "cargo:rerun-if-changed={}",
        root.join(".git/HEAD").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root.join(".git/refs").display()
    );
    // Release builds set `panic = "abort"` (no stack unwinding), so the
    // `.eh_frame` unwind tables (~1 MiB) and their binary-search
    // `.eh_frame_hdr` index are unused dead weight: rustc >= 1.92 emits
    // them even under `panic = "abort"` (for `RUST_BACKTRACE` frames), and
    // `-C force-unwind-tables=no` cannot drop them from this fat-LTO build
    // (the merged module inherits std's pre-compiled `uwtable` flag). The
    // linker discards them instead; the trade is that a release `ka`
    // prints no stack frames under `RUST_BACKTRACE`.
    if std::env::var("PROFILE").as_deref() == Ok("release")
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
    {
        let script = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default())
            .join("link/discard-eh-frame.ld");
        println!("cargo:rustc-link-arg-bin=ka=-Wl,--no-eh-frame-hdr");
        println!("cargo:rustc-link-arg-bin=ka=-Wl,-T,{}", script.display());
        println!("cargo:rerun-if-changed={}", script.display());
    }
}

/// The workspace root: two levels above this crate's manifest dir.
fn workspace_root() -> PathBuf {
    Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default()).join("../..")
}

fn git_hash(root: &Path) -> Option<String> {
    let head = std::fs::read_to_string(root.join(".git/HEAD")).ok()?;
    let referenced = head
        .strip_prefix("ref: ")
        .and_then(|r| std::fs::read_to_string(root.join(".git").join(r.trim())).ok())?;
    Some(referenced.trim().chars().take(12).collect())
}
