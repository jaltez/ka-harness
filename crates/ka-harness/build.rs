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
    println!(
        "cargo:rerun-if-changed={}",
        root.join(".git/HEAD").display()
    );
    // Release builds set `panic = "abort"` (no stack unwinding), so the
    // binary-search `.eh_frame_hdr` index (~124 KB) is unused dead weight.
    if std::env::var("PROFILE").as_deref() == Ok("release")
        && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
    {
        println!("cargo:rustc-link-arg-bin=ka=-Wl,--no-eh-frame-hdr");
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
