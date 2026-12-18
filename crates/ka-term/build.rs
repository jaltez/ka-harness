//! Stages the workspace `CHANGELOG.md` for the `/changelog` pager.
//!
//! Cargo ships only the files inside a package's directory, so a crate
//! package (`cargo install ka-harness`) carries no changelog: the build
//! stages the real file when the checkout has it, and a pointer to the
//! repository's changelog otherwise — the pager never costs a build.

use std::path::{Path, PathBuf};

fn main() {
    if let Err(error) = stage() {
        panic!("ka-term: {error}");
    }
}

/// Copy the changelog the pager embeds into `$OUT_DIR`.
fn stage() -> Result<(), String> {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let source = Path::new(&manifest).join("../../CHANGELOG.md");
    println!("cargo:rerun-if-changed={}", source.display());
    let repository = std::env::var("CARGO_PKG_REPOSITORY").unwrap_or_default();
    println!("cargo:rerun-if-env-changed=CARGO_PKG_REPOSITORY");
    let text = match std::fs::read_to_string(&source) {
        Ok(text) => text,
        Err(_) => format!(
            "# Changelog\n\nThis build came from a crate package, which carries no changelog.\n\
             Read it at {repository}/blob/main/CHANGELOG.md\n"
        ),
    };
    let out = out_dir().join("CHANGELOG.md");
    std::fs::write(&out, text).map_err(|error| format!("cannot stage {}: {error}", out.display()))
}

fn out_dir() -> PathBuf {
    PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default())
}
