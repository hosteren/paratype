use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let build_dir = workspace_root.join("core").join("build");
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    // So `cargo run` and `cargo test` find the core. `scripts/install.sh` puts the
    // library beside the binary and leaves the build tree out of it.
    println!("cargo:rerun-if-env-changed=PARATYPE_INSTALL_BUILD");
    if env::var_os("PARATYPE_INSTALL_BUILD").is_none() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", build_dir.display());
    }
}
