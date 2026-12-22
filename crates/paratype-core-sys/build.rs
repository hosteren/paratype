use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let core_dir = workspace_root.join("core");
    let build_dir = core_dir.join("build");

    println!(
        "cargo:rerun-if-changed={}",
        core_dir.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        core_dir.join("include/paratype_core.h").display()
    );
    for dir in [
        "src",
        "parakeet",
        "bonsai",
        "whisper",
        "third_party/ggml/src",
    ] {
        println!("cargo:rerun-if-changed={}", core_dir.join(dir).display());
    }

    // Configure once; always run the (incremental) build so C++ edits are never stale.
    if !build_dir.join("CMakeCache.txt").exists() {
        let cfg_status = Command::new("cmake")
            .args([
                "-S",
                core_dir.to_str().expect("utf-8 core path"),
                "-B",
                build_dir.to_str().expect("utf-8 build path"),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
            ])
            .status()
            .expect("failed to invoke cmake; install cmake and ninja-build");
        assert!(cfg_status.success(), "cmake configure failed");
    }
    let build_status = Command::new("cmake")
        .args([
            "--build",
            build_dir.to_str().expect("utf-8 build path"),
            "--parallel",
        ])
        .status()
        .expect("failed to invoke cmake --build");
    assert!(build_status.success(), "cmake build failed");

    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=dylib=paratype_core");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", build_dir.display());
}
