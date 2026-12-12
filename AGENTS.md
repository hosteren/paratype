# Paratype — Repository Agent Contract

- **License:** MIT (`LICENSE`). Never add GPL-only source code or static GPL dependencies without explicit owner sign-off.
- **Architecture:** Native C++17 + GGML speech core (`core/`) dynamically/statically linked into a 5-crate Rust workspace (`crates/*`), with a zero-focus GTK4 + `gtk4-layer-shell` floating dictation pill styled in **Nordic Paper & Ink** (Dark + Light).
- **Security & Privacy Hygiene:**
  - Never bind servers to `0.0.0.0`. Loopback `127.0.0.1` only for local `llama-server` Flow cleanup.
  - Never commit LAN IPs, private hostnames, personal home paths, `.env` secrets, or GGUF model weights.
  - Never disable or bypass pre-commit/CI gates (`betterleaks`, `actionlint`, `public-release-preflight.sh`).
- **Build & Test:**
  - C++ core: `cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build core/build --parallel`
  - Workspace: `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`
- **Documentation:** Update `README.md` and `docs/NOTICES.md` whenever changing model licenses, hotkey defaults, or supported backends.
