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
- **Wayland, Vulkan & Diagnostics Invariants:**
  - `paratype_core_open` defaults `GGML_VK_DISABLE_COOPMAT2=1` (`getenv`/`setenv(..., 0)`) to avoid NVIDIA Vulkan `NV_coopmat2v` blank-transcript bugs while keeping `KHR_coopmat`.
  - Keep `LayerShell` `KeyboardMode::None` on overlay pills so Wayland focus stays with the active app, **without** setting `focusable(false)` / `can_focus(false)` on the GTK window/buttons (which blocks pointer clicks on KWin).
  - Emit concise `[paratype]` structured stderr telemetry for startup, audio capture duration/RMS, noise-gate drops, STT latency, Flow mode/latency, and injection backend.
- **Documentation:** Update `README.md` and `docs/NOTICES.md` whenever changing model licenses, hotkey defaults, or supported backends.
