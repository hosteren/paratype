# Paratype — Repository Agent Contract

- **License:** MIT (`LICENSE`). Never add GPL-only source code or static GPL dependencies without explicit owner sign-off.
- **Architecture:** Native C++17 + GGML speech core (`core/`) dynamically/statically linked into a 5-crate Rust workspace (`crates/*`), with a zero-focus GTK4 + `gtk4-layer-shell` floating dictation pill supporting data-only TOML HUD themes (`themes/*.toml`, Dark + Light, including **Solar Vellum**, **Admiralty Sonar**, and **Atelier Quill**). See [docs/THEMES.md](docs/THEMES.md).
- **Security & Privacy Hygiene:**
  - Never bind servers to `0.0.0.0`. Loopback `127.0.0.1` only for local `llama-server` Flow cleanup.
  - Never commit LAN IPs, private hostnames, personal home paths, `.env` secrets, or GGUF model weights.
  - Never disable or bypass pre-commit/CI gates (`betterleaks`, `actionlint`, `public-release-preflight.sh`).
- **Build & Test:**
  - C++ core: `cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build core/build --parallel`
  - Workspace: `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`
  - Themes (headless, zero-dep): `python3 scripts/verify_theme.py --all && python3 -m unittest discover -s scripts -p 'test_*.py'`
- **Wayland, Vulkan & Diagnostics Invariants:**
  - `paratype_core_open` defaults `GGML_VK_DISABLE_COOPMAT2=1` and `PARAKEET_DEVICE=cpu` (on Vulkan-only builds without CUDA, via `setenv(..., 0)`) because GGML Vulkan returns wrong FastConformer transcripts (rechecked December 2026, after dithering fixed the separate blank-output bug on quiet lead-ins) while CPU is correct with 0 MB VRAM; Flow models stay on `Vulkan0`.
  - Keep `LayerShell` `KeyboardMode::None` on overlay pills so Wayland focus stays with the active app, **without** setting `focusable(false)` / `can_focus(false)` on the GTK window/buttons (which blocks pointer clicks on KWin).
  - Emit concise `[paratype]` structured stderr telemetry for startup, audio capture duration/RMS, noise-gate drops, STT latency, Flow mode/latency, and injection backend.
- **Documentation:** Update `README.md` and `docs/NOTICES.md` whenever changing model licenses, hotkey defaults, or supported backends.
