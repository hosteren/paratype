# Status — Paratype

**Last updated:** 2026-12-16
**State:** Active native C++17 + 5-crate Rust workspace (`v0.1.0`+)

## Current Position
- **Architecture:** C++17 + GGML speech core (`core/`) linked into the 5-crate Rust workspace (`crates/*`), with GTK4 + `gtk4-layer-shell` overlay UI and Wayland/KWin focus/click invariants (`AGENTS.md`).
- **Recent landed work (`f7b4421`, `d25832c`):** `tempfile.gettempdir()` portability fix in benchmarks, installer `--autostart` flag, `TRUST.md` / `VENDOR.md` / `NOTICES.md` / `BENCHMARKS.md` updates, and public-release hygiene.
- **Build & test commands:** C++ core (`cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build core/build --parallel`), Rust checks (`cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`).
