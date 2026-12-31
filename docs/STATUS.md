# Status — Paratype

**Last updated:** 2026-12-31
**State:** Active native C++17 + 5-crate Rust workspace (`v0.1.0`+); Wave 14 `r3-base-lin30` merge/quant sweep recorded (`860eafd`)

## Current Position
- **Architecture:** C++17 + GGML speech core (`core/`) linked into the 5-crate Rust workspace (`crates/*`), with GTK4 + `gtk4-layer-shell` overlay UI and Wayland/KWin focus/click invariants (`AGENTS.md`).
- **Wave 14 `da-en-turbo-r4` merge schedule & quantization sweep (`860eafd`, [report](../factory/evidence/da-en-turbo-r4-merge-quant--REPORT.md)):**
  - Added `--encoder-schedule` (`constant`, `linear-ramp`, `late-boost`) to `scripts/merge-whisper-ggml.py` with tests; `constant` reproduced `c8c6160` (`r3-base-lin30`) bit-for-bit (`dev all 7.35%`).
  - **Default unified winner — `r3-base-lin30` `q5_0`** (`547.45 MiB`, SHA-256 `97c80609ca84…`): FLEURS `test` **`6.95%` / `da 7.59%` / `en 6.06%`**, **`0` loops** on both `dev` and `test`, **`37.73×` RTF** (`PASS` vs 3-parent `test` gate).
  - **Compact 0-loop option — `q4_k`** (`452.03 MiB`, SHA-256 `4537dedbfd08…`): `test 7.07% / da 7.77% / en 6.11%`, `0` loops (`dev`+`test`), `37.98×` RTF (`PASS` vs 3-parent `test` gate).
  - **Max-accuracy reference — `q8_0`** (`833.69 MiB`): `test 6.90% / da 7.55% / en 6.01%`, `36.44×` RTF (note: `1` repetition loop on `dev`; not retained in factory models dir).
  - Both `q5_0` and `q4_k` are cached on `devbox` (`~/.cache/paratype/factory/models/`); no `.bin` weights committed or uploaded.
- **TinyASR benchmark ([report](reports/2026-12-30-tinyasr-benchmark.md)):** not worth integrating. `test 13.70% / da 17.55% / en 8.36%` against Parakeet `13.30 / 18.64 / 5.87`; about 3.5x faster on the CPU and much smaller, but English missed the limit by 1.49 points.
- **Pianissimo-da and Cohere Nano ([report](reports/2026-12-30-pianissimo-and-nano-screening.md)):** as a pair `6.37%` (`da 7.54%` / `en 4.74%`) against the merge's `6.95%`, if the right profile is picked. Pianissimo runs in our engine on the CPU as it is. [Per-profile engines](plans/2026-12-30-per-profile-engines.md): steps 1 to 3 built: a speech profile can hold a local model or a server, and you switch from the bar, Settings or `paratype profile next`. `setup-models.sh --pianissimo-da` downloads Pianissimo. **Known problem:** five-minute recordings need 7.7 GB of memory, and the default Parakeet gets 56% of the words wrong on Danish ones; split long recordings at pauses next.
- **Honest caveats:**
  - FLEURS `test` (1,577 clips) was reused across Rounds 1, 3, and 4 — no longer a blind holdout.
  - `thorhojhus/whisper-large-v3-turbo-danish` reports training partly on FLEURS (split unspecified), so Danish WER may be optimistic.
  - All 7 candidates missed the `dev` `en <= 6.52%` gate (best `r3-base-lin30`: `6.89%`) while clearing `test` `en <= 6.15%`.
  - License inheritance: `edda-v0.2` and `thorhojhus/whisper-large-v3-turbo-danish` inherit **CoRal OpenRAIL-D** restrictions — do not publish merged weights without review.
  - Real-world non-FLEURS dictation checklist (DA, EN, code-switched DA+EN, quiet/noisy/short clips) remains open before promoting as default.
- **Build & test commands:** C++ core (`cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build core/build --parallel`), Rust checks (`cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace`).
