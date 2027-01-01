# Third-Party Notices and Model Licenses

`paratype` itself is licensed under the MIT License (see `LICENSE`). This file records the licenses of vendored C/C++ libraries, Rust crates, system libraries, and optional downloadable models.

## Vendored Native Source (`core/`)

Upstream revisions and local changes: [VENDOR.md](VENDOR.md).

| Component | Path | License | Notes |
|---|---|---|---|
| **ggml** | `core/third_party/ggml/` | MIT | Tensor math and CPU/Vulkan/CUDA execution runtime |
| **parakeet.cpp** | `core/parakeet/` | MIT (`core/parakeet/LICENSE`) | FastConformer + TDT/CTC/RNN-T GGML inference engine |
| **whisper.cpp** | `core/whisper/` | MIT | Whisper GGML speech-to-text inference engine |
| **Bonsai engine** | `core/bonsai/` | MIT (this project) | Reads the Hadamard GGUF format published by PrismML in their MIT-licensed llama.cpp fork |
| **dr_wav** | `core/parakeet/dr_wav.h` | MIT-0 / Unlicense | Header-only WAV decoder |

## Dynamic System Libraries (`paratype-app`)

`paratype-app` dynamically links system shared libraries on Linux:

- **GTK 4** (`libgtk-4`) — LGPL-2.1-or-later
- **gtk4-layer-shell** (`libgtk4-layer-shell`) — LGPL-3.0-or-later / MIT wrapper depending on distro package (GTK layer-shell integration for Wayland compositors)
- **ALSA** (`libasound2`) — LGPL-2.1-or-later (via `cpal` on Linux)

No GPL-only binaries or libraries (`eSpeak NG`, `ffmpeg-gpl`, etc.) are compiled into or bundled with `paratype`.

## Rust Crates (`crates/`)

The direct dependencies (`cpal`, `dirs`, `evdev`, `gtk4`, `gtk4-layer-shell`, `reqwest`, `serde`, `serde_json`, `toml`, `thiserror`) are MIT, Apache-2.0 or both. `Cargo.lock` also pulls in, transitively, crates under other permissive licences (ISC, BSD-3-Clause, Unicode-3.0, Zlib) and two worth naming:

- `option-ext` (via `dirs`): MPL-2.0, used unmodified
- `webpki-roots` (via `reqwest`): CDLA-Permissive-2.0, the root certificate list

No crate in the lock file is GPL-licensed.

## Test data

`bench/cleanup/messy.jsonl` and `real.jsonl` contain sentences from the test split of
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC-BY-4.0). In `messy.jsonl`
fillers, repeats and take-backs were added; `real.jsonl` pairs the sentences with machine
transcripts of the recordings. No audio is included.

## Optional Downloadable Models (User-Fetched at Runtime)

`paratype` does not redistribute model weights in git. When configured, users download models directly from upstream hubs and remain bound by those upstream licenses:

- **Parakeet TDT 0.6B v3** (default; NVIDIA, GGUF conversion from `handy-computer/parakeet-tdt-0.6b-v3-gguf`) — CC-BY-4.0, attribution to NVIDIA required
- **Pianissimo-da** (`KlangAI/pianissimo-da-gguf`, by [Klang](https://klang.ai)) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), attribution to Klang required. Fine-tuned from NVIDIA's Parakeet TDT 0.6B v3 (CC-BY-4.0) and used unchanged
- **Parakeet Redux** (`moondream/parakeet-redux`, supported if you supply the file) — CC-BY-4.0
- **Whisper large-v3-turbo** (OpenAI, GGML conversion from `ggerganov/whisper.cpp`) — MIT
- **Edda v0.2** (`danish-foundation-models/edda-v0.2`) — Apache-2.0 on its model card. It was trained on CoRal-v3 (OpenRAIL-D), whose use restrictions carry over to derived models and their users; read that licence before use
- **Ekko v1 Tiny** (`RyeAI/ekko-v1-tiny`) — NVIDIA Open Model License
- **Qwen3.5 4B / 9B** (Flow cleanup) — Apache-2.0
- **munin-qwen3.5-9B** (Flow cleanup) — Apache-2.0 on its model card
- **Ternary-Bonsai-2 2B / 4B / 9B, Bonsai-8B** (PrismML, Flow cleanup) — Apache-2.0

**TinyASR** (Telegram Messenger / dkaraush, Apache-2.0) was benchmarked with `scripts/bench-tinyasr.py`. Paratype does not include, download or use it.

**Cohere Transcribe 2.0 Nano** (Cohere Labs, Apache-2.0; GGUF by handy-computer) was benchmarked. Paratype does not include or download it.

## Design & Workflow Inspiration

- **[anomalyco/hex](https://github.com/anomalyco/hex)** (MIT) — inspired Paratype's clean-room implementations of `Ctrl+Alt+V` re-paste, deterministic post-dictation transform hooks, `local-api.json` discovery + `/v1/streams`, read-only stdio `paratype mcp`, and atomic Voice+Screen+Ink `.ptnote` annotation bundles. No source code was copied.

`scripts/setup-models.sh` pins each download to a revision and SHA-256.
