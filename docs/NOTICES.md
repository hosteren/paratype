# Third-Party Notices and Model Licenses

`paratype` itself is licensed under the MIT License (see `LICENSE`). This file records the licenses of vendored C/C++ libraries, Rust crates, system libraries, and optional downloadable models.

## Vendored Native Source (`core/`)

| Component | Path | License | Notes |
|---|---|---|---|
| **ggml** | `core/third_party/ggml/` | MIT | Tensor math and CPU execution runtime |
| **parakeet.cpp** | `core/parakeet/` | MIT / Apache-2.0 | FastConformer + TDT/CTC GGML inference engine |
| **dr_wav** | `core/parakeet/dr_wav.h` | MIT-0 / Unlicense | Header-only WAV decoder |

## Dynamic System Libraries (`paratype-app`)

`paratype-app` dynamically links system shared libraries on Linux:

- **GTK 4** (`libgtk-4`) — LGPL-2.1-or-later
- **gtk4-layer-shell** (`libgtk4-layer-shell`) — LGPL-3.0-or-later / MIT wrapper depending on distro package (GTK layer-shell integration for Wayland compositors)
- **ALSA** (`libasound2`) — LGPL-2.1-or-later (via `cpal` on Linux)

No GPL-only binaries or libraries (`eSpeak NG`, `ffmpeg-gpl`, etc.) are compiled into or bundled with `paratype`.

## Rust Crates (`crates/`)

All Rust workspace dependencies (`cpal`, `evdev`, `gtk4`, `gtk4-layer-shell`, `reqwest`, `serde`, `serde_json`, `toml`, `thiserror`) are dual-licensed MIT / Apache-2.0 or MIT.

## Optional Downloadable Models (User-Fetched at Runtime)

`paratype` does not redistribute model weights in git. When configured, users download models directly from upstream hubs and remain bound by those upstream licenses:

- **Parakeet Redux** (`moondream/parakeet-redux` GGUF) — CC-BY-4.0 (attribution required; commercial and open-source use permitted under CC-BY-4.0 terms)
- **NVIDIA Parakeet / Canary** GGUF conversions — CC-BY-4.0
- **Ternary-Bonsai-2-2B** (`prism-ml/Ternary-Bonsai-2-2B-gguf`, ~550 MB Q2_0 / 1-bit ternary) — Apache-2.0 (run via loopback `llama-server` from upstream `llama.cpp`, MIT)
