# Vendored code

The speech engines are copied into `core/`, so a clone builds offline and nothing
is fetched at build time. Revisions were established on 15 December 2026 by
comparing git blob hashes with upstream.

| Path | Upstream | Revision | Local state |
|---|---|---|---|
| `core/third_party/ggml/` | [ggml-org/ggml](https://github.com/ggml-org/ggml) | `v0.22.0` | unmodified (one extra build script file) |
| `core/whisper/` | [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) | `v1.9.6` | `include/whisper.h` and `src/whisper.cpp` changed |
| `core/parakeet/` | [mudler/parakeet.cpp](https://github.com/mudler/parakeet.cpp) | closest match `c79ab44` | 56 files identical; `backend`, `ggml_graph`, `mel`, `model`, `model_loader`, `prediction` and `relpos_attention` (`.cpp`) differ |

`core/bonsai/` is this project's own code.

Upstream security fixes do not arrive by themselves: Renovate and the dependency
scan do not see vendored C++. When updating an engine, compare it with the
revision above, carry the local changes over and update this table.
