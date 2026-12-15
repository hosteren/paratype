# Vendored code

The speech engines are copied into `core/`, so a clone builds offline and nothing
is fetched at build time. Revisions were established on 15 December 2026 by
comparing git blob hashes with upstream.

| Path | Upstream | Revision | Local state |
|---|---|---|---|
| `core/third_party/ggml/` | [ggml-org/ggml](https://github.com/ggml-org/ggml) | `v0.22.0` | unmodified (one extra build script file) |
| `core/whisper/` | [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) | `v1.9.6` | `include/whisper.h` and `src/whisper.cpp` changed |
| `core/parakeet/` | [mudler/parakeet.cpp](https://github.com/mudler/parakeet.cpp) | closest match `c79ab44` | 49 files identical; `backend`, `conformer`, `fft`, `ggml_graph`, `joint`, `mel`, `model`, `model_loader`, `prediction`, `prompt_kernel`, `relpos_attention` and `subsampling` (`.cpp`) differ, as does `model_loader.hpp` |

`core/bonsai/` is this project's own code.

Changes made here for security (15 December 2026, found by a scan of this tree):
model header values and tensor shapes are checked at load with real errors instead
of `assert()`, in `whisper.cpp` (header ranges, mel filter size against the header,
short reads), and in Parakeet's `model_loader`, `joint`, `fft`, `mel`,
`prompt_kernel`, `conformer` and `subsampling`. Upstream will not have these; keep
them when updating. Tests: `crates/paratype-core-sys/tests/bad_whisper_models.rs`
and `core/tests/parakeet_header_test.cpp`, both run by `scripts/sanitize-loader.sh`.

Upstream security fixes do not arrive by themselves: Renovate and the dependency
scan do not see vendored C++. When updating an engine, compare it with the
revision above, carry the local changes over and update this table.
