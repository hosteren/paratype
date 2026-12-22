# Flow Cleanup LLM Engine & Benchmarks

Paratype runs its post-ASR Flow cleanup LLM **in-process on Vulkan0** (`core/bonsai`) with FP16 KV caching, a 4-slot LRU prefix KV/SSM cache, zero external server dependencies, and deterministic safety guardrails (`crates/paratype-inject`).

## Architecture & Pipeline

- **Multi-architecture GGML loader (`core/bonsai`):** Supports `qwen35` (2B/4B/9B, including PrismML `gdn_v_grouped` DeltaNet permutation and `nextn_predict_layers`), `qwen3`, `qwen2`, and `llama` across `Q1_0`, `Q2_0`, and `Q4_K_M` weights.
- **Correct pretokenizer & sampler (`bonsai_tokenizer.cpp`, `bonsai_infer.cpp`):** Preserves multi-digit integers cleanly and disables repetition penalty when `temperature <= 0.0` so valid repeated words in dictated speech are never dropped.
- **FP16 KV cache + 4-slot LRU prefix cache (`bonsai_infer.cpp`):** Halves full-attention KV memory and keeps EN Clean, DA Clean, Code, and Concise prefixes warm concurrently.
- **One Clean prompt file (`prompts/clean.json`):** English and Danish rules plus examples, read by the app and by `scripts/bench-flow-v2.py`, so a measured prompt is the shipped prompt.
- **Danish-routed `routed_3shot` prompts + dedicated `Concise` pack (`crates/paratype-inject`):** `detect_utterance_language()` routes Danish text to Danish Edit-Only instructions and few-shot turns; `CleanupMode::Concise` carries dedicated compression examples.
- **Dynamic token cap + fast-path bypass (`crates/paratype-app`):** Bounds Flow output to `(raw_words * 3 + 24).clamp(24, 256)` and skips clean 1–4 word bursts with zero fillers or `<hints>` in `0.0 ms`.
- **Deterministic guardrails (`verify_llm_output`):** Blocks `language_flip`, `question_answered`, `word_overlap_collapse` (skipped in `Code` mode), `topic_divergence`, `continuation_bloat`, `repetition_loop`, and assistant wrappers/refusals, failing open to raw aliased ASR.
- **In-app discovery:** Settings -> **Cleanup** lists Flow `.gguf` files in `~/.cache/paratype/models/` and reloads `FlowEngine` asynchronously.

## Benchmark Summary (RTX 4060 Ti Vulkan0)

Tuning-set results on 40 clips: they read better than the [held-out results](BENCHMARKS.md#held-out-results-start-here). These are measured combinations, not the shipped defaults: out of the box Flow is off and speech recognition uses Parakeet. The Edda merge is not yet published.

Full methodology and sweep tables (40 unseen zero-leakage Flow v2 cases + 40 real `google/fleurs` DA+EN clips) live in [BENCHMARKS.md](BENCHMARKS.md).

| Profile | ASR (`~/.cache/paratype/models/`) | Flow LLM | Flow v2 /40 | FLEURS E2E WER | Co-resident VRAM |
|---|---|---|---:|---:|---:|
| **Balanced EN+DA** | `ggml-edda-turbo-en-da-q5_0.bin` (`enc=0.60/dec=0.25`, `beam=1, ti=0.0`) | `Qwen3.5-4B-Q4_K_M.gguf` | **36/40 (90%, 3.63% WER)** | **7.17%** (~787 ms E2E) | **~4.0 GiB** |
| **Max Quality EN+DA** | `ggml-edda-turbo-en-da-q5_0.bin` (`enc=0.60/dec=0.25`, `beam=1, ti=0.0`) | `Qwen3.5-9B-Q4_K_M.gguf` | **37/40 (92%, 2.07% WER)** | **6.18%** (`DA 5.18% / EN 7.09%`) | ~6.9 GiB |
| **English-First / 99-Lang** | `ggml-large-v3-turbo-q5_0.bin` (Settings: `beam=5, temp_inc=0.2`) | `Qwen3.5-9B-Q4_K_M.gguf` | **37/40 (92%, 2.07% WER)** | **6.67%** (`DA 7.77% / EN 5.67%`) | ~7.0 GiB |

## Install Profiles

```bash
# Balanced (~2.6 GiB Flow + ~547 MiB ASR)
./scripts/setup-models.sh --qwen35-4b --whisper-turbo

# Max Quality EN+DA (~5.4 GiB Flow)
./scripts/setup-models.sh --qwen35-9b --whisper-turbo
```
