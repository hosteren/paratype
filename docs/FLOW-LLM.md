# Flow Cleanup LLM Engine & Benchmarks

Paratype runs its post-ASR Flow cleanup LLM **in-process on Vulkan0** (`core/bonsai`) with FP16 KV caching, a 4-slot LRU prefix KV/SSM cache, zero external server dependencies, and deterministic safety guardrails (`crates/paratype-inject`).

## Architecture & Pipeline

- **Multi-architecture GGML loader (`core/bonsai`):** Supports `qwen35` (2B/4B/9B, including PrismML `gdn_v_grouped` DeltaNet permutation and `nextn_predict_layers`), `qwen3`, `qwen2`, and `llama` across `Q1_0`, `Q2_0`, and `Q4_K_M` weights.
- **Correct pretokenizer & sampler (`bonsai_tokenizer.cpp`, `bonsai_infer.cpp`):** Preserves multi-digit integers cleanly and disables repetition penalty when `temperature <= 0.0` so valid repeated words in dictated speech are never dropped.
- **FP16 KV cache + 4-slot LRU prefix cache (`bonsai_infer.cpp`):** Halves full-attention KV memory and keeps EN Clean, DA Clean, Code, and Concise prefixes warm concurrently.
- **One prompt file (`prompts/default.toml`):** every mode, in English and Danish. Change them in Settings -> **Prompts**; only what you change is saved, in `~/.config/paratype/prompts.toml`.
- **Danish-routed `routed_3shot` prompts + dedicated `Concise` pack (`crates/paratype-inject`):** `detect_utterance_language()` routes Danish text to Danish Edit-Only instructions and few-shot turns; `CleanupMode::Concise` carries dedicated compression examples.
- **Dynamic token cap + fast-path bypass (`crates/paratype-app`):** Bounds Flow output to `(raw_words * 3 + 24).clamp(24, 256)` and skips clean 1–4 word bursts with zero fillers or `<hints>` in `0.0 ms`.
- **Deterministic guardrails (`verify_llm_output`):** Blocks `language_flip`, `question_answered`, `word_overlap_collapse` (skipped in `Code` mode), `topic_divergence`, `continuation_bloat`, `repetition_loop`, and assistant wrappers/refusals, failing open to raw aliased ASR.
- **Speculative decoding plumbing (default `off`):** `flow.speculative` / `PARATYPE_FLOW_SPECULATIVE=off|warm` and `flow.draft_model` fail closed to non-speculative decoding when unset, missing, or mismatched on tokenizer IDs; C++ draft sampling stays gated pending local GGUF weights (see [`docs/reports/2026-12-27-spec-probe.md`](reports/2026-12-27-spec-probe.md)).
- **In-app discovery:** Settings -> **Cleanup** lists Flow `.gguf` files in `~/.cache/paratype/models/` and reloads `FlowEngine` asynchronously.

## Which model?

| Model | Wrong words, messy speech | Graphics memory | |
|---|---:|---:|---|
| none | 27.1% | - | |
| **`Qwen3.5-4B-Q4_K_M`** | 7.1% | 3.2 GiB | recommended |
| `Qwen3.5-9B-Q4_K_M` | 5.2% | 5.9 GiB | most accurate |
| `Ternary-Bonsai-2-9B-Q2_0` | 9.8% | 3.0 GiB | smaller download |

Seven models with three prompts each, and what to be careful about:
[BENCHMARKS.md](BENCHMARKS.md#cleanup-models-and-prompts).

## Install Profiles

```bash
# Balanced (~2.6 GiB Flow + ~547 MiB ASR)
./scripts/setup-models.sh --qwen35-4b --whisper-turbo

# Max Quality EN+DA (~5.4 GiB Flow)
./scripts/setup-models.sh --qwen35-9b --whisper-turbo
```
