# Flow Cleanup LLM Engine & Benchmarks

Paratype runs its post-ASR Flow cleanup LLM **in-process on Vulkan0** (`core/bonsai`) with a 2-slot prefix KV/SSM cache, zero external server dependencies, and deterministic safety guardrails (`crates/paratype-inject`).

## Architecture & Pipeline Upgrades

- **Multi-architecture GGML loader (`core/bonsai`):** Supports `qwen35` (2B/4B/9B, including grouped DeltaNet `H_qk != H_v` and optional `nextn_predict_layers` subtraction), `qwen3`, `qwen2`, and `llama` architectures across 1-bit (`Q1_0`), 2-bit ternary (`Q2_0`), and 4-bit K-quant (`Q4_K_M`) weights.
- **Greedy sampler correctness:** Disables the repetition penalty when `temperature <= 0.0` so valid repeated words in dictated speech (e.g., Danish prepositions or `"what your country can do for you, ask what you can do for your country"`) are never suppressed.
- **Danish-routed Edit-Only prompt + 2-slot prefix cache:** `detect_utterance_language()` routes Danish utterances to a 100% Danish Edit-Only system prompt and Danish few-shot turns, while the 2-slot LRU state cache keeps both EN and DA prefixes hot in VRAM concurrently.
- **Deterministic guardrails (`verify_llm_output`):** Blocks `language_flip` (e.g., Danish translated into unrelated English), `word_overlap_collapse`, `topic_divergence`, `continuation_bloat`, `repetition_loop`, and assistant wrappers/refusals, failing open to raw aliased ASR.
- **In-app discovery:** Settings -> **Models** auto-discovers Flow `.gguf` files in `~/.cache/paratype/models/` and reloads `FlowEngine` asynchronously.

## 9-Model Vulkan0 Shootout (RTX 4060 Ti, 18-Case Golden Suite)

Reproduce with `python3 scripts/eval-flow.py --model <path.gguf>` against `tests/flow_golden.json` (18 cases total, including 6 Danish/code-switched cases).

| Model | Arch | Size (MiB) | Load ms | Avg Prefill | Avg Decode | Avg Total | Overall | Danish | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `munin-qwen3.5-9B.Q4_K_M.gguf` | `qwen35` (9B) | `5512.3` | `4107` | `107.1ms` | `284.3ms` | `391.4ms` | **18/18 (100%)** | **6/6** | Best overall & Nordic/Danish |
| `Bonsai-8B-Q1_0.gguf` | `qwen3` (8B 1-bit) | `1105.0` | `585` | `75.2ms` | `128.3ms` | `203.5ms` | **17/18 (94%)** | 5/6 | Best ultra-low-bit Pareto winner |
| `Qwen3.5-4B-Q4_K_M.gguf` | `qwen35` (4B) | `2614.0` | `1898` | `67.1ms` | `189.5ms` | `256.6ms` | 17/18 (94%) | **6/6** | 1 hallucinated unphonetic hint |
| `Qwen3.5-2B-Q4_K_M.gguf` | `qwen35` (2B) | `1221.5` | `1113` | `39.0ms` | `100.1ms` | `139.1ms` | 16/18 (89%) | 5/6 | Clean 4-bit 2B baseline |
| `Ternary-Bonsai-2-2B-Q2_0.gguf` | `qwen35` (2B ternary) | `521.4` | `575` | `26.2ms` | `77.7ms` | `103.8ms` | 15/18 (83%) | 4/6 | Ultra-lightweight (`521 MiB`) |
| `Bonsai-4B-Q1_0.gguf` | `qwen3` (4B 1-bit) | `545.8` | `416` | `64.5ms` | `152.6ms` | `217.1ms` | 14/18 (78%) | 4/6 | 2 guardrail rejects |
| `EuroLLM-1.7B-Instruct.Q4_K_M.gguf` | `llama` (1.7B) | `996.7` | `950` | `56.5ms` | `213.9ms` | `270.5ms` | 5/18 (28%) | 1/6 | Weak `<asr>`/`<hints>` adherence + SPM quirks |
| `Ternary-Bonsai-2-4B-Q2_0.gguf` | `qwen35` (4B ternary) | `1156.0` | `672` | `54.6ms` | `1371.9ms` | `1426.5ms` | 8/18 (44%) | 3/6 | Prism `gdn_v_grouped` Hadamard unsupported |
| `Ternary-Bonsai-4B-Q2_0.gguf` | `qwen3` (4B ternary) | `1025.2` | `ERR` | - | - | - | `ERR` | - | Upstream `gguf_init_from_reader` tensor offset mismatch |

## Recommended Profiles

- **Default quality & Danish (`5.4 GiB`):** `./scripts/setup-models.sh --munin-9b` — 100% EN/DA score (`391ms` avg).
- **Compact 1-bit (`1.1 GiB`):** `./scripts/setup-models.sh --bonsai-8b-q1` — 94% score (`203ms` avg, native `Q1_0` on Vulkan0).
- **Ultra-light (`521 MiB`):** `./scripts/setup-models.sh --bonsai` — 83% score (`104ms` avg).
