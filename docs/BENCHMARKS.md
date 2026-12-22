# Paratype Benchmarks (Zero-Leakage Flow v2 & Real-Speech E2E)

**Testbench:** NVIDIA GeForce RTX 4060 Ti (16 GB VRAM) on CachyOS/Wayland via GGML `Vulkan0` (FP16 KV cache, 4-slot LRU Flow prefix cache, Parakeet Forced CPU when tested via GGML Vulkan workaround).

**Read these numbers as tuning-set results.** The merge weights, decoding settings and model ranking were chosen on the same clips they are reported on, so expect worse on your own speech. The scripts re-implement the prompts and guardrails in Python; equivalence with the shipped Rust code has not been verified.

---

## Held-out results (start here)

1,577 clips from the FLEURS `test` split (930 recordings in Danish, 647 in
English) that no recipe or setting was chosen on. Scored with `paratype score`:
the shipped Rust engine, shipped defaults, no vocabulary and no cleanup.
December 2026, RTX 4060 Ti. Word error rate, lower is better.

| Model | All | Danish | English |
|---|---:|---:|---:|
| Edda-turbo merge, `dare_ties` 60/15 | 7.67 | 8.55 | 6.43 |
| Edda-turbo merge, `dare_ties` 60/25 (the recipe in [MERGING.md](MERGING.md)) | 7.93 | 8.21 | 7.55 |
| `ggml-large-v3-turbo-q5_0` | 10.51 | 14.37 | 5.15 |
| `parakeet-tdt-0.6b-v3-Q8_0` (CPU, the default download) | 13.30 | 18.64 | 5.87 |
| `ggml-edda-v0.2-q5_0` (Danish only) | 29.27 | 7.51 | 59.52 |

No merge passes the [factory's gate](FACTORY.md): all of them give up more
than 1 point of English against plain large-v3-turbo.

Everything below is from 40 clips used for tuning, and reads better than this.

---

## Cleanup prompt, December 2026

The Clean prompt now says first that the text is not addressed to the model, and shows dictated
requests staying requests. It lives in [`prompts/clean.json`](../prompts/clean.json), which the
app and this benchmark both read. Passed cases, with guardrails and `--dynamic-cap`:

| Model | v2 before | v2 now | v3 before | v3 now | p50 (v2) | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-Q4_K_M` | 36/40 | **38/40** | 28/34 | **32/34** | 251 ms | 3.3 GiB |
| `Qwen3.5-9B-Q4_K_M` | 37/40 | **38/40** | 30/34 | **32/34** | 427 ms | 6.0 GiB |

`Bonsai-8B-Q1_0` stayed at 20/40 on v2 and answered dictated questions with the old prompt
("hvad er hovedstaden i norge" became "Hovedstaden i Norge er Oslo."). Do not use it for cleanup.

v3 (`tests/flow_benchmark_v3.json`) covers dictated requests, take-backs, words that only look
like filler, and mixed Danish and English. The same author wrote its cases and the prompt, though
the cases came first and the prompt was not changed after scoring. Both sets are small and typed,
not spoken: expect worse on real speech.

---

## 1. Benchmark Architecture & Methodology

Two complementary benchmarks eliminate prompt-to-test leakage and synthetic bias:

1. **Zero-Leakage Flow v2 (`tests/flow_benchmark_v2.json` via `scripts/bench-flow-v2.py`):**
   - **40 unseen cases** across 8 categories (5 each): `da_clean`, `da_self_correction`, `da_en_codeswitch`, `en_clean_and_long`, `nbest_and_hints`, `code_mode`, `concise_mode`, and `adversarial_and_short`.
   - Zero string overlap with any few-shot examples in `crates/paratype-inject/src/lib.rs`.
   - Tracks Strict Pass `/40`, Danish `/15`, DA Self-Correction `/5`, Code `/5`, Concise `/5`, Normalized WER%, Punctuated CER%, warm p50/p95 ms, decode tok/s, GPU VRAM delta (`nvidia-smi`), and guardrail rejects.

2. **Real-Speech End-to-End E2E (`scripts/bench-e2e.py`):**
   - **40 real multi-speaker clips** (`google/fleurs` dev split: 20 unique `da_dk` + 20 unique `en_us` utterances) evaluated end-to-end (`Audio -> ASR -> Aliases + Hints -> Flow -> Guardrails`).
   - Measures Raw ASR WER/CER vs Post-Flow WER/CER, net `ΔWER%`, ASR p50/p95 ms, RTF, Flow p50 ms, E2E p50/p95 ms, co-resident VRAM delta, and guardrail rejects.

---

## 2. Pipeline Fixes Driven by Zero-Leakage Evaluation

Running `bench-flow-v2.py` and `bench-e2e.py` exposed several silent bugs fixed on `main`:

- **Bonsai tokenizer digit-drop bug (`core/bonsai/bonsai_tokenizer.cpp:98`):** `pretokenize()` pushed `substr(start, 1)` instead of `substr(start, i - start)` for space-preceded ASCII digits, dropping digits on every Qwen3.5 run (e.g. `"17 times 24"` became `"7 times 4"`).
- **Dedicated `Concise` prompt pack (`crates/paratype-inject/src/lib.rs`):** Separated `CleanupMode::Concise` from `CleanupMode::Clean` with dedicated shortening rules and examples (`Concise` jumped `2/5 -> 5/5` on `Qwen3.5-9B`).
- **Guardrail false negatives/positives (`crates/paratype-inject/src/guardrails.rs`):** Added `question_answered` detection, skipped `word_overlap_collapse` in `Code` mode, and added Danish refusal prefixes.
- **FP16 KV cache + 4-slot LRU prefix cache (`core/bonsai/bonsai_infer.cpp`):** Halved full-attention KV cache VRAM (`GGML_TYPE_F16`) and expanded the prompt-prefix cache to 4 slots (EN Clean, DA Clean, Code, Concise).
- **PrismML `gdn_v_grouped` head permutation (`core/bonsai/bonsai_infer.cpp`):** Added tiled-to-grouped permutation before `hadamard_fwd` for `Ternary-Bonsai-2-4B` / `9B`.
- **Dynamic Flow `max_tokens` cap (`crates/paratype-app/src/main.rs`):** Bounded generation to `(raw_words * 3 + 24).clamp(24, 256)`.
- **Whisper decoding defaults (`core/src/paratype_core.cpp`):** Switched default decoding to `beam_size = 1` (greedy `best_of = 1`) with `temperature_inc = 0.0f` (`PARATYPE_WHISPER_*` env vars override).

---

## 3. Sweep A + Light-Decoder Whisper Merge (40 Real FLEURS Clips)

Sweeps all candidate ASR models and light-decoder `dare_ties` merges (`ggml-large-v3-turbo` base + `ggml-edda-v0.2-f16` finetune, `density=0.60`, quantized `q5_0`):

| ASR Model | Config (`beam`, `temp_inc`, `lang`) | ALL Raw WER | Danish WER | English WER | CER | ASR p50 | ASR p95 | RTF | VRAM Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`edda-turbo-med-q5_0.bin`** (`enc=0.60 / dec=0.25`) | `beam=1, ti=0.0, auto` | **7.05%** | **5.96%** | 8.04% | 4.63% | **265.7 ms** | **325.3 ms** | 0.0261x | 896 MiB |
| `edda-turbo-med-q5_0.bin` (`enc=0.60 / dec=0.25`) | `beam=5, ti=0.2, auto` | 7.05% | 6.22% | 7.80% | 4.31% | 316.9 ms | 379.9 ms | 0.0305x | 925 MiB |
| `edda-turbo-light-q5_0.bin` (`enc=0.50 / dec=0.18`) | `beam=1, ti=0.0, auto` | 7.17% | 6.74% | 7.57% | 4.49% | **254.5 ms** | **300.8 ms** | 0.0250x | 910 MiB |
| `edda-turbo-light-q5_0.bin` (`enc=0.50 / dec=0.18`) | `beam=5, ti=0.2, auto` | 7.17% | 6.74% | 7.57% | 4.49% | 295.1 ms | 366.5 ms | 0.0291x | 898 MiB |
| `ggml-large-v3-turbo-q5_0.bin` | `beam=5, ti=0.2, auto` | 8.53% | 10.88% | **6.38%** | 4.45% | 301.1 ms | 386.2 ms | 0.03x | 977 MiB |
| `ggml-large-v3-turbo-q5_0.bin` | `beam=1, ti=0.0, auto` | 9.15% | 11.66% | 6.86% | 4.63% | 250.9 ms | 297.0 ms | 0.0247x | 942 MiB |
| Old `edda-turbo` (`enc=0.75 / dec=0.45`) | `beam=1, ti=0.0, auto` | 15.45% | 7.51% | 22.70% | 8.76% | 269.6 ms | 325.2 ms | - | - |
| Old `edda-turbo` (`enc=0.75 / dec=0.45`) | `beam=5, ti=0.2, auto` | 15.57% | 7.25% | 23.17% | - | 306.6 ms | 420.8 ms | - | - |
| `ggml-edda-v0.2-q5_0.bin` | `beam=5, ti=0.2, auto` | 33.00% | **3.89%** | 59.57% | - | 350.5 ms | - | - | - |
| `parakeet-redux-Q8_0.gguf` (CPU, dithered) | default (`auto`) | 9.02% | 11.66% | 6.62% | 5.02% | ~550 ms | - | - | 0 |
| `parakeet-tdt-0.6b-v3-Q8_0.gguf` (CPU, dithered; default) | default (`auto`) | 9.77% | 12.95% | 6.86% | 4.96% | 549.1 ms | 994.6 ms | 0.061x | 0 |
| `ekko-v1-tiny-q5_0.gguf` | default (`lang=da` only) | - | 109.84% | - | - | - | - | - | - |

Parakeet rows were measured after December 2026, when blank transcripts on quiet lead-ins were fixed; before the fix Redux scored 66.25%.

**Key takeaway:** Heavy decoder blending (`dec=0.45`) Danishized English (`22.70%` EN WER). Keeping `decoder_alpha` at `0.18–0.25` with `encoder_alpha=0.50–0.60` recovers most English accuracy while cutting Danish errors against stock `large-v3-turbo`. On the 40 tuning clips that gave 7.05% combined; on the [held-out clips](#held-out-results-start-here) the same model scores 7.93%, with Danish errors 43% lower and English errors higher than stock.

---

## 4. Sweep B (Pre-Fix) & Sweep B2 (Post-Fix) — 9 Flow Models on Zero-Leakage v2

### Sweep B2: Top 3 Finalists (Post-Fix + `--dynamic-cap`, `routed_3shot`)

| Model | Pass /40 | DA /15 | DA-Corr /5 | Code /5 | Concise /5 | Norm WER% | Punct CER% | p50 | p95 | tok/s | VRAM Δ | Rejects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-9B-Q4_K_M.gguf`** | **37/40 (92%)** | **14/15** | **4/5** | **5/5** | **5/5** | **2.07%** | **1.43%** | 426.0 ms | 620.1 ms | 39.2 | 6026 MiB | 2 |
| **`Qwen3.5-4B-Q4_K_M.gguf`** | **36/40 (90%)** | **14/15** | **4/5** | 4/5 | **5/5** | 3.63% | 3.07% | **266.1 ms** | **391.1 ms** | **62.7** | **3216 MiB** | 1 |
| `munin-qwen3.5-9B.Q4_K_M.gguf` | 35/40 (88%) | 13/15 | **4/5** | 3/5 | **5/5** | 4.40% | 3.68% | 436.3 ms | 629.4 ms | 38.8 | 6145 MiB | 4 |

### Sweep B Baseline: Full 9-Model Census (Pre-Tokenizer/Concise Fix, `max_tokens=128`)

| Model | Size | Pass /40 | DA /15 | DA-Corr /5 | Code /5 | Concise /5 | Norm WER% | p50 | tok/s | VRAM Δ | Rejects |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-9B-Q4_K_M.gguf` | 5417 MiB | **32/40 (80%)** | **14/15** | **4/5** | **5/5** | 2/5 | 12.69% | 446.6 ms | 37.5 | 6011 MiB | 2 |
| `munin-qwen3.5-9B.Q4_K_M.gguf` | 5512 MiB | **32/40 (80%)** | 13/15 | **4/5** | 3/5 | 4/5 | 11.66% | 440.8 ms | 37.4 | 6105 MiB | 3 |
| `Qwen3.5-4B-Q4_K_M.gguf` | 2614 MiB | **32/40 (80%)** | **14/15** | **4/5** | 4/5 | 2/5 | 13.21% | 274.0 ms | 62.1 | 3236 MiB | 1 |
| `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2382 MiB | 27/40 (68%) | 13/15 | 3/5 | 2/5 | 1/5 | 16.06% | 301.6 ms | 67.4 | 3518 MiB | 1 |
| `Ternary-Bonsai-2-9B-Q2_0.gguf` | 2438 MiB | 27/40 (68%) | 12/15 | 3/5 | 3/5 | 1/5 | 14.77% | 1971.9 ms | 19.6 | 3002 MiB | 0 |
| `qwen2.5-3b-instruct-q4_k_m.gguf` | 2007 MiB | 23/40 (58%) | 9/15 | 2/5 | 3/5 | 1/5 | 17.88% | 219.0 ms | 89.7 | 2356 MiB | 1 |
| `Ternary-Bonsai-2-4B-Q2_0.gguf` | 1156 MiB | 20/40 (50%) | 8/15 | 2/5 | 1/5 | 0/5 | 22.80% | 180.6 ms | 91.9 | 1714 MiB | 1 |
| `Ternary-Bonsai-2-2B-Q2_0.gguf` | 521 MiB | 18/40 (45%) | 5/15 | 0/5 | 1/5 | 0/5 | 25.65% | 135.1 ms | 153.3 | 829 MiB | 2 |
| `Bonsai-8B-Q1_0.gguf` | 1105 MiB | 15/40 (38%) | 3/15 | 0/5 | 1/5 | 0/5 | 23.58% | 223.9 ms | 109.7 | 2283 MiB | 3 |

**Key takeaway:** Ultra-low-bit `Q1_0` and `Q2_0` weights had heavily overfit the original 18-case suite (`83%–94%`), dropping to `38%–50%` on unseen bilingual instructions and self-corrections. Standard `Q4_K_M` Qwen3.5 (`4B` and `9B`) cleanly dominates both accuracy and robustness. (`Ternary-Bonsai-2-9B` ran slowly because its `prism.hadamard.block_size=4096` falls back outside Vulkan's `[64..512]` FWHT shader sizes.)

---

## 5. Sweep C — Prompt Strategy & Fast-Path Ablation (`--dynamic-cap`)

| Model | Prompt Style / Fast-Path | Pass /40 | DA /15 | DA-Corr /5 | Concise /5 | Norm WER% | p50 | Rejects |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen3.5-4B-Q4_K_M`** | **`routed_3shot`** | **36/40 (90%)** | **14/15** | 4/5 | **5/5** | **3.63%** | 266.1 ms | 1 |
| **`Qwen3.5-4B-Q4_K_M`** | **`routed_3shot` + `fast_path=4`** | **36/40 (90%)** | **14/15** | 4/5 | **5/5** | **3.63%** | 267.5 ms | 1 |
| `Qwen3.5-4B-Q4_K_M` | `en_4shot` | 33/40 (82%) | 11/15 | 5/5 | 5/5 | 3.63% | 254.7 ms | 1 |
| `Qwen3.5-4B-Q4_K_M` | `edit_only_0shot` | 26/40 (65%) | 11/15 | 1/5 | 0/5 | 19.95% | 299.3 ms | 0 |
| **`munin-qwen3.5-9B`** | **`routed_3shot`** | **35/40 (88%)** | **13/15** | 4/5 | **5/5** | 4.40% | 436.3 ms | 4 |
| **`munin-qwen3.5-9B`** | **`routed_3shot` + `fast_path=4`** | **35/40 (88%)** | **13/15** | 4/5 | **5/5** | **4.40%** | 425.2 ms | 4 |
| `munin-qwen3.5-9B` | `en_4shot` | 31/40 (78%) | 9/15 | 4/5 | 5/5 | 9.59% | 434.5 ms | 5 |
| `munin-qwen3.5-9B` | `edit_only_0shot` | 27/40 (68%) | 13/15 | 3/5 | 0/5 | 17.62% | 591.7 ms | 1 |

`routed_3shot` beats both zero-shot (`edit_only_0shot`) and English-only few-shot (`en_4shot`), while `fast_path_max_words=4` achieves identical accuracy and skips short filler-free bursts in `0.0 ms`.

---

## 6. Sweep D — True End-to-End Matrix (40 Real FLEURS Clips, `--dynamic-cap`)

| ASR + Config | Flow LLM | Raw -> Post WER | ΔWER | DA (Raw->Post) | EN (Raw->Post) | CER Δ | ASR p50 | E2E p50 / p95 | VRAM Δ | Rejects |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`edda-turbo-med-q5_0` (`b=1, ti=0.0`)** | **`Qwen3.5-9B-Q4_K_M`** | **7.05% -> 6.18%** | **-0.87%** | **5.96% -> 5.18%** | 8.04% -> 7.09% | -0.33% | 267.4 ms | 1120.5 / 1721.4 ms | 6991 MiB | 0 |
| `edda-turbo-med-q5_0` (`b=1, ti=0.0`) | `Qwen3.5-9B-Q4_K_M` (`fp=4`) | **7.05% -> 6.18%** | **-0.87%** | **5.96% -> 5.18%** | 8.04% -> 7.09% | -0.33% | 269.4 ms | 1121.9 / 1769.5 ms | 6888 MiB | 0 |
| `edda-turbo-light-q5_0` (`b=1, ti=0.0`) | `Qwen3.5-9B-Q4_K_M` | 7.17% -> 6.18% | -0.99% | 6.74% -> 5.18% | 7.57% -> 7.09% | -0.27% | 272.0 ms | 1177.7 / 1802.2 ms | 6851 MiB | 0 |
| `large-v3-turbo-q5_0` (`b=5, ti=0.2`) | `Qwen3.5-9B-Q4_K_M` | 8.53% -> 6.67% | -1.85% | 10.88% -> 7.77% | **6.38% -> 5.67%** | **-0.72%** | 306.2 ms | 1160.9 / 1885.3 ms | 6990 MiB | 0 |
| `edda-turbo-med-q5_0` (`b=1, ti=0.0`) | `Qwen3.5-4B-Q4_K_M` | 7.05% -> 7.17% | +0.12% | 5.96% -> 6.74% | 8.04% -> 7.57% | +0.23% | 271.6 ms | **786.6 / 1265.4 ms** | 4061 MiB | 0 |
| `large-v3-turbo-q5_0` (`b=5, ti=0.2`) | `Qwen3.5-4B-Q4_K_M` | 8.53% -> 7.42% | -1.11% | 10.88% -> 9.07% | 6.38% -> 5.91% | -0.27% | 298.9 ms | 812.7 / 1343.4 ms | **4042 MiB** | 0 |
| `edda-turbo-light-q5_0` (`b=1, ti=0.0`) | `Qwen3.5-4B-Q4_K_M` | 7.17% -> 7.54% | +0.37% | 6.74% -> 7.77% | 7.57% -> 7.33% | +0.51% | 274.4 ms | 795.8 / 1247.2 ms | 4072 MiB | 0 |
| `large-v3-turbo-q5_0` (`b=5, ti=0.2`) | `munin-qwen3.5-9B` | 8.53% -> 14.22% | +5.69% | 10.88% -> 8.81% | 6.38% -> **19.15%** | +6.85% | 314.9 ms | 1070.2 / 1807.1 ms | 7105 MiB | 1 |
| `edda-turbo-med-q5_0` (`b=1, ti=0.0`) | `munin-qwen3.5-9B` | 7.05% -> 16.07% | +9.02% | 5.96% -> 5.70% | 8.04% -> **25.53%** | +9.45% | 269.9 ms | 1006.8 / 1746.8 ms | 6915 MiB | 1 |

**Why `munin-qwen3.5-9B` was retired from the default slot:** Although `munin-9B` scored 88% on synthetic short cases, in real multi-speaker FLEURS dictation it severely degraded English transcripts (`6.38% -> 19.15%` and `8.04% -> 25.53%`), whereas vanilla `Qwen3.5-9B-Q4_K_M` improved **both** Danish and English across every single ASR engine (`-0.87%` to `-1.85%` WER, `0` rejects).

---

## 7. Best combinations on the tuning clips

| Profile | ASR Model & Decoding | Flow LLM & Prompt | E2E WER | Co-resident VRAM |
|---|---|---|---:|---:|
| **#1 Bilingual EN+DA** | `ggml-edda-turbo-en-da-q5_0.bin` (`enc=0.60/dec=0.25`, `beam=1, ti=0.0`) | `Qwen3.5-9B-Q4_K_M.gguf` (`routed_3shot`, `dynamic_cap`, `fast_path=true`) | **6.18%** (`DA 5.18% / EN 7.09%`) | ~6.9 GiB |
| **#2 English-First / 99-Lang** | `ggml-large-v3-turbo-q5_0.bin` (`PARATYPE_WHISPER_BEAM_SIZE=5 PARATYPE_WHISPER_TEMP_INC=0.2`) | `Qwen3.5-9B-Q4_K_M.gguf` (`routed_3shot`, `dynamic_cap`) | **6.67%** (`DA 7.77% / EN 5.67%`) | ~7.0 GiB |
| **#3 Fast / 4 GiB Budget** | `ggml-edda-turbo-en-da-q5_0.bin` or `ggml-large-v3-turbo-q5_0.bin` | `Qwen3.5-4B-Q4_K_M.gguf` | **7.17%–7.42%** (~800 ms E2E) | **~4.0 GiB** |

None of these is the shipped default: out of the box speech recognition is
Parakeet and cleanup is off.

## 8. Reproduce

```bash
# Synthetic zero-leakage Flow v2 (40 cases)
python3 scripts/bench-flow-v2.py --model ~/.cache/paratype/models/Qwen3.5-9B-Q4_K_M.gguf --dynamic-cap

# Real FLEURS 20+20 End-to-End (prepare corpus once on first run if cached)
python3 scripts/bench-e2e.py \
  --asr ~/.cache/paratype/models/ggml-edda-turbo-en-da-q5_0.bin \
  --flow ~/.cache/paratype/models/Qwen3.5-9B-Q4_K_M.gguf \
  --beam-size 1 --temp-inc 0.0 --dynamic-cap
```
