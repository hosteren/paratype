# Paratype benchmarks

**Testbench:** NVIDIA GeForce RTX 4060 Ti (16 GB VRAM) on CachyOS/Wayland via GGML `Vulkan0` (FP16 KV cache, 4-slot LRU Flow prefix cache, Parakeet Forced CPU when tested via GGML Vulkan workaround).

Two parts: [speech models](#held-out-results-start-here) and [cleanup](#cleanup-models-and-prompts). Expect worse on your own speech.

---

## Held-out results (start here)

1,577 clips from the FLEURS `test` split (930 recordings in Danish, 647 in
English) that no recipe or setting was chosen on. Scored with `paratype score`:
the shipped Rust engine, shipped defaults, no vocabulary and no cleanup.
TinyASR is not in the app; `scripts/bench-tinyasr.py` ran it with the same scoring rules.
Cohere Nano is not in the app either; it ran in transcribe.cpp.
December 2026, RTX 4060 Ti. Word error rate, lower is better.

| Model | All | Danish | English |
|---|---:|---:|---:|
| Edda-turbo merge, `dare_ties` 60/15 | 7.67 | 8.55 | 6.43 |
| Edda-turbo merge, `dare_ties` 60/25 (the recipe in [MERGING.md](MERGING.md)) | 7.93 | 8.21 | 7.55 |
| `ggml-large-v3-turbo-q5_0` | 10.51 | 14.37 | 5.15 |
| `parakeet-tdt-0.6b-v3-Q8_0` (CPU, the default download) | 13.30 | 18.64 | 5.87 |
| TinyASR, two packs, language detected (CPU, tested only, [report](reports/2026-12-30-tinyasr-benchmark.md)) | 13.70 | 17.55 | 8.36 |
| Pianissimo-da Q8 (CPU, Danish only, [report](reports/2026-12-30-pianissimo-and-nano-screening.md)) | - | 7.54 | - |
| Cohere Nano Q8 (tested only, no Danish, [report](reports/2026-12-30-pianissimo-and-nano-screening.md)) | - | - | 4.74 |
| `ggml-edda-v0.2-q5_0` (Danish only) | 29.27 | 7.51 | 59.52 |

No merge passes the [factory's gate](FACTORY.md): all of them give up more
than 1 point of English against plain large-v3-turbo.

The [older tuning results](#older-tuning-results) are from 40 clips and read better than this.

---

## Cleanup: models and prompts

![Wrong words after cleanup, by model and prompt](img/cleanup-benchmark.svg)

<!-- cleanup results: written by scripts/bench-cleanup.py report -->
| Model | Prompt | Instructions kept | Wrong words, messy speech | Danish / English | Take-backs solved | Wrong words, real transcripts |
|---|---|---:|---:|---:|---:|---:|
| No cleanup | - | 39% | 27.1% (25.3-29.1) | 25.8 / 28.4 | 0% | 13.9% (12.1-15.7) |
| Qwen3.5-9B-Q4_K_M | Paratype's prompt | 95% | **5.2% (4.2-6.3)** | 6.0 / 4.4 | 72% | 12.3% (10.6-14.0) |
| Qwen3.5-4B-Q4_K_M | Paratype's prompt | 95% | 7.1% (5.9-8.5) | 8.2 / 6.0 | 58% | 12.9% (11.2-14.6) |
| Ternary-Bonsai-2-9B-Q2_0 | Paratype's prompt | 86% | 9.8% (8.2-11.8) | 12.7 / 7.0 | 37% | 13.9% (12.1-15.7) |
| munin-qwen3.5-9B.Q4_K_M | Paratype's prompt | 84% | 14.4% (12.0-17.0) | 13.5 / 15.3 | 59% | 15.7% (13.5-18.0) |
| Ternary-Bonsai-2-4B-Q2_0 | Paratype's prompt | 72% | 15.0% (13.2-16.6) | 16.5 / 13.5 | 18% | 13.8% (12.1-15.6) |
| Bonsai-8B-Q1_0 | Paratype's prompt | 58% | 20.2% (18.2-22.2) | 26.0 / 14.6 | 17% | 14.0% (12.2-15.9) |
| Ternary-Bonsai-2-2B-Q2_0 | Paratype's prompt | 55% | 24.3% (21.7-27.0) | 29.9 / 18.8 | 8% | 14.7% (12.8-16.7) |
| Qwen3.5-9B-Q4_K_M | Previous prompt | 93% | **6.8% (5.6-8.0)** | 7.0 / 6.6 | 67% | 11.5% (10.0-13.1) |
| Qwen3.5-4B-Q4_K_M | Previous prompt | 86% | 9.4% (8.0-11.0) | 9.5 / 9.2 | 46% | 12.8% (11.2-14.6) |
| Ternary-Bonsai-2-9B-Q2_0 | Previous prompt | 84% | 11.0% (9.6-12.4) | 12.7 / 9.4 | 35% | 13.8% (12.0-15.6) |
| munin-qwen3.5-9B.Q4_K_M | Previous prompt | 81% | 13.9% (11.6-16.4) | 10.6 / 17.1 | 63% | 15.4% (13.2-17.7) |
| Ternary-Bonsai-2-4B-Q2_0 | Previous prompt | 62% | 19.5% (17.2-21.9) | 21.3 / 17.7 | 15% | 15.0% (12.7-17.5) |
| Bonsai-8B-Q1_0 | Previous prompt | 55% | 21.6% (19.4-24.0) | 27.3 / 16.1 | 18% | 14.1% (12.3-16.0) |
| Ternary-Bonsai-2-2B-Q2_0 | Previous prompt | 58% | 24.6% (22.0-27.4) | 30.2 / 19.3 | 11% | 14.2% (12.4-16.1) |
| Qwen3.5-9B-Q4_K_M | One sentence | 78% | **7.9% (6.5-9.2)** | 9.1 / 6.7 | 71% | 13.1% (11.0-15.5) |
| munin-qwen3.5-9B.Q4_K_M | One sentence | 76% | 11.2% (9.6-13.1) | 13.1 / 9.4 | 57% | 11.8% (10.2-13.5) |
| Qwen3.5-4B-Q4_K_M | One sentence | 65% | 11.3% (9.7-13.0) | 13.2 / 9.4 | 59% | 13.8% (12.0-15.6) |
| Ternary-Bonsai-2-9B-Q2_0 | One sentence | 59% | 18.9% (16.6-21.4) | 25.6 / 12.4 | 36% | 14.6% (12.4-16.8) |
| Ternary-Bonsai-2-4B-Q2_0 | One sentence | 57% | 21.0% (18.6-24.1) | 28.5 / 13.9 | 28% | 18.3% (15.4-21.6) |
| Bonsai-8B-Q1_0 | One sentence | 54% | 22.1% (19.9-24.6) | 28.5 / 16.0 | 21% | 15.0% (13.0-17.2) |
| Ternary-Bonsai-2-2B-Q2_0 | One sentence | 51% | 24.1% (21.6-26.9) | 31.3 / 17.2 | 12% | 17.0% (14.5-19.8) |
<!-- end of cleanup results -->

**In short**

- **`Qwen3.5-4B` is the recommendation:** 27% wrong words become 7%, with 3.2 GiB of graphics memory.
- **`Qwen3.5-9B` is the most accurate** (5%), for almost twice the memory and about a quarter of a second more per sentence.
- **`Ternary-Bonsai-2-9B`** is as fast and as small as Qwen 4B but makes more mistakes (10%).
- **Paratype's prompt beats the other two** on both Qwen models. `munin` does better with one sentence.
- **No model solves every take-back.** The best gets 72% of them right in this test.
- **On ordinary speech cleanup changes little.** The ranges overlap with doing nothing.

**What was tested.** Every model got the same 474 cases, the same three prompts and the
same code: `paratype clean` runs the app's own prompts, engine and safety checks. Answers
are the model's most likely words (no randomness). Ranges are 95% bootstrap ranges.

- **Instructions kept** (74 cases, typed by hand): dictated questions stay questions, the
  last version of a take-back wins, code and names survive, and so on.
- **Messy speech** (200 cases): sentences from the public
  [FLEURS](https://huggingface.co/datasets/google/fleurs) test set with fillers, repeats and
  take-backs added by `scripts/build-cleanup-cases.py`. Counts words that differ from the
  original sentence. "Take-backs solved": the withdrawn word is gone and the right one is there.
- **Real transcripts** (200 cases): other FLEURS recordings as Paratype's default speech
  model heard them. Shows whether cleanup repairs or harms ordinary speech.

**What to be careful about.** The author of Paratype's prompt also wrote the instruction
cases, and improved the prompt while looking at the Qwen models; that is why each model
also gets the previous prompt and a one-sentence prompt, and why the other two sets come
from public sentences. The mess is made by a script, not by people hesitating. Paratype's
engine was not compared with another one, so a weak result could also be the engine's
fault. Speed is measured separately, below.

**Speed and memory.** Measured alone on a quiet RTX 4060 Ti (Vulkan), on every fifth messy
sentence with Paratype's prompt. Short dictations are faster.

<!-- cleanup speed: written by scripts/bench-cleanup.py report -->
| Model | Typical | Slowest 5% | Graphics memory | Download |
|---|---:|---:|---:|---:|
| Qwen3.5-9B-Q4_K_M | 769 ms | 1493 ms | 5.9 GiB | 5.3 GiB |
| Qwen3.5-4B-Q4_K_M | 514 ms | 871 ms | 3.2 GiB | 2.6 GiB |
| Ternary-Bonsai-2-9B-Q2_0 | 501 ms | 868 ms | 3.0 GiB | 2.4 GiB |
| munin-qwen3.5-9B.Q4_K_M | 752 ms | 1412 ms | 6.0 GiB | 5.4 GiB |
| Ternary-Bonsai-2-4B-Q2_0 | 366 ms | 683 ms | 1.8 GiB | 1.1 GiB |
| Bonsai-8B-Q1_0 | 438 ms | 848 ms | 2.3 GiB | 1.1 GiB |
| Ternary-Bonsai-2-2B-Q2_0 | 221 ms | 426 ms | 0.8 GiB | 0.5 GiB |
<!-- end of cleanup speed -->

**Crashes.** One in 64 starts of the contest: `Ternary-Bonsai-2-9B` stopped inside the
NVIDIA shader compiler (driver 620.85.02) and was run again. It did not happen in nine
attempts to repeat it. See [`crashes.log`](../bench/results/crashes.log).

Every answer is in [`bench/results/`](../bench/results), the cases are in
[`bench/cleanup/`](../bench/cleanup). To test another model or your own prompt:

```bash
python3 scripts/bench-cleanup.py run --model my-model.gguf --prompts my-prompts.toml
python3 scripts/bench-cleanup.py report
```

### Optional round-trip verifier (`flow_verify`, default `off`)

Offline fault-injection evaluation across all 474 cases × 21 model/prompt result
files (9,601 accepted outputs; full tables in
[`docs/reports/2026-12-27-verify-bench.md`](reports/2026-12-27-verify-bench.md)):

| Verifier | Unmodified trigger rate | `drop_content_word` | `swap_name` | `insert_filler` | `drop_self_correction` | Runtime default |
|---|---:|---:|---:|---:|---:|---|
| `token_diff` (`flow_verify = "diff"`) | 12.6% (1207/9601) | 78.7% | 92.9% | 100.0% | 23.6% | `off` (gated on sign-off) |
| `restt_align` (phonetic proxy) | 28.2% (2704/9601) | 84.7% | 99.8% | 100.0% | 51.0% | `off` |
| `logprob_proxy` (offline proxy) | 10.5% (1011/9601) | 14.7% | 11.1% | 100.0% | 15.0% | proxy only |

Live per-dictation verifier latency overhead and fallback rate on real
hardware are **not yet measured** (no GGUF weights locally); `flow_verify`
stays **`off`** by default until live latency is measured and signed off.
Even if enabled later, `diff` should never be defaulted on for `Concise` mode
where compression is the goal.

#### What this guardrail cannot catch

- **Homophone / near-homophone name swaps without a hint** (`Bowlin` ↔ `Ballen`): phonetic and Levenshtein tolerances intentionally allow close spellings so valid ASR corrections survive.
- **Wrong polarity on short function words** (`is` ↔ `isn't`, `no` ↔ `now`, dropped `not`): stopwords are excluded so natural filler/contraction edits are not blocked.
- **Kept wrong half of a self-correction when both halves appear in `raw`**: a raw-vs-cleaned token comparison sees neither a novel word nor a missing non-cue word.
- **Multi-word self-corrections withdrawing 2+ content words**: a tight drop budget trades higher triggers on messy restarts for stronger omission recall.
- **Subtle punctuation or clause reordering** that flips meaning without changing word sets.

```bash
python3 bench/verify_bench.py --report docs/reports/2026-12-27-verify-bench.md
```

---

# Older tuning results

These were measured with earlier prompts, engine versions and scripts (in the git history),
on small sets that were also used for tuning. Kept for the speech models; for cleanup, use the table above.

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
