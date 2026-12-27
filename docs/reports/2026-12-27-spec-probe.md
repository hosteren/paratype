# Flow Speculative Decoding — Phase 1 Offline Timing & Acceptance Probe

- **Date:** 2026-12-27
- **Script:** `bench/spec_probe.py` (cases SHA `bfcc1e89844b5ee5`)
- **Dataset:** 474 cleanup cases across 21 model/prompt files in `bench/results/` + `bench/speed.json` + `prompts/default.toml`.

## Pre-Registered Go / No-Go Gate

- **Thresholds:** acceptance `>= 0.60` AND decode share of latency `>= 50%`.
- **`Qwen3.5-4B-Q4_K_M` estimated decode share (warm OLS):** `85.9%`
- **`Qwen3.5-4B-Q4_K_M` copy-rate upper bound (all 473 non-empty cases):** `0.966`
- **`Ternary-Bonsai-2-2B-Q2_0` -> `Qwen3.5-4B-Q4_K_M` order-preserving agreement:** `0.885`
- **Verdict:** **PASS ON OFFLINE PROXY — live C++ draft implementation and 0.5B GGUF weight benchmark remain GATED until weights exist locally**

> **Local Hardware / Weight Gate:** No Flow GGUF weights (target or 0.5B draft) exist on this machine. All timings below come from the repo's published RTX 4060 Ti `bench/results/` and `bench/speed.json` artifacts; exact live prefill-vs-decode kernel timings and true 0.5B draft acceptance require GGUF weights on a Vulkan0 host.

## 1. Cached Prefix Footprint (`prompts/default.toml`)

Paratype keeps 4 LRU prefix KV/SSM slots warm concurrently (`core/bonsai/bonsai_infer.cpp`). Note that `prompts/default.toml` currently defines **5** sections (including `concise-da`), so using all 5 causes LRU eviction churn across the 4 slots.

| Section | Examples | System chars | Example chars | Total chars | Est. tokens |
|---|---:|---:|---:|---:|---:|
| `clean` | 7 | 1007 | 709 | 1716 | ~452 |
| `clean-da` | 4 | 938 | 395 | 1333 | ~351 |
| `concise` | 3 | 347 | 356 | 703 | ~185 |
| `concise-da` | 3 | 316 | 357 | 673 | ~178 |
| `code` | 3 | 361 | 222 | 583 | ~154 |

## 2. Prefill vs Decode Latency Decomposition (`default` prompt)

OLS fit on warm cases (excluding case #0 cold shader-compile/prefix-prefill outlier and empty inputs): `latency_ms ≈ intercept + slope * est_output_tokens`. `speed.json` columns show the published quiet-machine RTX 4060 Ti numbers.

| Model | Cold #0 (ms) | Warm p50 / p95 (ms) | `speed.json` p50 / p95 | VRAM (MiB) | Intercept (ms) | Slope (ms/tok) | Est. tok/s | R² | Decode share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ternary-Bonsai-2-2B-Q2_0` | 192.2 | 205.9 / 381.2 | 221 / 426 ms | 838 | 23.9 | 6.54 | 152.8 | 0.50 | 89.1% |
| `Ternary-Bonsai-2-4B-Q2_0` | 364.8 | 335.9 / 619.2 | 366 / 683 ms | 1793 | 47.4 | 10.48 | 95.4 | 0.59 | 86.9% |
| `Bonsai-8B-Q1_0` | 1081.0 | 346.5 / 663.0 | 438 / 848 ms | 2399 | 37.2 | 11.33 | 88.2 | 0.57 | 90.1% |
| `Ternary-Bonsai-2-9B-Q2_0` | 652.1 | 493.5 / 827.4 | 501 / 868 ms | 3091 | 82.4 | 14.89 | 67.1 | 0.64 | 84.0% |
| `Qwen3.5-4B-Q4_K_M` | 2448.4 | 469.7 / 798.0 | 514 / 871 ms | 3259 | 69.3 | 14.53 | 68.8 | 0.65 | 85.9% |
| `munin-qwen3.5-9B.Q4_K_M` | 733.5 | 715.6 / 1322.6 | 752 / 1412 ms | 6161 | 92.8 | 23.57 | 42.4 | 0.54 | 87.7% |
| `Qwen3.5-9B-Q4_K_M` | 7332.6 | 759.0 / 1475.6 | 769 / 1493 ms | 6064 | 113.3 | 24.69 | 40.5 | 0.48 | 86.3% |

## 3. Offline Acceptance-Rate Proxies (All 3 Prompt Variants)

Draft proxy model: **`Ternary-Bonsai-2-2B-Q2_0`** (838 MiB VRAM, 521 MiB file — smallest model already measured in `bench/results/`). A generic 0.5B draft will typically agree **less** than 2B-Q2_0 unless task-tuned on dictated cleanup pairs (TAPS, arXiv:2603.27027).

| Target | Prompt | Cases | Input Copy Upper | 2B Seq Agree | 2B Exact Match | 2B Prefix Match | Copy (`instr`/`messy`/`real`) |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen3.5-4B-Q4_K_M` | `default` | 473 | 0.966 | 0.885 | 0.319 | 0.486 | 0.94 / 0.97 / 0.97 |
| `Qwen3.5-4B-Q4_K_M` | `minimal` | 473 | 0.938 | 0.827 | 0.156 | 0.337 | 0.92 / 0.95 / 0.93 |
| `Qwen3.5-4B-Q4_K_M` | `previous` | 473 | 0.956 | 0.876 | 0.249 | 0.426 | 0.94 / 0.97 / 0.95 |
| `Qwen3.5-9B-Q4_K_M` | `default` | 473 | 0.967 | 0.885 | 0.300 | 0.464 | 0.95 / 0.98 / 0.96 |
| `Qwen3.5-9B-Q4_K_M` | `minimal` | 473 | 0.943 | 0.831 | 0.163 | 0.355 | 0.91 / 0.97 / 0.93 |
| `Qwen3.5-9B-Q4_K_M` | `previous` | 473 | 0.959 | 0.885 | 0.252 | 0.440 | 0.94 / 0.98 / 0.95 |

## 4. VRAM Budget & 6 GB / 16 GB Card Fit

| Target model | Target VRAM | Hypothetical 0.5B draft (+FP16 KV) | Combined | 6 GiB card | 16 GiB RTX 4060 Ti |
|---|---:|---:|---:|---|---|
| `Qwen3.5-4B-Q4_K_M` | 3259 MiB | ~450-650 MiB | ~3.7-3.9 GiB | Tight/Fits | Fits |
| `Qwen3.5-9B-Q4_K_M` | 6064 MiB | ~450-650 MiB | ~6.5-6.7 GiB | Does NOT fit | Fits |
| `Ternary-Bonsai-2-2B-Q2_0` | 838 MiB | n/a (already small) | - | Fits | Fits |

## 5. Key Findings & Next Steps

1. **Decode dominates latency on warm cached prefixes** — check the OLS table above for `decode_share` and `R²`; any fixed dispatch/suffix-prefill overhead (`intercept`) sets the hard floor speculation cannot shrink.
2. **Copy-rate upper bound is high** on dictated speech (especially `real` transcripts), which explains why a *task-aware* drafter (or prompt-lookup / n-gram copy drafter from `<asr>` input!) may beat a generic 0.5B LLM.
3. **Runtime status:** `flow.draft_model` and `flow.speculative` config plumbing are added **default-OFF** (`off`). `core/bonsai/bonsai_infer.cpp` is NOT modified until GGUF target + draft weights are available locally and measured on `Vulkan0`.

## Reproducibility

```bash
python3 bench/spec_probe.py --report docs/reports/2026-12-27-spec-probe.md
```
