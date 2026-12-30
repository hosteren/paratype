# Factory report: da-en-turbo-r4 merge schedule & quantization Pareto sweep (2026-12-30)

Word error rate (WER) in percent on FLEURS (`da_dk` + `en_us`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`), scored with `paratype score` (release build, Vulkan0 on RTX 4060 Ti, blank `XDG_CONFIG_HOME`).

- **`dev` (tuning split):** 789 clips, 16,262 words (8,018 `da`, 8,244 `en`), 7,982.16 s audio (`da` 4,216.98 s, `en` 3,765.18 s).
- **`test` (held-out split):** 1,577 clips, 34,609 words (20,130 `da`, 14,479 `en`), 16,967.04 s audio (`da` 10,579.14 s, `en` 6,387.90 s).
- **Decision:** Keep the **`c8c6160` three-way recipe (`r3-base-lin30`)** as the #1 merge winner (`dev all 7.35%`) and **`q5_0` (547.45 MiB)** as the default Pareto winner (`test 6.95% / da 7.59% / en 6.06%`, 0 loops on both `dev` and `test`), with **`q4_k` (452.03 MiB)** as the compact 0-loop option (`test 7.07% / da 7.77% / en 6.11%`).

## Parent selection check

We checked Hugging Face for other strictly compatible 32-encoder / 4-decoder `whisper-large-v3-turbo` (`d_model=1280, vocab=51866, mels=128`) Danish/Nordic models. Aside from `thorhojhus/whisper-large-v3-turbo-danish` (already cached and verified), the only other matching checkpoint found was `sam8000/whisper-large-v3-turbo-danish-denmark` (32/4 dims, 10 downloads, trained on FLEURS). To avoid adding another FLEURS-trained low-signal checkpoint, this sweep stays strictly on the proven 3-parent family:

- **`T`**: `ggml-large-v3-turbo.bin` (SHA-256 `1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69`)
- **`E`**: `ggml-edda-v0.2-f16.bin` (SHA-256 `5a2b2ccf98e3bd45b70b7aa46457d910f5788fcb2bc2f0ef643487cc5ce629d9`)
- **`D`**: `thorhojhus/whisper-large-v3-turbo-danish` rev `297b4dddc9c897d7bad0da947649856ff207c5a1` converted with `.float()` before `.numpy()` for BF16 weights (SHA-256 `bdf3423b12ddbbfdbc398ceb35340062fc31fad250f7bdb7ed7f97eec633d165`)

## 1. Tuning merge sweep (`dev`, 789 clips, `q5_0`)

Stage 1 merges `T + E` with `dare_ties`, `dec_alpha=0.15`, `density=0.60`, `seed=42`:
- `s1_const`: `enc_alpha=0.60`, `constant`
- `s1_lramp`: `enc_alpha=0.60`, `linear-ramp` (layer 0 `0.30` -> layer 31 `0.81`)
- `s1_lboost`: `enc_alpha=0.70`, `late-boost` (layers 0..9 `0.245`, ramp 10..31 -> `0.875`)

Stage 2 merges `Stage 1 + D` (`enc_alpha=0.30`, `dec_alpha=0.30`):

| Candidate | Stage 1 | Stage 2 | `all` | `da` | `en` | `da` err | `en` err | loops | failed | Wall (s) | RTF | `gate.py` vs 3 parents (`all<8.48, da<=8.02, en<=6.52`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`r3-base-lin30`** (`c8c6160`) | `const 0.60` | `linear const 0.30` | **7.35** | 7.82 | 6.89 | 627 | 568 | 0 | 0 | 215.3 | 37.07x | FAIL (`en 6.89% > 6.52%`) |
| `r4-s1const-s2slerp30` | `const 0.60` | `slerp const 0.30` | 7.38 | 7.83 | 6.94 | 628 | 572 | 0 | 0 | 216.4 | 36.89x | FAIL (`en 6.94% > 6.52%`) |
| `r4-s1const-s2lramp30` | `const 0.60` | `linear linear-ramp 0.30` | 7.39 | 7.82 | 6.97 | 627 | 575 | 0 | 0 | 226.6 | 35.23x | FAIL (`en 6.97% > 6.52%`) |
| `r4-s1lramp-s2lin30` | `linear-ramp 0.60` | `linear const 0.30` | 7.43 | **7.55** | 7.31 | 605 | 603 | 0 | 0 | 203.0 | 39.32x | FAIL (`en 7.31% > 6.52%`) |
| `r4-s1const-s2dties30` | `const 0.60` | `dare_ties const 0.30` | 7.51 | 8.61 | **6.45** | 690 | 532 | 0 | 0 | 221.0 | 36.11x | FAIL (`da 8.61% > 8.02%`) |
| `r4-s1lboost-s2lin30` | `late-boost 0.70` | `linear const 0.30` | 7.55 | **7.55** | 7.56 | 605 | 623 | 0 | 0 | 221.3 | 36.06x | FAIL (`en 7.56% > 6.52%`) |
| `r4-s1lramp-s2lramp30` | `linear-ramp 0.60` | `linear linear-ramp 0.30` | 7.57 | 7.65 | 7.50 | 613 | 618 | 0 | 0 | 221.5 | 36.04x | FAIL (`en 7.50% > 6.52%`) |

Baseline parents on `dev` (789 clips, `q5_0`):
- `large-v3-turbo`: `all 10.00%` / `da 14.60%` / `en 5.52%` / loops 0
- `edda-v0.2`: `all 33.66%` / `da 7.02%` / `en 59.56%` / loops 3
- `thorhojhus/whisper-large-v3-turbo-danish`: `all 8.48%` / `da 9.32%` / `en 7.67%` / loops 0

Key merge findings:
1. **Exact backward compatibility verified:** `r3-base-lin30` with the new default `--encoder-schedule constant` reproduced `c8c6160` bit-for-bit (`97c80609ca846ff15039093fbf39e0a1947d28239f81831ff7a41f6081d2fa1c`) and score-for-score (`1195/16262 = 7.35%`).
2. **Upper-encoder hypothesis reversed:** Ramping Stage-1 Edda weight *up* in upper encoder blocks (`linear-ramp` 0.30->0.81, `late-boost` 0.245->0.875) improved Danish by **-0.27 pts** (`7.82% -> 7.55%`) but hurt English by **+0.42 to +0.67 pts** (`6.89% -> 7.31% / 7.56%`). Whisper's upper encoder blocks feed decoder cross-attention directly, so concentrating Danish-only Edda weights there appears to degrade English cross-attention alignment.
3. **Stage-2 `dare_ties` nuance:** In `scripts/merge-whisper-ggml.py`, `ties_disjoint_merge` with a single `--finetune` is the identity, so Stage-2 `dare_ties` reduces to random Bernoulli masking (`density=0.6`) with `1/density` rescaling. That cut `en` to `6.45%` (passing the `dev` EN limit) but degraded `da` to `8.61%` (+0.79 pts).
4. **Honest `dev` gate note:** None of the 7 candidates cleared all `dev` 3-parent limits simultaneously (6 failed `en <= 6.52%`, 1 failed `da <= 8.02%`). `r3-base-lin30` won on `all` (`7.35%`) and Pareto-dominated `s2slerp30`, `s2lramp30`, `s1lramp`, `s1lboost`, and `s1lramp-s2lramp30`.

## 2. Quantization Pareto sweep (`dev`, 789 clips, `r3-base-lin30`)

All 6 formats quantized from the exact same `r3-base-lin30` `f16` merge (`1542eae16653de0d059f900cb8527b6f9ad8cc41df79992f6a84b708f7e5c12c`, 1,624,555,275 bytes / 1549.30 MiB) via `core/build/paratype-whisper-quantize` (233/587 tensors quantized).

| Quant | Size (MiB) | Exact bytes | `quant` (s) | `all` | `da` | `en` | `loops` | `failed` | Wall (s) | RTF | SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `f16` (ref) | 1549.30 | 1,624,555,275 | 0.0 | 7.41 | 7.91 | 6.93 | 0 | 0 | 248.2 | 32.15x | `1542eae16653` |
| `q8_0` | 833.69 | 874,188,075 | 4.5 | **7.34** | **7.72** | 6.96 | 1 | 0 | **210.2** | **37.97x** | `bd13c19d9c95` |
| `q6_k` | 648.83 | 680,343,215 | 27.4 | 7.38 | 7.82 | 6.95 | 1 | 0 | 243.0 | 32.85x | `00f313b49584` |
| **`q5_0`** | **547.45** | 574,041,195 | **3.5** | **7.35** | 7.82 | **6.89** | **0** | **0** | 218.2 | 36.58x | `97c80609ca84` |
| `q5_k` | 547.45 | 574,041,195 | 38.2 | 7.60 | 8.13 | 7.08 | 1 | 0 | 227.3 | 35.12x | `dba0277b47d9` |
| **`q4_k`** | **452.03** | 473,992,235 | 45.1 | 7.59 | 8.11 | 7.10 | **0** | **0** | 226.8 | 35.19x | `4537dedbfd08` |

Key quantization findings:
- **`q5_0` vs `f16`:** 2.83x smaller with **no accuracy loss** (`7.35%` vs `7.41%`, 0 loops).
- **`q5_0` vs `q5_k`:** Identical byte size (`574,041,195` bytes), yet `q5_0` beat `q5_k` by **-0.25 pts** (`7.35%` vs `7.60%`), ran faster (`218.2s` vs `227.3s`), quantized 11x faster (`3.5s` vs `38.2s`), and produced **0 loops vs 1**.
- **`q6_k`:** Strictly dominated (larger and slower than `q5_0`, worse WER than `q8_0` and `q5_0`, 1 loop).
- **`q8_0`** (`dev` lowest raw WER, fastest on `dev`, 1 loop), **`q5_0`** (`dev` 0-loop Pareto winner), and **`q4_k`** (`dev` smallest 0-loop corner) advanced to held-out `test`.

## 3. Held-out evaluation (`test`, 1,577 clips, 34,609 words)

Gate limits from `factory/gate.py`:
- vs 2 parents (`T`, `E`): `all < 10.51%`, `da <= 8.51%`, `en <= 6.15%`, `loops == 0`, `failed == 0`.
- vs 3 parents (`T`, `E`, `D`): `all < 8.43%`, `da <= 8.51%`, `en <= 6.15%`, `loops == 0`, `failed == 0`.

| Model | Size (MiB) | `all` | `da` | `en` | `da` err / 20130 | `en` err / 14479 | loops | failed | Wall (s) | RTF | Gate vs 3 parents |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`r3-base-lin30` `q8_0`** | 833.69 | **6.90** | **7.55** | **6.01** | 1519 | 870 | 0 | 0 | 465.6 | 36.44x | PASS (note: 1 loop on `dev`) |
| **`r3-base-lin30` `q5_0`** (`c8c6160`) | **547.45** | **6.95** | 7.59 | 6.06 | 1528 | 878 | **0** | **0** | 449.6 | 37.73x | **PASS (0 loops `dev`+`test`)** |
| **`r3-base-lin30` `q4_k`** | **452.03** | 7.07 | 7.77 | 6.11 | 1564 | 884 | **0** | **0** | **446.7** | **37.98x** | **PASS (0 loops `dev`+`test`)** |
| Danish turbo `D` (`q5_0`, `c8c6160`) | 547.45 | 8.43 | 8.86 | 7.82 | 1784 | 1132 | 1 | 0 | - | - | parent |
| `large-v3-turbo` `T` (`q5_0`, `c8c6160`) | 547.45 | 10.51 | 14.37 | 5.15 | 2892 | 745 | 0 | 0 | - | - | parent |
| Round-1 `dare_ties-enc60-dec15` (`q5_0`) | 547.45 | 7.67 | 8.55 | 6.43 | - | - | 0 | 0 | - | - | refused (`da`, `en`) |
| `edda-v0.2` `E` (`q5_0`, Round-1) | 547.45 | 29.27 | 7.51 | 59.52 | - | - | 10 | - | - | - | parent |

Recommendation:
- **Default unified single model:** **`q5_0`** (`547.45 MiB`, `6.95% / da 7.59% / en 6.06%`, 0 loops on both splits, 37.73x RTF). Saves 286.2 MiB and 16.0 s on `test` vs `q8_0` for only +0.05 pts WER, and avoids `q8_0`'s single `dev` repetition loop.
- **Compact option:** **`q4_k`** (`452.03 MiB`, `7.07% / da 7.77% / en 6.11%`, 0 loops on both splits, 37.98x RTF). Saves 95.4 MiB vs `q5_0` for +0.12 pts WER, clearing the `en <= 6.15%` limit by 0.04 pts.
- **Max-accuracy option:** **`q8_0`** (`833.69 MiB`, `6.90% / da 7.55% / en 6.01%`), acceptable only if future non-FLEURS checks confirm no repetition loops in real dictation.

## 4. Exact rebuild & SHA-256 verification

From the repository root with a release build (`core/build` + `target/release/paratype`) and `T`, `E`, `D` prepared as in `da-en-turbo-r3-three-way--REPORT.md`:

```bash
export LD_LIBRARY_PATH=core/build
python3 scripts/merge-whisper-ggml.py --base T --finetune E --output edda-blend.bin \
  --method dare_ties --encoder-alpha 0.60 --encoder-schedule constant --decoder-alpha 0.15 \
  --density 0.6 --seed 42
python3 scripts/merge-whisper-ggml.py --base edda-blend.bin --finetune D --output mix-f16.bin \
  --method linear --encoder-alpha 0.30 --encoder-schedule constant --decoder-alpha 0.30
core/build/paratype-whisper-quantize mix-f16.bin da-en-turbo-r4-three-way-q5_0.bin q5_0
core/build/paratype-whisper-quantize mix-f16.bin da-en-turbo-r4-three-way-q4_k.bin q4_k
```

Checksums:
- `mix-f16.bin`: `1542eae16653de0d059f900cb8527b6f9ad8cc41df79992f6a84b708f7e5c12c` (1,624,555,275 bytes)
- `da-en-turbo-r4-three-way-q5_0.bin`: `97c80609ca846ff15039093fbf39e0a1947d28239f81831ff7a41f6081d2fa1c` (574,041,195 bytes)
- `da-en-turbo-r4-three-way-q4_k.bin`: `4537dedbfd0862b672ec1e8bd934d2520e614e1b53397b242348558b8f43afe1` (473,992,235 bytes)
- `q8_0` (not retained in factory models dir): `bd13c19d9c9537633af384b6c26323a2f3a9fbf2bcdca550e455902177d51478` (874,188,075 bytes)

Both `da-en-turbo-r4-three-way-q5_0.bin` and `da-en-turbo-r4-three-way-q4_k.bin` are cached in `~/.cache/paratype/factory/models/` on `devbox`. No `.bin` files were committed or uploaded.

## 5. Honest caveats & non-FLEURS verification checklist

- **FLEURS `test` reuse:** `test` (1,577 clips) was already examined in Rounds 1 and 3, so it is no longer a pristine blind holdout.
- **Possible FLEURS train/eval overlap:** `thorhojhus/whisper-large-v3-turbo-danish` reports training partly on FLEURS without specifying which split, so reported Danish WER may be optimistic.
- **`dev` vs `test` gap:** Every candidate missed the `dev` `en <= 6.52%` gate (best `r3-base-lin30` was `6.89%`) while clearing `test` `en <= 6.15%` (`6.06%`). Treat single-split margins of ~0.1 pts as noise, not guaranteed wins.
- **License inheritance (do not publish without review):** Both `edda-v0.2` and `thorhojhus/whisper-large-v3-turbo-danish` were trained on CoRal (**OpenRAIL-D**), whose use restrictions carry over to merged derivatives.
- **Not registered with `factory/run.py check`:** Executed as a 3-parent manual sweep because `factory/run.py` currently models 2 parents (`base` + `finetune`).

### Non-FLEURS verification checklist (next step on real dictation)
- [ ] Record 20-30 Danish dictation clips (natural pace, punctuation, numbers, names, domain terms).
- [ ] Record 20-30 English dictation clips (technical terms, acronyms, commands, short utterances).
- [ ] Record 10-15 code-switched DA+EN clips (English terms inside Danish sentences).
- [ ] Include quiet-mic, fan/room-noise, and short (<2 s) clips to catch silence hallucinations and loops.
- [ ] Score `q5_0`, `q4_k`, `q8_0`, and `large-v3-turbo` via `paratype score` on those clips; inspect raw transcripts for repetition loops, missing punctuation, or dropped English words before promoting as default.

## Credit & licenses

- [OpenAI Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT)
- [Edda v0.2](https://huggingface.co/danish-foundation-models/edda-v0.2) (Apache-2.0)
- [whisper-large-v3-turbo-danish](https://huggingface.co/thorhojhus/whisper-large-v3-turbo-danish) by thorhojhus (MIT)
- [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT)
- [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0)
- [CoRal](https://huggingface.co/datasets/CoRal-project/coral-v3) (OpenRAIL-D)
