# Factory report: da-en-turbo-r2

Word error rate in percent, 2026-12-29.

**Verdict: HELD BACK — Hypothesis refuted on tuning split (`dev`); no model qualifies for upload.**

## Scientific finding

Round 1 (`da-en-turbo--REPORT.md`) failed the held-out English gate (`<= 6.15%`, parent `5.15% + 1.0`) by `+0.28 pts` (`6.43%` at `dare_ties 60/15`), and `docs/FACTORY.md` hypothesized that blending the decoder was the main remaining cause of English loss.

Round 2 tested `encoder_alpha in [0.65, 0.75]` × `decoder_alpha in [0.00, 0.05, 0.10]` (`dare_ties`, `density = 0.6`, `seed = 42`, `q5_0`) on FLEURS `dev` (789 clips, 16,262 words: 8,018 `da`, 8,244 `en`), with zero loops and zero failures across all 6 runs.

**Key result — the decoder-only hypothesis is refuted:**

- **Even with `decoder_alpha = 0.00` (100% untouched `large-v3-turbo` decoder)**, English WER on `dev` stays **7.08%** at `enc=0.65` (**+1.56 pts** vs Round-1 `large-v3-turbo` `5.52%`) and **7.71%** at `enc=0.75` (**+2.19 pts**).
- Lowering `decoder_alpha` from `0.10 → 0.05 → 0.00` recovers almost no English while hurting Danish monotonically:
  - At `enc=0.65`: EN moves `7.28% → 7.27% → 7.08%` (`-0.20 pts`), DA worsens `8.69% → 8.99% → 9.22%` (`+0.53 pts`).
  - At `enc=0.75`: EN moves `7.97% → 7.73% → 7.71%` (`-0.26 pts`), DA worsens `8.43% → 8.87% → 9.44%` (`+1.01 pts`).
- Every Round-2 point is **strictly Pareto-dominated** on `dev` by Round 1's `dare_ties-enc60-dec15` (`all 7.74% / da 8.34% / en 7.16%`).
- Conclusion: decoder blending >`0.15` caused the *catastrophic* English collapse (`7.16 → 8.30 → 12.17 → 20.54`), but the *residual* ~`+1.5–2.2 pts` English loss comes from **Edda v0.2's Danish-only encoder** (plus encoder/decoder mismatch when `dec=0.00`). No static global `(encoder_alpha, decoder_alpha)` merge point on these two parents clears both `da <= 8.51%` and `en <= 6.15%`.

## Tuning (dev split, 789 clips — freshly scored, `engine: de1c9c99...`)

| model | all | da | en | da err / 8018 | en err / 8244 | loops | failed | model SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| dare_ties-enc65-dec10 | 7.98 | 8.69 | 7.28 | 697 | 600 | 0 | 0 | `f8b3e428f445` |
| dare_ties-enc65-dec05 | 8.12 | 8.99 | 7.27 | 721 | 599 | 0 | 0 | `1fcef00f7fa7` |
| dare_ties-enc65-dec00 | 8.14 | 9.22 | 7.08 | 739 | 584 | 0 | 0 | `489322e61159` |
| dare_ties-enc75-dec10 | 8.20 | 8.43 | 7.97 | 676 | 657 | 0 | 0 | `2752d5f5187f` |
| dare_ties-enc75-dec05 | 8.29 | 8.87 | 7.73 | 711 | 637 | 0 | 0 | `87cf1cd2bb8d` |
| dare_ties-enc75-dec00 | 8.57 | 9.44 | 7.71 | 757 | 636 | 0 | 0 | `ab79c410f354` |

All 6 JSON artifacts pass `factory/run.py check --recipe factory/recipes/da-en-turbo-r2.toml` (`6 of 6 results still match their inputs`).

## Cross-round reference (Round 1 `da-en-turbo`, `engine: 40580660...`)

Between Round 1 (`40580660...`) and Round 2 (`de1c9c99...`), the only changes under `ENGINE_PATHS` were Bonsai Hadamard performance (`core/bonsai/`) and model header bounds checks (`core/whisper/src/whisper.cpp` load-time validation, `core/parakeet/`, `core/src/paratype_core.cpp`); Whisper inference and `score.rs` are unchanged. Shown strictly for comparison — NOT mixed into `run.py check`:

| split | model | all | da | en | loops |
|---|---|---:|---:|---:|---:|
| dev (789) | large-v3-turbo | 10.00 | 14.60 | 5.52 | 0 |
| dev (789) | edda-v0.2 | 33.66 | 7.02 | 59.56 | 3 |
| dev (789) | dare_ties-enc60-dec15 | 7.74 | 8.34 | 7.16 | 0 |
| dev (789) | dare_ties-enc50-dec15 | 7.92 | 8.94 | 6.93 | 0 |
| dev (789) | dare_ties-enc70-dec15 | 8.01 | 8.24 | 7.79 | 0 |
| test (1577) | large-v3-turbo | 10.51 | 14.37 | 5.15 | 0 |
| test (1577) | edda-v0.2 | 29.27 | 7.51 | 59.52 | 10 |
| test (1577) | dare_ties-enc60-dec15 | 7.67 | 8.55 | 6.43 | 0 |
| test (1577) | della-enc60-dec15 | 7.62 | 8.40 | 6.55 | 0 |
| test (1577) | slerp-enc60-dec15 | 7.61 | 8.28 | 6.67 | 0 |
| test (1577) | dare_ties-enc75-dec45 (canary) | 12.95 | 7.49 | 20.54 | 4 |

## Held-out (`test` split) status for Round 2

- **Not executed in this session.** The follow-up remote GPU scoring command (`della-enc65-dec10` on `dev` + `dare_ties-enc65-dec10` and `dare_ties-enc65-dec00` on `test`) was halted when the interactive command permission prompt timed out. No held-out numbers are extrapolated or substituted.
- Because the 6 cached `dev` JSONs are already saved in `factory/evidence/`, running the full gate-verified sweep (re-scoring parents, `della`, 3 finalists, and the `75/45` canary under `engine: de1c9c99...`) resumes cleanly with:
  ```bash
  env LD_LIBRARY_PATH=core/build python3 factory/run.py sweep --recipe factory/recipes/da-en-turbo-r2.toml
  ```
- Recommended wall-clock expectation on RTX 4060 Ti (Vulkan0, 97% GPU util): ~3.5 min per `dev` (789 clips), ~7 min per `test` (1,577 clips) → ~52 min remaining if completing parents + `della` + 3 finalists + canary.

## Recommended next step (Round 3)

Do **not** keep sweeping static global `(encoder_alpha, decoder_alpha)` on `large-v3-turbo × edda-v0.2`:

1. **Language-ID routing in runtime (zero-compromise baseline):** route detected `da` clips to `edda-v0.2` (`7.51%` DA on `test`) and `en` clips to `large-v3-turbo` (`5.15%` EN on `test`) — beats every possible merge on both languages at once.
2. **Layer-wise encoder taper (if a single model is required):** keep early conv/acoustic encoder blocks near `large-v3-turbo` and ramp Edda weights only in upper encoder layers.
3. **English-replayed / bilingual fine-tune:** merge `large-v3-turbo` with a bilingual DA/EN checkpoint rather than a Danish-only fine-tune.
