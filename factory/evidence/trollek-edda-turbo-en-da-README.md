---
language:
  - da
  - en
license: other
license_name: mixed-mit-apache2-openrail-d-ftspeech
license_link: NOTICE.md
base_model:
  - openai/whisper-large-v3-turbo
  - danish-foundation-models/edda-v0.2
base_model_relation: merge
tags:
  - whisper
  - ggml
  - whisper.cpp
  - speech-recognition
  - asr
  - danish
  - english
  - merge
  - dare-ties
pipeline_tag: automatic-speech-recognition
---

# `trollek/edda-turbo-en-da` (DRAFT — DO NOT UPLOAD)

> **STATUS: HELD BACK — GATE NOT MET**
>
> This model card is a **local draft only** prepared by the Paratype model factory. **Do not upload weights to Hugging Face.** Neither Round 1 (`da-en-turbo`) nor Round 2 (`da-en-turbo-r2`) cleared the automated `factory/gate.py` quality bar (`All` < best parent, `DA <= 8.51%`, `EN <= 6.15%`, 0 loops, 0 failed). In addition, **FTSpeech derivative redistribution terms must be verified by the owner** before any public upload.

## Overview

Weight-space merge of `openai/whisper-large-v3-turbo` (MIT) and `danish-foundation-models/edda-v0.2` (Apache-2.0 card; trained on CoRal-v3 OpenRAIL-D + FTSpeech), quantized to GGML `q5_0` (~547 MiB) for fast local Vulkan0 inference in [Paratype](https://github.com/hosteren/paratype).

## Pinned Inputs & Reproduction

| Input | Source / Revision | SHA-256 |
|---|---|---|
| Base (`large-v3-turbo`) | `ggerganov/whisper.cpp` @ `5359861c739e955e79d9a303bcbc70fb988958b1` (`ggml-large-v3-turbo.bin`) | `1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69` |
| Fine-tune (`edda-v0.2`) | `emillykkegrann/edda-v0.2-GGML` @ `a0b269db8f95e94a483a913e36ae1420e58d6819` (`ggml-edda-v0.2-f16.bin`) | `5a2b2ccf98e3bd45b70b7aa46457d910f5788fcb2bc2f0ef643487cc5ce629d9` |
| Eval dataset | `google/fleurs` @ `70bb2e84b976b7e960aa89f1c648e09c59f894dd` (`da_dk`, `en_us`; `dev`/`test`) | CC BY 4.0 |
| Merge script | `scripts/merge-whisper-ggml.py` | `eda34664ae07ebcf613cf972b793bc563da13e375edaae5b9954302210eba1e5` |
| Recipes | `factory/recipes/da-en-turbo.toml` (R1), `factory/recipes/da-en-turbo-r2.toml` (R2) | Committed in repo |

### Round-2 candidate artifact checksums (`q5_0`, `dare_ties`, `density=0.6`, `seed=42`)

| Variant | `enc` / `dec` | Model SHA-256 |
|---|---:|---|
| `dare_ties-enc65-dec10` | `0.65 / 0.10` | `f8b3e428f4457e51ea689f61ac03ab1bb6511714294935daecf049899b716727` |
| `dare_ties-enc65-dec05` | `0.65 / 0.05` | `1fcef00f7fa7591b32fb17fbdbf883647a1a7831172fcbb180a20865550007db` |
| `dare_ties-enc65-dec00` | `0.65 / 0.00` | `489322e61159190370dc0cb2529e5c16087b90a06356d0a38a3f15ba39e0e43e` |
| `dare_ties-enc75-dec10` | `0.75 / 0.10` | `2752d5f5187f742e0fe71385764160631004de1e03f155cf941db660bdc75ec5` |
| `dare_ties-enc75-dec05` | `0.75 / 0.05` | `87cf1cd2bb8d64a5d3a0213839981be217dc1719284c3cbe2f735d60735929c2` |
| `dare_ties-enc75-dec00` | `0.75 / 0.00` | `ab79c410f3548f98298b6d8d47f8c34dea4d58ef5229b7d1e37c84568fa76194` |

## Evaluation Results

### Held-out FLEURS `test` (1,577 clips) — Round 1 (`factory/evidence/da-en-turbo--REPORT.md`)

| Model | All WER | Danish WER (limit `<= 8.51`) | English WER (limit `<= 6.15`) | Loops | Gate |
|---|---:|---:|---:|---:|---|
| `large-v3-turbo` (parent) | 10.51 | 14.37 | 5.15 | 0 | baseline |
| `edda-v0.2` (parent) | 29.27 | 7.51 | 59.52 | 10 | baseline |
| `dare_ties-enc60-dec15` | 7.67 | 8.55 | 6.43 | 0 | **refused** (DA +0.04, EN +0.28) |
| `della-enc60-dec15` | 7.62 | 8.40 | 6.55 | 0 | **refused** (EN +0.40) |
| `slerp-enc60-dec15` | 7.61 | 8.28 | 6.67 | 0 | **refused** (EN +0.52) |
| `dare_ties-enc75-dec45` (canary) | 12.95 | 7.49 | 20.54 | 4 | **refused** (expected) |

### Round-2 Low-Decoder-Alpha Tuning (`dev`, 789 clips — `factory/evidence/da-en-turbo-r2--REPORT.md`)

| Model | All WER | Danish WER | English WER | Loops |
|---|---:|---:|---:|---:|
| `large-v3-turbo` (R1 dev ref) | 10.00 | 14.60 | 5.52 | 0 |
| `edda-v0.2` (R1 dev ref) | 33.66 | 7.02 | 59.56 | 3 |
| `dare_ties-enc60-dec15` (R1 dev ref) | 7.74 | 8.34 | 7.16 | 0 |
| `dare_ties-enc65-dec10` (R2) | 7.98 | 8.69 | 7.28 | 0 |
| `dare_ties-enc65-dec05` (R2) | 8.12 | 8.99 | 7.27 | 0 |
| `dare_ties-enc65-dec00` (R2) | 8.14 | 9.22 | 7.08 | 0 |
| `dare_ties-enc75-dec10` (R2) | 8.20 | 8.43 | 7.97 | 0 |
| `dare_ties-enc75-dec05` (R2) | 8.29 | 8.87 | 7.73 | 0 |
| `dare_ties-enc75-dec00` (R2) | 8.57 | 9.44 | 7.71 | 0 |

Round-2 held-out (`test`) scoring was **not executed** after the remote command permission prompt timed out; every Round-2 `dev` point was already Pareto-dominated by Round 1's `enc60-dec15`. Even with `decoder_alpha = 0.00`, `enc=0.65` still trailed `large-v3-turbo` English by `+1.56 pts` on `dev`.

## Limitations

- **Residual encoder-driven English regression:** Danish-only Edda encoder weights degrade English transcription even when the decoder is 100% unmodified `large-v3-turbo`.
- **Benchmark scope:** FLEURS is clean read speech, not real-world dictation with background noise, pauses, code-switching, or self-corrections. Any future passing candidate must be verified on private recordings via `paratype recordings review` and `paratype replay <model>`.
- **Repeated test-set exposure:** FLEURS `test` has already been viewed in Round 1; treat small margins (<0.5 pt) as noise.
- **Licensing:** See [NOTICE.md](NOTICE.md). CoRal-v3 OpenRAIL-D use restrictions carry over, and FTSpeech terms remain pending human legal review.

## License

`license: other` — derivative of MIT (`openai/whisper-large-v3-turbo`), Apache-2.0 (`danish-foundation-models/edda-v0.2`), CoRal-v3 (OpenRAIL-D use restrictions), and FTSpeech (terms must be verified before redistribution). See `NOTICE.md`.
