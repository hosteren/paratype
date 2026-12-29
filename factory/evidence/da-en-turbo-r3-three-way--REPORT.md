# Factory experiment: Danish + English three-way mix (2026-12-30)

Word error rate in percent on FLEURS (Danish + English), `paratype score`, `q5_0`.

## Held-out (`test`, 1,577 clips)

| model | all | da | en | loops | failed |
|---|---:|---:|---:|---:|---:|
| **three-way mix** | **6.95** | **7.59** | **6.06** | 0 | 0 |
| Danish turbo (new parent) | 8.43 | 8.86 | 7.82 | 1 | 0 |
| large-v3-turbo | 10.51 | 14.37 | 5.15 | 0 | 0 |
| best Round-1 blend (recorded) | 7.67 | 8.55 | 6.43 | 0 | 0 |
| Edda v0.2 (recorded) | 29.27 | 7.51 | 59.52 | 10 | - |

Gate limits from `gate.py`: beat the best parent on all clips, `da <= 8.51`, `en <= 6.15`.
The mix meets all of them, with no loops or failed clips.

## Tuning (`dev`, 789 clips; the mix was chosen here)

| model | all | da | en |
|---|---:|---:|---:|
| three-way, 30 % new parent (chosen) | 7.35 | 7.82 | 6.89 |
| three-way, encoder 30 %, decoder 0 % | 7.53 | 8.03 | 7.04 |
| three-way, 50 % | 9.17 | 7.91 | 10.41 |
| best Round-1 blend (recorded) | 7.74 | 8.34 | 7.16 |
| Danish turbo alone | 8.48 | 9.32 | 7.67 |
| turbo + Danish turbo, best of 3 | 8.23 | 10.21 | 6.31 |

## Read this before trusting it

- The new parent was trained partly on FLEURS. Its card does not say which split, so the
  Danish numbers may be flattering. Test it on your own recordings.
- FLEURS `test` had already been looked at in Round 1.
- Run by hand, not by `factory/run.py sweep`, so `run.py check` does not cover it.
- Not published. Edda and the Danish turbo were trained on CoRal (OpenRAIL-D), whose use
  restrictions carry over.

## Rebuild or change it

From the repository root, with `core/build` and a release build. `T`, `E` and `D` are the
GGML files of the three parents. To change the mix, edit the last two alphas.

```bash
export LD_LIBRARY_PATH=core/build
python3 scripts/merge-whisper-ggml.py --base T --finetune E --output edda-blend.bin \
  --method dare_ties --encoder-alpha 0.60 --decoder-alpha 0.15 --density 0.6 --seed 42
python3 scripts/merge-whisper-ggml.py --base edda-blend.bin --finetune D --output mix.bin \
  --method linear --encoder-alpha 0.30 --decoder-alpha 0.30
core/build/paratype-whisper-quantize mix.bin mix-q5.bin q5_0
```

- `T`, `E`: the URLs and hashes in `recipes/da-en-turbo.toml`.
- `D`: [thorhojhus/whisper-large-v3-turbo-danish](https://huggingface.co/thorhojhus/whisper-large-v3-turbo-danish)
  revision `297b4dddc9c897d7bad0da947649856ff207c5a1`, converted with whisper.cpp v1.7.6
  `models/convert-h5-to-ggml.py`, changed to call `.float()` before `.numpy()` (weights are BF16).
  Converted SHA-256 `bdf3423b12ddbbfdbc398ceb35340062fc31fad250f7bdb7ed7f97eec633d165`.
- Result SHA-256 `97c80609ca846ff15039093fbf39e0a1947d28239f81831ff7a41f6081d2fa1c`.

## Credit

[OpenAI Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (MIT),
[Edda v0.2](https://huggingface.co/danish-foundation-models/edda-v0.2) (Apache-2.0),
[whisper-large-v3-turbo-danish](https://huggingface.co/thorhojhus/whisper-large-v3-turbo-danish)
by thorhojhus (MIT), [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (MIT),
[FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0),
[CoRal](https://huggingface.co/datasets/CoRal-project/coral-v3) (OpenRAIL-D).
