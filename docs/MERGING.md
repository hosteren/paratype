# Whisper GGML Merging & Quantization

Paratype includes zero-dependency tools to merge architecturally identical Whisper GGML models directly in weight space (no PyTorch or HuggingFace Transformers needed) and quantize the result using the vendored GGML quantization kernels.

## Why merge Whisper Large v3 Turbo + Edda v0.2?

- `openai/whisper-large-v3-turbo` (`809M`, MIT) gives strong multilingual and English coverage.
- `danish-foundation-models/edda-v0.2` (`809M`, Apache-2.0) is fine-tuned on 2,600 hours of Danish speech on top of the exact same `whisper-large-v3-turbo` architecture (32 encoder layers, 4 decoder layers).
- Weight-space merging blends Edda's Danish acoustic/lexical adaptation back with Whisper Turbo's general English fluency into a single bilingual `ggml-edda-turbo-en-da` model that works cleanly in `--lang auto` mode.

On held-out speech the merge cuts Danish errors sharply but is worse at English
than plain large-v3-turbo, so it does not pass the [factory's
gate](FACTORY.md). Numbers: [BENCHMARKS.md](BENCHMARKS.md#held-out-results-start-here).

## Reproducible workflow

1. **Build `paratype-whisper-quantize`:**
   ```bash
   cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DPARATYPE_VULKAN=ON
   cmake --build core/build --parallel
   ```

2. **Download FP16 GGML source weights** (compatible architecture `n_vocab=51866`):
   ```bash
   mkdir -p ~/.cache/paratype/merge-src
   curl -fL -C - -o ~/.cache/paratype/merge-src/ggml-large-v3-turbo.bin \
     https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
   curl -fL -C - -o ~/.cache/paratype/merge-src/ggml-edda-v0.2-f16.bin \
     https://huggingface.co/emillykkegrann/edda-v0.2-GGML/resolve/main/ggml-edda-v0.2-f16.bin
   ```

3. **Merge in FP16 GGML space** (`scripts/merge-whisper-ggml.py`):
   ```bash
   python3 scripts/merge-whisper-ggml.py \
     --base ~/.cache/paratype/merge-src/ggml-large-v3-turbo.bin \
     --finetune ~/.cache/paratype/merge-src/ggml-edda-v0.2-f16.bin \
     --output ~/.cache/paratype/merge-src/ggml-edda-turbo-en-da-f16.bin \
     --method dare_ties --encoder-alpha 0.60 --decoder-alpha 0.25 --density 0.60
   ```
   After step 4, this recipe reproduces `ggml-edda-turbo-en-da-q5_0.bin` bit for bit
   (SHA-256 `266b3114ccf13f328015ff55f7ca56d694da7360fbb7bbe58d597f44ef2e07f5`).
   Supported MergeKit-style methods:
   - Pairwise interpolation: `slerp`, `nuslerp`, `linear`
   - Single or multi-model task-vector merging (repeatable `--finetune PATH[:WEIGHT]`): `task_arithmetic`, `ties`, `dare_linear`, `dare_ties`, `della`, `della_linear`, `breadcrumbs`
   - Split-tower blending via `--encoder-alpha` / `--decoder-alpha`, pruning controls `--density`, `--epsilon` (DELLA), `--gamma` (Breadcrumbs), `--seed`, and `--bias-mode`.

4. **Quantize to `q5_0` (recommended for Vulkan0)** (`core/build/paratype-whisper-quantize`):
   ```bash
   ./core/build/paratype-whisper-quantize \
     ~/.cache/paratype/merge-src/ggml-edda-turbo-en-da-f16.bin \
     ~/.cache/paratype/models/ggml-edda-turbo-en-da-q5_0.bin \
     q5_0
   ```
   Paratype automatically discovers `ggml-edda-turbo-en-da-q5_0.bin`, `-q5_k.bin`, `-q4_k.bin`, and `-q8_0.bin` as `EN+DA·EddaTurbo` HUD profiles.

5. **Benchmark EN + DA clips:**
   ```bash
   python3 scripts/bench-asr.py --lang auto --no-prompt clip_da.wav clip_en.wav
   ```

## Vulkan0 speed benchmarks (RTX 4060 Ti, `--lang auto --no-prompt`)

These compare speed across methods and quantisations on two clips. They predate the recipe above: heavy decoder blending hurt English badly on a larger set (see [BENCHMARKS.md](BENCHMARKS.md)).

All sweeps used `--encoder-alpha 0.75 --decoder-alpha 0.45` over `ggml-large-v3-turbo.bin` + `ggml-edda-v0.2-f16.bin` on `/tmp/paratype-last.wav` (3.60s DA) and `/tmp/paratype-en-jfk.wav` (11.00s EN).

### 5-Method Sweep (`q5_0`, `547.4 MiB`)

| Method | DA STT (RTF) | EN STT (RTF) | EN WER | Notes |
|---|---:|---:|---:|---|
| `dare_ties` | `244.3ms` (`0.068x`) | `285.9ms` (`0.026x`) | `13.6%` | Fast, proper casing (`Americans`) |
| `della` | `247.4ms` (`0.069x`) | `415.3ms` (`0.038x`) | `13.6%` | Fast, proper casing (`Americans`) |
| `breadcrumbs` | `251.1ms` (`0.070x`) | `285.4ms` (`0.026x`) | `13.6%` | Fast, proper casing (`Americans`) |
| `ties` | `484.4ms` (`0.135x`) | `281.0ms` (`0.026x`) | `13.6%` | Proper casing (`Americans`) |
| `slerp` | `3028.6ms` (`0.841x`) | `636.9ms` (`0.058x`) | `13.6%` | Lowercase `americans`, slower on DA |

### 5-Quantization Sweep (`della`)

| Quant | Size | DA Load / STT (RTF) | EN Load / STT (RTF) | EN WER |
|---|---:|---:|---:|---:|
| `q4_k` | `452.0 MiB` | `345.8ms` / `2576.9ms` (`0.716x`) | `186.9ms` / `681.1ms` (`0.062x`) | `13.6%` |
| `q5_0` | `547.4 MiB` | `212.8ms` / `259.4ms` (`0.072x`) | `213.3ms` / `297.0ms` (`0.027x`) | `13.6%` |
| `q5_k` | `547.4 MiB` | `217.5ms` / `2945.0ms` (`0.818x`) | `218.0ms` / `807.5ms` (`0.073x`) | `13.6%` |
| `q6_k` | `648.8 MiB` | `260.0ms` / `1995.5ms` (`0.554x`) | `250.6ms` / `540.7ms` (`0.049x`) | `13.6%` |
| `q8_0` | `833.7 MiB` | `305.2ms` / `1753.3ms` (`0.487x`) | `323.5ms` / `528.3ms` (`0.048x`) | `18.2%` |

`q5_0` is the clear Vulkan0 speed and size sweet spot (~1.8–2.7x faster than K-quants/`q8_0` on EN and ~7–11x faster on DA with equal or better WER).

## Notes for TTS & Bluetooth Headsets

- **TTS weight merging:** The same task-vector recipes (`dare_ties`, `della`, `ties`) transfer directly to same-architecture TTS backbones (for example, blending multilingual acoustic clarity with Danish/English voice checkpoints when tensor names and shapes match).
- **Bluetooth headsets (Shokz OpenRun):** PipeWire Bluetooth sources can drop/re-negotiate when rapidly opening/closing `pw-record` on each hotkey press. Keep `bluetooth_keep_warm = true` in Settings -> General so Paratype holds the BT source warm in `media.role=Communication` mode between dictations and uses graceful `SIGTERM` teardown.

## License & Attribution

- Base weights: `openai/whisper-large-v3-turbo` (MIT)
- Fine-tune weights: `danish-foundation-models/edda-v0.2` (Apache-2.0 on its card), trained on CoRal-v3 (OpenRAIL-D) and FTSpeech
- A merged model is a derivative of both. CoRal's use restrictions carry over to it, so publish it as `license: other` with the Apache-2.0, MIT and CoRal licence texts and a `NOTICE`, after checking the FTSpeech terms yourself

## Before publishing a merged model

1. Evaluate on held-out data (full FLEURS test split, CoRal test) with the Rust pipeline, against both parents.
2. Model card: `base_model` with both parents, `base_model_relation: merge`, `language: [da, en]`, this recipe, the seed, script commit, source file hashes and limitations.
3. Upload to Hugging Face (never to git) and pin revision and SHA-256 in `scripts/setup-models.sh`.
