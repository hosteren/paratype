# Whisper GGML Merging & Quantization

Paratype includes zero-dependency tools to merge architecturally identical Whisper GGML models directly in weight space (no PyTorch or HuggingFace Transformers needed) and quantize the result to `Q5_0` / `Q8_0` using the vendored GGML quantization kernels.

## Why merge Whisper Large v3 Turbo + Edda v0.2?

- `openai/whisper-large-v3-turbo` (`809M`, MIT) gives strong multilingual and English coverage.
- `danish-foundation-models/edda-v0.2` (`809M`, Apache-2.0) is fine-tuned on 2,600 hours of Danish speech on top of the exact same `whisper-large-v3-turbo` architecture (32 encoder layers, 4 decoder layers).
- SLERP weight interpolation blends Edda's Danish acoustic/lexical adaptation back with Whisper Turbo's general English fluency into a single bilingual `ggml-edda-turbo-en-da` model that works cleanly in `--lang auto` mode.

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
     --method slerp --alpha 0.65
   ```
   Supports per-tower interpolation (`--encoder-alpha`, `--decoder-alpha`) and `--method linear`.

4. **Quantize to Q5_0 or Q8_0** (`core/build/paratype-whisper-quantize`):
   ```bash
   ./core/build/paratype-whisper-quantize \
     ~/.cache/paratype/merge-src/ggml-edda-turbo-en-da-f16.bin \
     ~/.cache/paratype/models/ggml-edda-turbo-en-da-q5_0.bin \
     q5_0
   ```
   Paratype automatically discovers `ggml-edda-turbo-en-da-q5_0.bin` (and `-q8_0.bin`) as the `EN+DA·EddaTurbo` HUD profile.

5. **Benchmark EN + DA clips:**
   ```bash
   python3 scripts/bench-asr.py --lang auto clip_da.wav clip_en.wav
   ```

## License & Attribution

- Base weights: `openai/whisper-large-v3-turbo` (MIT License)
- Fine-tune weights: `danish-foundation-models/edda-v0.2` by Alexandra Institute (Apache License 2.0)
- Resulting merged derivatives carry **Apache License 2.0** and must retain both upstream notices in the model card (`LICENSE` / `NOTICE`).

## Publishing to HuggingFace (`trollek`)

```bash
hf repo create trollek/edda-turbo-en-da-ggml --type model
hf upload trollek/edda-turbo-en-da-ggml \
  ~/.cache/paratype/models/ggml-edda-turbo-en-da-q5_0.bin \
  ggml-edda-turbo-en-da-q5_0.bin
```
