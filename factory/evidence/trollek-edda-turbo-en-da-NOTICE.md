# Third-Party Notices — `trollek/edda-turbo-en-da`

This merged Whisper Large v3 Turbo model (`da`/`en`) is a weight-space derivative of both parent models listed below. Under derivative-work rules, downstream users and redistributors **must comply with the most restrictive applicable terms** across all parent models and their disclosed training datasets.

**Publication classification:** `license: other` (NOT pure MIT or pure Apache-2.0).

---

## 1. Base Model — OpenAI Whisper Large v3 Turbo

- **Source:** `openai/whisper-large-v3-turbo` (GGML conversion: `ggerganov/whisper.cpp`, revision `5359861c739e955e79d9a303bcbc70fb988958b1`)
- **File:** `ggml-large-v3-turbo.bin`
- **SHA-256:** `1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69`
- **License:** MIT License (Copyright OpenAI)

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Danish Fine-Tune — Edda v0.2

- **Source:** `danish-foundation-models/edda-v0.2` (GGML FP16 conversion: `emillykkegrann/edda-v0.2-GGML`, revision `a0b269db8f95e94a483a913e36ae1420e58d6819`)
- **File:** `ggml-edda-v0.2-f16.bin`
- **SHA-256:** `5a2b2ccf98e3bd45b70b7aa46457d910f5788fcb2bc2f0ef643487cc5ce629d9`
- **Declared Model Card License:** Apache-2.0
- **Training Data Provenance & Carried-Over Restrictions:**
  - **CoRal-v3 (`alexandrainst/coral`) — OpenRAIL-D:** Edda v0.2 was trained on CoRal-v3. OpenRAIL-D behavioral/use restrictions (including prohibitions against harmful, deceptive, illegal, or high-risk automated decision uses as defined in OpenRAIL-D Attachment A) carry over to derived models and downstream users. Include the full OpenRAIL-D text before public upload.
  - **FTSpeech (Danish Parliamentary speech):** **Owner action required before upload —** verify FTSpeech redistribution and downstream derivative-model terms (attribution, commercial/non-commercial scope, and any Folketinget open-data conditions) before publishing weights publicly.

---

## 3. Evaluation Dataset

- **Dataset:** `google/fleurs` (revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, locales `da_dk` and `en_us`, splits `dev` and `test`)
- **License:** CC BY 4.0 (Google)
- **Usage:** Evaluation only. No FLEURS audio or transcripts are bundled in the model artifact.

---

## 4. Merge & Quantization Tooling

- **Merge script:** `paratype/scripts/merge-whisper-ggml.py` (MIT, zero third-party model weights bundled)
- **Quantizer:** `paratype/core/build/paratype-whisper-quantize` (GGML / `whisper.cpp`, MIT)
- **Scoring harness:** `paratype score` (MIT)

---

## 5. Pre-Upload Legal Checklist (Human Owner Gate)

- [ ] Attach full Apache-2.0 license text alongside this `NOTICE.md`.
- [ ] Attach full CoRal-v3 OpenRAIL-D license text and Attachment A use restrictions.
- [ ] Verify FTSpeech terms and document any attribution or use constraints.
- [ ] Confirm `factory/gate.py` verdict on held-out FLEURS `test` AND verify on private real-world dictation recordings (`paratype recordings review` / `paratype replay <model>`) before publishing to Hugging Face.
- [ ] Keep `license: other` in the Hugging Face model card YAML frontmatter.
