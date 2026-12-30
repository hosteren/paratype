# Paratype v2 Addendum: Skydive Alternatives, Clinic LAN Speech Mode & Dual-Side Speech Flywheel

- **Date:** 2026-12-30
- **Status:** Proposed
- **Owner repo:** `paratype`
- **Parent plan:** [2026-12-28-paratype-v2-voice-screen-agent.md](2026-12-28-paratype-v2-voice-screen-agent.md) *(this addendum extends and refines that plan — it does not duplicate its v1 pruning table, Wayland overlay mechanics, or Stage 1/2 build steps)*
- **Scope:** Plan-only architecture decision record covering (1) ranked local/open-weight alternatives to OpenAI Skydive, (2) a modular clinic-LAN speech-server mode (Paratype STT + Strube TTS pattern) within a 16 GB VRAM budget, (3) the dual-side `skelet.speech-corpus.v1.jsonl` flywheel, and (4) hard exit gates prior to writing any v2 Rust or Python code.
- **License boundary:** MIT (`LICENSE`). No GPL/AGPL source or static dependencies (per `AGENTS.md`).

> **Note on source verification:** Several model/announcement URLs referenced during Wave 22 research were not returned verbatim in search snippets and are explicitly marked **`verify URL`** below rather than presented as canonical slugs. Verify those links against primary upstream sources before promoting this plan to implementation (see Exit Gate 0d).

---

## 1. Ranked Skydive Alternatives & Open-Weight Computer-Use Architecture

### Recommended Architecture: Agent-S2-Style *Mixture-of-Grounding* (Hybrid-First)

Rather than sending continuous desktop video to a single monolithic cloud VLM, v2 adopts a tiered **Mixture-of-Grounding** design inspired by **Agent-S2** ([arXiv:2504.00906](https://arxiv.org/abs/2504.00906), [simular-ai/Agent-S](https://github.com/simular-ai/Agent-S)) and benchmarked against **ScreenSpot-Pro** ([arXiv:2504.07981](https://arxiv.org/abs/2504.07981)):

```mermaid
flowchart LR
    U["User PTT Voice Query"] --> T1{"Tier 1: Structured Tree\nAT-SPI / DOM / App IPC\n(< 50 ms, 0 GB VRAM)"}
    T1 -- "element resolved" --> P["Non-Destructive Preview\n(Layer-Shell Annotation)"]
    T1 -- "sparse / canvas / miss" --> C["Crop-Only Capture\n(excludes patient-chart regions)"]
    C --> T2["Tier 2: On-Demand Vision Fallback\nQwen3-VL-4B Q4 (~2.5-3.5 GB)\n(alt: UI-TARS-1.5-7B Q4 ~6-8 GB)"]
    T2 -. "optional dense icons" .-> OP["OmniParser V2\n(MIT icon_detect_v3)"]
    OP --> T2
    T2 --> P
    P --> G{"Human Override Gate\nDouble-Esc | Cursor Move\nExplicit Confirm"}
    G -- "confirmed" --> A["AT-SPI Action / ydotool"]
    G -- "abort / move" --> H["Immediate Halt & Clear Overlay"]
```

| Rank | Component / Model | Role | VRAM / Latency | Reported Benchmark | License | Recommendation |
|---|---|---|---|---|---|---|
| **1 (Default Tier 1)** | `AT-SPI` / browser `DOM` / app IPC | Primary semantic grounding & actions | **0 GB VRAM**, **`< 50 ms`** | Exact bounds on native GTK/Qt/browser controls | System D-Bus / OS | **Recommended primary path** |
| **2 (Default Tier 2)** | **`Qwen3-VL-4B`** *(Q4 / FP8)* | On-demand visual grounding fallback | Q4 **~2.5–3.5 GB** / FP8 **~5–6 GB** | **ScreenSpot-Pro 49.2%** | Check exact card (`verify URL`) | **Recommended fallback** for concurrent 16 GB budget |
| **3 (Alt Tier 2)** | **`UI-TARS-1.5-7B`** *(Q4)* | Specialist GUI grounding fallback | **~6–8 GB** | **ScreenSpot-Pro 49.6%** | Check exact card (`verify URL` — HF ID `ByteDance-Seed/UI-TARS-1.5-7B`) | Optional high-accuracy swap when TTS is off / larger GPU |
| **4 (Optional helper)** | **`OmniParser V2`** (`icon_detect_v3`) | Dense / unlabelled icon bounding-box detector | Low, on-demand | Auxiliary icon recall | **MIT** (`verify URL`) | Optional helper paired with Tier 2 on legacy/canvas UIs |

*Why hybrid-first beats vision-only:* On standard Linux desktop apps and web forms, `AT-SPI` / `DOM` / app IPC resolves exact interactive bounds in `< 50 ms` using `0 GB` VRAM and avoids screenshot leakage altogether. Vision fallback wakes only when structural trees are sparse (canvas apps, legacy widgets, unlabelled icon toolbars).

### Disqualified / Rejected Candidates

| Candidate | Reason for Rejection |
|---|---|
| **OpenAI Skydive** | Cloud-only, proprietary (`verify URL`). Fails local-first, loopback/LAN privacy, and clinical data-residency boundaries. Used solely as an interaction-contract reference (see parent plan). |
| **Skyvern** | **`AGPL-3.0`** license — incompatible with Paratype's MIT core boundary (`AGENTS.md`). |
| **SeeClick / OS-Atlas / ShowUI** | Outclassed in professional high-resolution grounding by `Qwen3-VL-4B` (49.2%) and `UI-TARS-1.5-7B` (49.6%) on ScreenSpot-Pro. |
| **Moshi / Orpheus / Ultravox** | End-to-end speech-to-speech / audio-LLM stacks lack reliable Danish support and/or exceed the concurrent 16 GB VRAM budget alongside STT + VLM + TTS. |

### Hard Human-Override Safety Contract

Extending the Stage 2 safety invariants in [2026-12-28-paratype-v2-voice-screen-agent.md](2026-12-28-paratype-v2-voice-screen-agent.md) with clinic-safe capture rules:

1. **Out-of-band double-`Esc` kill switch:** Unconditionally halts capture, grounding, TTS playback, and queued actions regardless of focused window or model state.
2. **Physical cursor-move takeback:** Any real pointer delta outside the capsule immediately cancels the active plan and yields control to the human operator.
3. **Non-destructive annotations / preview before click:** Render highlight rectangles and target callout labels on the click-through layer-shell surface before any click or text action executes.
4. **Crop-only screenshots avoiding patient-chart regions:** Tier 2 vision capture is restricted to explicit user-selected/active-control bounding crops with configurable exclusion masks for patient-chart panes, clinical records, and password fields. Full-screen frames are never sent to a remote endpoint and never logged.

---

## 2. Modular Local Voice-to-Action & Clinic LAN Speech-Server Mode

Paratype follows a **Paratype STT + Strube TTS** modular pipeline instead of a monolithic speech-to-speech model, keeping Danish accuracy, auditability, watermark provenance, and per-stage replacement intact.

### Concurrent RTX 4060 Ti 16 GB VRAM Budget (Clinic Server Node)

| Service Slot | Model / Runtime | VRAM Footprint | Residency | Notes |
|---|---|---:|---|---|
| **STT** | `faster-whisper large-v3-turbo INT8` | **~1.2–1.5 GB** | Always warm | Desktop v1 Paratype core remains CPU (`0 MB` VRAM) per `AGENTS.md`; server mode uses INT8 CUDA for low-latency multi-client STT. |
| **VLM Grounding** | `Qwen3-VL-4B` *(Q4)* | **~2.5–3.5 GB** | **On-demand** | Loaded/served only when Tier 1 (`AT-SPI` / `DOM` / IPC) misses. *(Using `UI-TARS-1.5-7B Q4` at ~6–8 GB pushes peak to ~11.2–15.5 GB, leaving tight headroom.)* |
| **TTS** | `Chatterbox Multilingual` (Resemble AI) | **~4–6 GB** | Warm on server | **MIT**, native Danish (`da`), embeds imperceptible **PerTh** (`resemble-perth`, MIT) neural watermark by default. |
| **Total Peak** | All three concurrent | **≈ 9–11 GB** | — | **~5 GB headroom** for KV cache, CUDA context, and transient spikes on a 16 GB GPU. |

> **Disqualification update — Cohere Transcribe 2 / Nano (Danish):** **Cohere Transcribe / Transcribe 2** (Apache-2.0) supports 14 languages (English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Mandarin Chinese, Japanese, Korean, Vietnamese, Arabic) — **Danish is NOT supported**. This supersedes the Stage 0 evaluation note in [2026-12-28-paratype-v2-voice-screen-agent.md](2026-12-28-paratype-v2-voice-screen-agent.md) for Danish workloads. Keep Cohere disqualified for Danish/mixed DA+EN STT; continue evaluating Whisper / Parakeet / merged Danish-English models behind `factory/gate.py` and `scripts/eval_personal_clips.py`.

### Loopback & Clinic-Local LAN Deployment Topology

- **Single-workstation mode:** Bind all helper endpoints strictly to **`127.0.0.1`** (never `0.0.0.0`, per `AGENTS.md`).
- **Clinic-local LAN mode:** Deploy the STT + TTS + optional on-demand VLM bundle on an on-premises server node bound to an explicit `<clinic-lan-ip>` interface (never `0.0.0.0`, authenticated over TLS/mTLS). Workstation Paratype thin clients perform local hotkey/PTT capture, Tier 1 `AT-SPI`/`DOM` resolution, crop-masking, and overlay rendering.
- **Zero-egress guarantee:** Zero audio clips, transcripts, screenshots, or clinical documents leave the clinic premises. No public cloud fallback exists unless explicitly enabled per request by an operator outside clinical sessions.

### Danish & EU Legal Compliance Notes

*Verified against WisdomVault primary legal texts on 2026-12-30 (this is engineering compliance mapping, not formal legal advice — obtain clinic DPO/legal sign-off before production clinical rollout):*

| Instrument | Citation / Provisions | Operational Requirement for Paratype / Speech Server |
|---|---|---|
| **Sundhedsloven** | **`LBK nr. 896 af 05/10/2026`** *(verified in WisdomVault; supersedes `LBK nr. 275 af 12/03/2025` — earlier `LBK nr. 247/2024` consolidation is superseded)* | Patient confidentiality & lawful health-sector processing; re-verify live consolidation on `retsinformation.dk` prior to clinic deployment. |
| **Databeskyttelsesloven** | **§§ 7 & 10** | Strict basis for special-category (health) data and research/statistical processing safeguards. Staff speech-flywheel recordings must contain **zero PHI**. |
| **GDPR** | **`32016R0679`** — **Art. 5, 6, 9, 17, 25, 32** | Data minimization & purpose limitation (Art. 5), lawful basis (Art. 6), special-category prohibition/exceptions (Art. 9), **right to erasure** (Art. 17 → manifest-driven LoRA rebuilds in Section 3), privacy by design & default (Art. 25 → opt-in OFF, crop-only capture), technical security (Art. 32 → `0o700`/`0o600`, TLS/mTLS LAN, no egress). |
| **EU AI Act** | **`32024R1689` Art. 50** — **active since 2 Aug 2026; Art. 50(2) legacy grace expired 2 Dec 2026** | **Mandatory NOW** (not future work): machine-readable synthetic-audio marking and provenance. Preserve **PerTh** neural watermarks end-to-end (no destructive stripping/re-encoding) and attach `origin: "synthetic"` metadata on every `model_tts` artifact. |

### Research URLs Flagged for Verification

The following 3 upstream references were not returned verbatim as canonical URLs in search snippets during drafting and **must be verified before implementation** (Exit Gate 0d):

1. `Qwen3-VL-4B` official model card & license terms (`verify URL`).
2. `OmniParser V2` (`icon_detect_v3`) repository / model card (`verify URL`).
3. `OpenAI Skydive` announcement page — cited only for interaction-contract contrast (`verify URL`).

*(Already verified verbatim: Agent-S2 [arXiv:2504.00906](https://arxiv.org/abs/2504.00906), [simular-ai/Agent-S](https://github.com/simular-ai/Agent-S), ScreenSpot-Pro [arXiv:2504.07981](https://arxiv.org/abs/2504.07981).)*

---

## 3. End-to-End Dual-Side Speech Corpus Flywheel (`skelet.speech-corpus.v1.jsonl`)

Extend the existing opt-in local clip capture (`crates/paratype-app/src/recordings.rs`, `0o700` dir / `0o600` files) into a **dual-side** corpus contract covering both human dictation input and synthetic TTS output, with hard privacy and provenance separation.

### Pipeline Overview

```mermaid
flowchart LR
    STT["Staff PTT Dictation\n(opt-in OFF by default,\nzero PHI, no voiceprint)"] --> S["Local Vault\n0o700 dir / 0o600 files\nskelet.speech-corpus.v1.jsonl"]
    TTS["Chatterbox TTS Output\n(origin: synthetic,\nPerTh watermark preserved)"] --> S
    S --> E["scripts/eval_personal_clips.py\n(deterministic stdlib harness)"]
    S --> L["Labilify Offline Curation\n(PHI check, redaction,\nprovenance validation)"]
    L --> M["Versioned Training Manifest\n(append/delete records)"]
    M --> R["Manifest-Driven Rebuild\nDanish ASR & App-Control LoRA"]
    R --> G["factory/gate.py\n(anti-regression gate)"]
```

### Dual-Side Record Contract (`skelet.speech-corpus.v1.jsonl`)

1. **`direction: "user_stt"` (staff dictation only):**
   - **Opt-in OFF by default**; Push-To-Talk (PTT) clips only (never ambient/always-on capture).
   - **Zero PHI** — staff must review/exclude any clip referencing patients, CPR numbers, diagnoses, or private identifiers before curation.
   - **No speaker-ID biometric templates** — do not extract, store, or index voiceprints or speaker embeddings (GDPR Art. 9).
2. **`direction: "model_tts"` (synthetic speech only):**
   - Must carry **`origin: "synthetic"`** and preserve the embedded **PerTh watermark** verbatim (`watermark: "perth-v1"`, `watermark_verified: true`) per EU AI Act `32024R1689` Art. 50.
   - Useful for TTS quality audits, pronunciation regression tests, and synthetic noise/loop stress testing without ever mixing unlabelled synthetic audio into human ASR training splits.

Illustrative JSONL records (synthetic placeholders only):

```json
{"schema":"skelet.speech-corpus.v1","id":"clip-0001","direction":"user_stt","origin":"human_staff_ptt","lang":"da","audio_rel":"clips/clip-0001.wav","heard":"...","typed":"...","said":"...","phi_reviewed":true,"biometric_template":false,"consent_scope":"local_eval_lora","created_at":"2026-12-30T10:00:00Z"}
{"schema":"skelet.speech-corpus.v1","id":"tts-0001","direction":"model_tts","origin":"synthetic","lang":"da","audio_rel":"tts/tts-0001.wav","text":"...","engine":"chatterbox-multilingual","license":"MIT","watermark":"perth-v1","watermark_verified":true,"created_at":"2026-12-30T10:05:00Z"}
```

### Real GDPR Art. 17 Erasure via Manifest-Driven Rebuilds

Deleting a clip from disk alone does **not** erase its influence from a fine-tuned model weight. Therefore:
- Every LoRA adapter (Danish ASR correction, intent parsing, routine app guidance) must record the exact SHA-256 of the **curated training manifest** it was built from.
- On an erasure request (GDPR Art. 17), delete the source audio/JSONL record, remove its ID from the manifest, invalidate derived shards, and **rebuild the affected LoRA adapter from the clean manifest** — never claim "machine unlearning" on stale checkpoints.

### Honest Cost & Capability Boundary

- **Where small fine-tuned specialists win:** Danish/mixed DA+EN domain ASR (dental/clinic vocabulary, tool commands), short intent parsing, and routine app-guidance hints — slashing latency, VRAM, and operating cost with fully local execution.
- **Where they do NOT replace larger models:** Complex, open-ended clinical or multi-step reasoning remains explicitly **opt-in** on separately authorized compute and must never be silently delegated to a small LoRA adapter or an unapproved cloud API.

---

## 4. Staged Exit Gates (Before Writing Any v2 Rust/Python Code)

These gates extend **Stage 0** of [2026-12-28-paratype-v2-voice-screen-agent.md](2026-12-28-paratype-v2-voice-screen-agent.md). **Zero v2 screen-capture, TTS-server, or GUI-actuation code merges until all five pass:**

| Gate | Requirement | Verification Artifact / Command |
|---|---|---|
| **0a — Dictation Baseline** | `>= 100` real corrected local `user_stt` dictation pairs scored through `scripts/eval_personal_clips.py` / `paratype replay` with zero loops and zero KDE Wayland focus regressions. **Cohere Transcribe 2 / Nano explicitly excluded** from Danish candidates. | Local eval summary (untracked), `python3 scripts/verify_theme.py --all`. |
| **0b — Legal & Provenance Sign-Off** | Written checklist confirming `LBK nr. 896/2026` (current revision re-checked), `databeskyttelsesloven` §§ 7 & 10, GDPR `32016R0679` (Art. 5, 6, 9, 17, 25, 32), and EU AI Act `32024R1689` Art. 50 compliance; DPO/owner sign-off for any clinic LAN test. PerTh watermark detection verified after WAV/OGG/MP3 round-trip. | Signed checklist note + PerTh round-trip check log. |
| **0c — Hybrid Grounding & VRAM Proof** | Measure Tier 1 `AT-SPI` / `DOM` / IPC resolution rate & `< 50 ms` p95 latency on target KDE Plasma Wayland apps. Benchmark concurrent RTX 4060 Ti 16 GB VRAM peak with `faster-whisper large-v3-turbo INT8` + `Qwen3-VL-4B Q4` (on-demand) + `Chatterbox Multilingual` (`<= 12 GB` peak, `>= 4 GB` headroom). | Benchmark report in `docs/reports/` (no screenshots or PHI). |
| **0d — License & URL Hygiene** | Resolve all 3 **`verify URL`** items above against primary sources; confirm license compatibility (MIT / Apache-2.0 / CoRal OpenRAIL-D boundaries; zero AGPL/GPL static deps); update `docs/NOTICES.md` before adopting any new model or library. | Updated `docs/NOTICES.md` + `./scripts/public-release-preflight.sh`. |
| **0e — Safety Contract Test Spec** | Written verification spec for (i) out-of-band double-`Esc` kill switch, (ii) physical cursor-move takeback, (iii) non-destructive pre-click annotation preview, and (iv) crop-only exclusion masks covering patient-chart panes and password fields, plus manifest-driven Art. 17 LoRA rebuild drill. | Test spec committed under `docs/plans/` before Stage 1/2 code begins. |

---

## References & Attribution

- **Inspired by / Cross-linked:**
  - Parent plan: [2026-12-28-paratype-v2-voice-screen-agent.md](2026-12-28-paratype-v2-voice-screen-agent.md)
  - Agent-S2 (*Mixture-of-Grounding*): [arXiv:2504.00906](https://arxiv.org/abs/2504.00906), [simular-ai/Agent-S](https://github.com/simular-ai/Agent-S)
  - ScreenSpot-Pro benchmark: [arXiv:2504.07981](https://arxiv.org/abs/2504.07981)
  - `UI-TARS-1.5-7B` (`ByteDance-Seed/UI-TARS-1.5-7B`), `Qwen3-VL-4B` (`verify URL`), `OmniParser V2` / `icon_detect_v3` (MIT, `verify URL`), OpenAI Skydive (`verify URL`)
  - `Chatterbox Multilingual` & `resemble-perth` watermark (Resemble AI, MIT)
  - `Cohere Transcribe / Transcribe 2` (Cohere Labs, Apache-2.0 — disqualified for Danish)
  - Existing repo harness: [scripts/eval_personal_clips.py](../../scripts/eval_personal_clips.py) (MIT)
