# Personal Voice Calibration & ASR↔LLM Cooperation

This guide covers Paratype's word-confidence & dual-ASR cooperation features and the local calibration harness (`scripts/calibrate_voice.py`) that benchmarks every cached model against **your own voice**.

## ASR ↔ LLM Cooperation Upgrades

All three upgrades are backwards-compatible and default to off in `config.toml` (`[flow]`), so existing setups keep identical behavior until you enable them:

1. **Word-level confidence hints (`confidence_hints = true`, `low_conf_threshold = 0.65`)**
   - `paratype_core_transcribe_pcm_words_json` extracts per-word minimum token probability from both **Parakeet** (`max_prob_conf`) and **Whisper** (`whisper_full_get_token_data().p`).
   - Low-confidence words are passed to Flow inside `<uncertain>...</uncertain>` tags so the LLM focuses word-choice repairs there instead of rewriting high-confidence words.
2. **Adaptive confidence gating (`adaptive_gating = true`, `adaptive_min_conf = 0.90`)**
   - Skips Flow LLM latency and hallucination risk in `Clean` mode when average and minimum word confidence are high and the utterance contains no fillers, self-correction cues, phonetic hints, or competing hypotheses.
3. **Cross-architecture dual-ASR consensus (`secondary_asr_model = "..."`, `consensus_conf_threshold = 0.85`)**
   - Keeps a secondary local ASR engine warm in memory (for example, CPU Parakeet/Pianissimo paired with GPU Whisper).
   - When primary `min_conf < consensus_conf_threshold` (or threshold is `0.0` to always run), the secondary model transcribes the same audio and supplies a second independent hypothesis for Flow to arbitrate.
4. **Word-level ROVER puzzle alignment (`rover_alignment = true` / `paratype clean --rover`)**
   - Aligns 2+ ASR hypotheses word-by-word against hypothesis 0 using Levenshtein DP, locks consensus words, and shows `[opt1 | opt2]` only where hypotheses disagree so small local cleanup models can arbitrate focused choices.
   - Any stray `[opt1 | opt2]` markup left by the LLM is collapsed to its first option before output.
5. **Whisper silence padding (`PARATYPE_WHISPER_PAD_MS`, default `0` / opt-in)**
   - Setting e.g. `PARATYPE_WHISPER_PAD_MS=250` prepends `pad_ms` and appends `pad_ms + 100` ms of zero silence before `whisper_full`. Kept off by default because live prompted dictation (`initial_prompt`) scored better unpadded on real clips (`2.79%` vs `5.03%` DA, `4.49%` vs `5.53%` all-53 intended WER), while unprompted CLI runs (`paratype transcribe --words`) can benefit from padding on clipped Bluetooth mics. Parakeet paths are unaffected.

## Six-Step Personal Calibration Workflow

All private recordings, manifests, judge caches, and reports stay strictly under `~/.local/share/paratype/calibration/` (`0700` dirs, `0600` files).

### 1. Record or ingest your voice set

```bash
# Guided 25-clip calibration set (15 dev + 10 holdout across da, en, mix, messy, code)
scripts/calibrate_voice.py record --freeform 4

# Or import existing daily recordings from ~/.local/share/paratype/recordings/
scripts/calibrate_voice.py ingest
```

### 2. Draft and verify reference transcripts

```bash
# Option A (no API key): Antigravity CLI native audio (`agy` read_file on WAVs, batched)
scripts/calibrate_voice.py draft-refs --backend agy --model gemini-helium-medium --batch-size 6

# Option B: Direct Gemini Interactions API (store=false)
GEMINI_API_KEY=... scripts/calibrate_voice.py draft-refs --backend gemini --model gemini-helium

# Review and lock verified references locally
scripts/calibrate_voice.py review
```

You can also sample existing unverified daily recordings across short/medium/long durations:

```bash
scripts/calibrate_voice.py ingest --sample-unverified 24
```

### 3. Benchmark all local ASR × Cleanup LLM × cooperation variants

```bash
scripts/calibrate_voice.py bench
```

Stage A evaluates every cached ASR model on `verbatim_wer`, `intended_wer`, entity recall, repetition loops, latency p50/p95, RTF, and confidence calibration.
Stage B evaluates every cached Flow LLM × top ASR models × cooperation variants (`standard`, `confidence_hints`, `adaptive_gating`, `verify_diff`, `dual_asr_consensus`, and `calibrated` when tuned).

### 4. Hybrid judge evaluation

```bash
# Option A: Blind Antigravity CLI native audio judge (listens to WAVs directly)
scripts/calibrate_voice.py judge --backend agy --judge-model gemini-helium-medium --batch-size 6

# Option B: Independent Mistral Vibe text judge (cross-family jury, USD budget cap)
scripts/calibrate_voice.py judge --backend vibe --batch-size 8 --max-price 0.30

# Option C: Direct Gemini Interactions API (store=false)
GEMINI_API_KEY=... scripts/calibrate_voice.py judge --backend gemini --judge-model gemini-helium

# Option D: Completely offline deterministic scorecard
scripts/calibrate_voice.py judge --offline-only
```

### 5. Tune on `dev` and gate on untouched `holdout`

```bash
scripts/calibrate_voice.py tune
```

`tune` mines recurring `heard => intended` substitutions (filtering stopwords), recommends `min_peak_rms` and `adaptive_min_conf`, writes `~/.local/share/paratype/calibration/tuned/tuned_overlay.toml`, and produces `report.md` with a **PASS/FAIL** holdout gate verdict.

### 6. Apply (explicit opt-in)

```bash
scripts/calibrate_voice.py apply --yes
```

Creates a `.bak` backup of `~/.config/paratype/config.toml` before you merge the tuned settings and restart Paratype.

## Privacy Boundaries

- **Local by default:** `record`, `ingest`, `review`, `bench`, `judge --offline-only`, and `tune` never touch the network.
- **Opt-in Gemini calls:** `draft-refs` and `judge` (without `--offline-only`) send audio WAVs only when you explicitly invoke them with `GEMINI_API_KEY`, use the Interactions API with `store: false`, and reject deprecated `gemini-2.5-*` / `2.0-*` / `1.5-*` model names.
