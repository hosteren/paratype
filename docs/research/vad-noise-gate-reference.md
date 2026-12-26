> **Provenance:** Archived reference salvaged from superseded `voice2input` (`docs/vad-noise-gate-2026-11-08.md`) on 2026-12-26 before local deletion.

# Adaptive VAD noise gate (2026-11-08)

> **Why this exists:** AGENTS.md §8 — "VAD (Voice Activity Detection)
> threshold must be tuned to prevent background room noise from triggering
> hallucinated transcriptions." The WebRTC VAD alone calls *any* sustained
> sound "speech", so a fan, a fridge or traffic opened an utterance and
> Whisper happily "transcribed" it into a sentence that was never said.

## What it does

`VadGate` (in `vad.py`) layers an ambient-noise estimate on top of the
WebRTC verdict. Three moving parts:

| Piece | Where | What it does |
| --- | --- | --- |
| `frame_dbfs()` | `vad.py` | RMS level of one 30 ms frame in dBFS, clamped to −120 dBFS so arithmetic never sees `-inf`. |
| `NoiseFloorTracker` | `vad.py` | Asymmetric EMA of the room level in dBFS (slow up, fast down, clamped to −90…−15 dBFS). |
| Onset veto | `VadGate._process_frame` | A WebRTC "speech" frame only opens an utterance if `frame_db ≥ noise_floor + noise_margin_db`. |

Default tuning: `noise_margin_db = 9 dB`, `noise_floor_start_dbfs = −45 dBFS`,
attack 0.02/frame (~1.5 s), release 0.25/frame (~0.3 s).

Two deliberate design choices:

1. **The prior starts strict, not permissive.** −45 dBFS is a loud-ish indoor
   room. If the room is quieter the fast release drops the estimate within
   ~300 ms, before the user's first word; a too-low prior would instead let
   room noise open utterances until the EMA climbed to meet it.
2. **Only onset is gated.** Once an utterance is open, WebRTC + the silence
   timeout decide when it ends, so a quiet tail is never clipped mid-sentence.

The estimate is fed by every frame the gate does *not* accept as speech,
outside an utterance — including vetoed frames. That is what lets the gate
converge on a sound WebRTC keeps mislabelling as speech (a fan keeps getting
vetoed, the floor rises toward it, and the false onset never returns).

## Settings (Settings ▸ Audio)

| Control | QSettings key | Meaning |
| --- | --- | --- |
| Noise rejection | `streaming/noise_margin_db` | dB above the ambient floor required to start an utterance. Raise in a noisy room, lower if quiet speech is missed. Read through `app.read_noise_margin` and clamped to 0…30 dB, so a hand-edited/corrupt value cannot crash Settings. |
| Ambient noise meter | `streaming/noise_floor_dbfs` | Last measured room floor (dBFS), clamped to −90…−15 dBFS by `app.read_noise_floor` / `_clamp_noise_floor`. Seeds `noise_floor_start_dbfs` on the next recording. Absent until "Measure ambient noise" is used. |

"Measure ambient noise" records ~1.5 s from the selected input device
(`app.capture_ambient_audio`) and scores it with
`vad.measure_ambient_floor()` (median of per-frame dBFS, so a cough does not
skew it). The result is clamped to the range the gate accepts, shown on the
meter, and persisted by `save_settings()`; a muted capture (which measures
−120 dBFS) is labelled "(outside the measurable range, clamped to −90 dBFS)"
so the status text never advertises a threshold the gate will not use. A
failed capture is reported in the dialog and logged, and nothing is
persisted.

## Logging (why the diagnostics are visible)

`app.configure_logging()` runs once from the entry point
(`if __name__ == '__main__'`). It sets the root logger level and installs a
single stdout handler using `%(asctime)s %(levelname)s %(name)s: %(message)s`.
Without it, Python's last-resort handler prints WARNING+ only and every
INFO/DEBUG line below is silently dropped. The handler is tracked in
`app._LOG_HANDLER`, so repeat calls never stack duplicate output.

- Default level: **INFO** — the once-per-session gate-ready line is visible.
- Per-frame detail: start the app as
  `LOGLEVEL=DEBUG .venv/bin/python app.py` (or `LOGLEVEL=DEBUG uv run python app.py`).

Tuning guidance: speech at conversational volume sits ~15–25 dB above a quiet
room. If noise still opens utterances, measure the room and/or raise the
margin by 3 dB; if quiet speech is missed, lower it by 3 dB.

## Data flow

```
sounddevice callback ─► AudioRecorder._stream_buffer
                                   │
                        _drain_gate()  (recorder thread)
                                   │
                    VadGate.feed(chunk) ─► _process_frame()
                                   │            ├─ webrtcvad.is_speech()
                                   │            ├─ frame_dbfs()  ─► NoiseFloorTracker
                                   │            └─ onset veto (floor + margin)
                                   ▼
                    utterance / preview Qt signals ─► TranscriptionWorker
```

`MainWindow._vad_stream_settings()` builds the gate kwargs from QSettings and
`setup_audio_recorder()` / `show_settings()` pass them as
`AudioRecorder(stream_settings=...)`; `load_settings()` rebuilds the recorder
when those values changed while the app was running.

## How to debug

1. **"Whisper transcribed the room noise."** Look for the gate's own log line:
   `Streaming VAD gate ready: {...}` at INFO (once per session) and
   `VAD finalized N utterance(s); gate={...}` at DEBUG. Start the app with
   `LOGLEVEL=DEBUG` to see the DEBUG lines (see §Logging above). `noise_floor_db`,
   `speech_threshold_db` and `last_frame_db` tell you whether the room was
   louder than the gate believed. Vetoed onsets are logged at DEBUG:
   `VAD onset vetoed: frame=… floor=… margin=… required=…`.
2. **"My quiet speech is ignored."** Compare `last_frame_db` with
   `speech_threshold_db`; if they are within a few dB, lower the margin (or
   the stored floor is stale — re-measure).
3. **Reproduce without a microphone:** feed synthetic audio through the gate
   in a REPL — `tests/test_vad_noise.py` does exactly this, e.g.
   `test_default_prior_rejects_a_loud_fan_from_the_first_frame` and
   `test_real_vad_low_level_tone_in_a_noisy_room_does_not_open_an_utterance`.
   Run one: `.venv/bin/python -m pytest tests/test_vad_noise.py -k fan -v`.
   The evidence run for this change used the real WebRTC backend on a
   −37 dBFS 180 Hz hum (legacy gate: 1 utterance / 3.0 s; adaptive gate: 0
   utterances) and on −18 dBFS speech-like audio (adaptive gate: 1 utterance,
   1.33 s).

## Tests

- `tests/test_vad_noise.py` — level maths, tracker smoothing/clamping,
  `measure_ambient_floor`, onset veto, margin configurability, adaptation,
  "veto is onset-only", opt-out, stats, seeded floor, real-WebRTC smoke.
- `tests/test_vad_settings.py` — dialog persistence, calibration success and
  failure paths (incl. an unmeasurable/muted room being clamped and labelled),
  corrupt stored margin/floor values, MainWindow → recorder → gate plumbing,
  end-to-end fan-vs-speech through `AudioRecorder`.
- `tests/test_logging_config.py` — `configure_logging()` level/`LOGLEVEL`
  resolution, idempotence, and that the gate's INFO/DEBUG diagnostics reach
  the configured stream.
- `tests/test_vad.py` — segmentation mechanics; its `feed_frames` helper feeds
  speech-level audio (0.3 FS) because a fake VAD claiming speech on digital
  silence is now correctly vetoed.

Run everything with `.venv/bin/python -m pytest tests/` (`uv run pytest`
re-resolves the lockfile and fails offline; see TEST_RUN.md).

## Known limitations

- A room that is *continuously* louder than −45 dBFS **and** that WebRTC calls
  speech is refused from frame 1 only because of the conservative prior; the
  floor then converges upward. Rooms louder than the prior's assumption are
  best calibrated once with "Measure ambient noise".
- The veto is level-based, not spectral: a stationary sound as loud as speech
  (a power drill at the mic) can still open an utterance. The margin knob is
  the escape hatch.
- The estimation assumes the ambient noise is stationary over seconds. A TV
  playing dialogue is indistinguishable from the user talking — no VAD solves
  that.
