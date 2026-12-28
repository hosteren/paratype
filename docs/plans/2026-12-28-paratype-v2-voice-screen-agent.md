# Paratype v2 Plan: Voice-Reactive Screen-Aware Agent (Linux / Wayland)

- **Date:** 2026-12-28
- **Status:** Proposed
- **Owner repo:** `paratype`
- **Scope:** Prove every v1 surface through real dictation dogfooding first, then evolve Paratype into a staged, local-first, voice-reactive screen-aware assistant for Linux/Wayland (KDE Plasma) with hard human-override safety guarantees.

## Context & External References

Paratype v1 already owns the hardest Linux desktop primitives:
- Low-latency local speech capture and recognition (Parakeet / Whisper GGML on CPU with 0 MB VRAM).
- A zero-focus `gtk4-layer-shell` overlay (`KeyboardMode::None`, clickable pointer controls without stealing Wayland focus from the active window).
- Opt-in local audio/transcript pairing (`crates/paratype-app/src/recordings.rs`, `0o700` dir / `0o600` files, max 1000 clips, never sent anywhere).
- Deterministic anti-regression evaluation (`factory/gate.py`) and zero-dependency theme verification (`scripts/verify_theme.py`).

Two external developments directly shape v2's interaction model and open-weight stack:

1. **OpenAI Skydive** (released Dec 14, 2026) demonstrates the interaction contract that makes voice + screen assistance feel calm rather than alarming:
   - A compact full-duplex live stream capsule instead of a full-screen chat window.
   - Visible cursor intent and non-destructive on-screen annotations before any click or edit happens.
   - **Instant human mouse override** — touching the pointer immediately takes control back from the agent.
   - **Double-`Esc` global kill switch** — unconditional emergency halt regardless of active window or model state.
2. **Open-weight GUI grounding models** make a local-first Linux equivalent realistic without sending continuous desktop frames to a closed cloud API:
   - **UI-TARS-1.5 / UI-TARS-2** — end-to-end GUI perception, reasoning, and coordinate grounding.
   - **Qwen2.5-VL / Qwen3-VL** — strong general multimodal screenshot understanding with permissive deployment options.
   - **OmniParser V2** — lightweight screen element / icon bounding-box parsing to pair with structured accessibility trees.
   - **OS-Atlas / GroundNext** — dedicated GUI grounding backbones tuned for cross-platform element localization.

No cloud dependency is assumed. Every v2 capability must work with local or operator-configured endpoints, with remote frame upload strictly opt-in.

## "Every Part Proves Its Worth" — v1 Pruning & Dogfooding Checklist

Before adding screen capture or GUI actuation, every existing v1 subsystem earns its keep on real daily dictation:

| Component | Repo Path | Keep / Prune Criterion |
|---|---|---|
| Opt-in recording capture | `crates/paratype-app/src/recordings.rs` | Keep if real `said` / `heard` / `typed` pairs are actively reviewed (`paratype recordings review`) and replayed (`paratype replay`). |
| Model factory gate | `factory/gate.py` | Keep; refuses regressions per language, loops, and changed eval sets. |
| Zero-dep theme verifier | `scripts/verify_theme.py` | Keep; validates all `themes/*.toml`, `BUILTIN` parity, WCAG/APCA contrast, state distinctness, and voice reactivity without `libgtk-4-dev`. |
| Cleanup round-trip verifier | `flow_verify` (`config.rs`, `pipeline.rs`) | Keep default-OFF until Phase 3 latency/catch-rate acceptance is logged in `docs/BENCHMARKS.md`. |
| Multi-theme built-ins | `themes/*.toml`, `crates/paratype-app/src/theme.rs` | Keep themes that are distinct, readable, and exercised via `verify_theme.py`; retire unused duplicates only when dogfooding confirms zero usage. |
| Unused prompts / flags / legacy helpers | `prompts/`, `scripts/`, `crates/*` | Do **not** delete speculatively. Mark candidates during dogfooding and remove only after confirming zero callers, zero doc claims, and green CI. |

**Rule:** A feature moves to v2 only after v1 dictation is quiet, accurate, and boringly reliable on the operator's primary Wayland session.

## Staged Roadmap

### Stage 0 — v1 Dictation Dogfooding & Data Flywheel

**Goal:** Turn daily dictation into verified local eval pairs before widening scope.

- Turn on opt-in recording capture in **Settings → Advanced** during real writing/coding sessions.
- Review and correct `said` fields in stored `.json` notes (`0o600` local files only).
- Export curated, anonymized/consented `(wav, heard, typed, said)` pairs to a **Labilify `speech` ingester** (offline local path only; never tracked in git, never auto-uploaded).
- Evaluate a shared **Cohere Transcribe 2 Nano** module alongside Parakeet/Whisper behind `factory/gate.py` so any engine swap must beat existing parents on both Danish and English with zero loops.
- **Exit gate:** >= 100 real corrected dictation pairs scored through `paratype replay`; zero focus-steal regressions on KDE Plasma Wayland; all themes pass `scripts/verify_theme.py --all`.

### Stage 1 — Read-Only Screen Context & Layer-Shell Annotation Overlay

**Goal:** Let the user speak about what is on screen ("explain this error", "highlight the submit button") with **zero input injection** and **zero focus stealing**.

- **Capture (read-only):**
  - Screenshot / live frame via `xdg-desktop-portal` ScreenCast (respecting Wayland compositor consent dialogs; never bypassing portal permission checks).
  - Structural tree enrichment via **AT-SPI** (`org.a11y.atspi`) to avoid vision-only guesswork on native GTK/Qt/browser controls.
- **Visual grounding (local-first):**
  - Combine AT-SPI element bounds with an optional local grounding pass (**OmniParser V2**, **Qwen2.5-VL/Qwen3-VL**, **UI-TARS-1.5/2**, or **OS-Atlas/GroundNext**).
  - Keep inference loopback-only (`127.0.0.1`) or explicit opt-in remote with visible indicator in the capsule.
- **Overlay UI (`gtk4-layer-shell`):**
  - Extend the existing non-focus-stealing layer-shell pill into a full-duplex **voice + screen capsule** styled with the active Paratype theme (Solar Vellum / Admiralty Sonar / Atelier Quill).
  - Draw click-through **highlight rectangles, callout pins, and target reticle previews** on a separate transparent layer surface with empty input region so clicks pass straight to the user's app.
  - Reuse the 5-state visual grammar (`ready`, `listening`, `thinking`, `done`, `error`) so colorblind and low-vision users can read agent state at a glance without reading prose.
- **Telemetry:**
  - Extend structured `[paratype]` stderr logs with capture latency, portal grant status, grounding model/latency, and overlay element count (never log raw screenshots or sensitive text).
- **Exit gate:** End-to-end voice query → screen capture → grounded highlight renders accurately on KDE Plasma Wayland without stealing keyboard or pointer focus; zero mutations executed.

### Stage 2 — Explicitly Gated Action Execution

**Goal:** Allow optional, user-confirmed GUI actions with Skydive-class interruptibility.

- **Action backend:**
  - Prefer **AT-SPI semantic actions** (activate, focus, set text) where exposed; fall back to `ydotool` (`/dev/uinput`) coordinate clicks and typing only when confirmed.
  - Show a visible **pre-action target cursor + label** on the annotation overlay before clicking or typing (never teleport silently).
- **Hard safety invariants:**
  1. **Default OFF:** Action execution requires explicit opt-in per session (read-only Stage 1 remains the default).
  2. **Instant human mouse override:** Any physical pointer movement/click detected outside the capsule cancels the active action plan immediately and yields control back to the user.
  3. **Double-`Esc` kill switch:** Two quick `Esc` presses unconditionally abort capture, grounding, and queued actions, clearing the overlay immediately.
  4. **Action budget & allowlist:** Single-step confirm mode first; no silent loops, no password-field interaction, no shell execution without explicit confirmation.
  5. **Opt-in trajectory export:** When explicitly enabled, save local `(screenshot_hash, voice_prompt, grounded_box, action, outcome)` JSONL trajectories (redacted / `0o600`) for offline evaluation and import into **Labilify**.
- **Exit gate:** Simulated pointer override and double-`Esc` tests pass with zero stray keystrokes/clicks; action plans halt cleanly if the window title or geometry changes before execution.

## Linux / Wayland (KDE Plasma) Specifics

| Concern | Planned Approach |
|---|---|
| Screen capture consent | `xdg-desktop-portal` ScreenCast API (standard KDE Portal dialog; never scrape raw DRM/KWin internals). |
| Non-focus-stealing overlays | `gtk4-layer-shell` with `KeyboardMode::None` (preserving the existing KWin clickability invariant: do not set `focusable(false)` on interactive capsule buttons). |
| Click-through annotations | Separate transparent layer-shell surface with an empty Wayland input region so highlights never block user clicks. |
| Accessibility grounding | AT-SPI over session D-Bus first; fall back to local VLM/grounding bounding boxes where AT-SPI is sparse (canvas apps, games, unlabelled toolbars). |
| Input injection | Reuse `ydotool` (`/dev/uinput`, existing udev rule documented in `README.md`) plus AT-SPI actions where available. |
| Kill switch & override | Listen for double-`Esc` and pointer delta via compositor-sanctioned channels without silently escalating privileges; keep the `paratype toggle` / shortcut path available for least-privilege setups. |

## Non-Goals & Privacy Boundaries

- No background screen recording when idle or outside an explicit user-triggered capsule session.
- No hidden cloud upload of screenshots, audio, or accessibility trees; loopback `127.0.0.1` by default, remote endpoints require explicit opt-in and visible state.
- No binding of local helper servers to `0.0.0.0`.
- No bypassing Wayland portal prompts, CAPTCHAs, or desktop permission dialogs.
- No GPL-only static dependencies in the core workspace (`LICENSE` remains MIT).

## Risks & Open Questions

1. **Latency vs. accuracy on local hardware:** Pairing AT-SPI + OmniParser V2 may hit sub-second read-only highlighting while heavier UI-TARS/Qwen-VL models compete for GPU VRAM with local Flow cleanup. Benchmark VRAM and p95 latency before picking defaults.
2. **Global double-`Esc` without `input` group:** On Wayland, observing double-`Esc` when Paratype does not hold focus requires either the optional `input` group (same tradeoff as hold-to-talk) or a KDE global shortcut bound to a `paratype halt` D-Bus command. Offer both clearly in Settings and `docs/TRUST.md`.
3. **Overlay DPI / multi-monitor coordinate mapping:** Scale factors and negative monitor offsets on KDE Plasma Wayland must be verified with synthetic calibration targets before Stage 2 clicks anything.
4. **Data hygiene for trajectory exports:** Screenshots often contain tokens or private messages; Stage 2 exports must default OFF and require explicit per-session review before ingestion into Labilify.
