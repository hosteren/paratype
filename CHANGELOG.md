# Changelog

Versions follow [semantic versioning](https://semver.org). Before 1.0, settings
and command output may change between minor versions.

## 0.1.0 - 2026-12-15

First public release. Source only: build it with `scripts/install.sh`.

- Local speech recognition with Parakeet or Whisper models, or any
  OpenAI-compatible voice API as an explicit choice.
- Optional cleanup by a local model or an OpenAI-compatible server.
- Floating HUD that keeps keyboard focus where it was (layer-shell compositors),
  with six themes and a one-file theme format.
- Hold-to-talk or toggle hotkey, or `paratype toggle` with no keyboard access.
- Command line for scripts and agents, with `--json`.
- Opt-in recordings with replay and word-error-rate scoring.
