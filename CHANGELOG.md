# Changelog

Versions follow [semantic versioning](https://semver.org). Before 1.0, settings
and command output may change between minor versions.

## Unreleased

- Words learned from your corrections no longer keep the full stop that ended the sentence.
- A long sentence that takes something back ("milk and bread, forget the bread, we have some")
  keeps its short, correct result instead of falling back to everything that was said.
- Code mode writes a spoken "dash" in names and short options (`web-client`, `-b`). Concise mode
  keeps "could" and "maybe" instead of turning a suggestion into a decision.
- **Faster dictation where numbers use a decimal comma** (Danish, German, French and more):
  Parakeet models transcribed every recording twice there, because the first result
  could not be read. The spare guesses used to correct words now work there too.
- Letting go of the key stops the live preview at once, so it no longer delays the final text
  (Parakeet models on the processor).
- The log shows `wait=` next to `stt=`: time spent before and around the transcription itself.
- **A profile for each language:** a speech profile can use a local model or a server, with its own
  language. Switch by clicking its name on the bar, or with `paratype profile next`. A switch
  while you are talking waits until you stop.
- **Danish without a graphics card:** `scripts/setup-models.sh --pianissimo-da` downloads Pianissimo by Klang.
- `paratype doctor` checks the model Paratype will really use, also when it is not the starter model.
- `transcribe --model` and `replay <model>` always run on this computer, also when a server is in use.
- Themes can draw pictures and motion: bars, rings, meters, stars, light beams and
  pixel art, with a different look for ready, listening, thinking, done and error,
  and their own words. Still data only, so a shared theme cannot run code.
- New theme **Moo-F-O**, and `paratype theme new` and `theme add`. `theme preview`
  shows every state with `--state all` and follows the file as you save it.
- Dictating into a terminal works where Paratype has to paste (KDE and GNOME
  Wayland, and long text elsewhere): it presses Shift+Insert instead of Ctrl+V.
- Cleanup keeps dictated questions and requests as text instead of answering them,
  and handles more spoken corrections.
- **Describe a look:** type a sentence in Settings and your own cleanup model makes three
  themes to try on. Also `paratype theme describe`.
- **Settings** has a new layout: a sidebar, a "?" on what needs explaining, moving
  pictures of every theme, and rarely used options under Advanced.
- **Prompts** can be read, changed and tried out in Settings. Your changes live in
  `~/.config/paratype/prompts.toml`; what you leave alone follows new versions.
- **Cloud models** for speech and cleanup: choose a provider, paste a key, pick from the
  models it offers, and test it. Works with models that always think.
- Music and video pause while you dictate and continue afterwards, also when a Bluetooth
  headset switches to call mode. Turn it off in Settings → General.
- If the chosen microphone is not connected, the bar names the one used instead. With a
  Bluetooth headset that is switched off, dictation now falls back to the default microphone
  instead of failing, and saving Settings no longer forgets the missing one.
- When cleanup on a server fails, the bar says why.
- Models leave memory after 10 minutes without a dictation and load again while you
  speak. Change it in Settings → Advanced, or set `unload_after_mins` to `0`.
- Ternary Bonsai 4B and 9B run several times faster on Vulkan.
- A new benchmark compares cleanup models and prompts with the app's own code
  (`paratype clean`, `scripts/bench-cleanup.py`), with every answer in the repo.
- A Bluetooth headset returns to music mode as soon as you stop talking when
  **Keep the Bluetooth mic open** is off. It used to stay in call mode for a minute.

## 0.1.0 - 2026-12-15

Security: a scan of the code before release found 19 issues, now fixed except
where noted. Model files can no longer make the speech or cleanup engines write or
read out of bounds through header values; typed text goes to `xdotool`, `wtype`
and `ydotool` on stdin, tabs become spaces, and `ydotool` escapes are off; text
from servers, notes and theme files is stripped of terminal escapes before it is
printed. Not changed: the "auto" cleanup backend still tries `127.0.0.1:8080`;
`docs/TRUST.md` says what that means on a shared machine. The scan did not follow
72 of the places its researchers noted, and it read the code without running it.

First public release. Source only: build it with `scripts/install.sh`.

- Local speech recognition with Parakeet or Whisper models, or any
  OpenAI-compatible voice API as an explicit choice.
- Optional cleanup by a local model or an OpenAI-compatible server.
- Floating HUD that keeps keyboard focus where it was (layer-shell compositors),
  with six themes and a one-file theme format.
- Hold-to-talk or toggle hotkey, or `paratype toggle` with no keyboard access.
- Command line for scripts and agents, with `--json`.
- Opt-in recordings with replay and word-error-rate scoring.
