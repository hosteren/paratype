# Paratype

[![ci](https://github.com/hosteren/paratype/actions/workflows/ci.yml/badge.svg)](https://github.com/hosteren/paratype/actions/workflows/ci.yml) [![security-gate](https://github.com/hosteren/paratype/actions/workflows/security-gate.yml/badge.svg)](https://github.com/hosteren/paratype/actions/workflows/security-gate.yml)

Local-first voice dictation for Linux, Wayland and X11. Hold **Alt+Super**, speak, release: the text lands in the window you were already in.

Rust + C++17/GGML + GTK4. Speech is recognised on your machine by default; a remote voice API is an explicit opt-in.

![Six of the built-in HUD themes](docs/img/themes.png)

**Installing with an AI agent?** Give it this line:

> Install Paratype from https://github.com/hosteren/paratype by following INSTALL.md, and ask me before anything it says to ask about.

What it touches on your machine: [docs/TRUST.md](docs/TRUST.md).

## Features

- **Local speech recognition:** Parakeet and Whisper GGML engines in-process, no Python. The default model covers 25 European languages and runs on the CPU.
- **Or your own voice API:** any OpenAI-compatible `/v1/audio/transcriptions` endpoint, with URL and key.
- **Optional "Flow" cleanup:** a local LLM (or OpenAI-compatible chat endpoint) fixes punctuation and self-corrections. Off by default; if cleanup fails or optional verification (`flow_verify`) fails, you get the raw transcript.
- **Unified Models manager & personal voice calibration:** manage local and cloud Speech/Cleanup models in one **Settings → Models** tab (one-click SHA-256 downloads, `★` pinned quick-switch profiles), plus optional word-confidence hints, adaptive gating, dual-ASR ROVER alignment (`flow.rover_alignment`), and the local calibration suite ([docs/VOICE-CALIBRATION.md](docs/VOICE-CALIBRATION.md)).
- **Voice Rewrite Mode:** hold **Alt+Shift+Super** (or run `paratype rewrite`) with text selected to transform it by spoken instruction using local Flow or your configured endpoint.
- **Hybrid hotkey & soft sound cues:** choose Hold, Toggle, or Hybrid (short tap latches on/off, long hold stops on release), plus opt-in synthesized start/stop chimes.
- **Words, Voice Snippets & App Rules:** structured vocabulary, exact replacements, spoken snippets with `{{date}}` / `{{time}}` / `{{datetime}}` tokens, and opt-in per-app cleanup/profile rules.
- **Opt-in local history, stats & meeting mode:** private (`0600`) searchable history with re-paste, WPM/streak stats, inline correction learning, and bot-free dual-track PipeWire meeting transcripts (`paratype meet`).
- **Opt-in loopback local API:** optional `127.0.0.1:47733` HTTP server with `0600` `local-api.json` auto-discovery, live `/v1/streams` PCM input, and warm daemon model reuse (off by default).
- **Read-only stdio MCP server:** run `paratype mcp` so coding agents can search local meetings, history (when enabled), and `.ptnote` annotations with zero network ports or API keys.
- **Voice + Screen + Ink annotations:** run `paratype annotate` to capture a screen/window/region, draw vector marks while speaking, and emit an atomic `.ptnote` handoff bundle (`summary.md`, `annotation.json`, PNGs, WAV).
- **Re-paste & deterministic transforms:** press **Ctrl+Alt+V** (or `paratype repaste`) to re-paste the last dictation; apply ordered find/replace rules or an opt-in 500 ms stdin→stdout transform command.
- **Keeps your focus:** the floating HUD never takes keyboard focus on compositors with layer-shell.
- **Themes:** seven built in, from plain ink to a UFO that beams up a cow with your voice.
  [One safe file](docs/THEMES.md) sets colours, pixel art and motion, and your AI agent can write it.

## Quick start

### 1. Dependencies

Ubuntu 26.04 / Debian 13 (Ubuntu 24.04 does not package `gtk4-layer-shell`):

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build pkg-config curl \
  libasound2-dev libgtk-4-dev libgtk4-layer-shell-dev \
  wl-clipboard wtype ydotool xsel xdotool
```

Arch / CachyOS:

```bash
sudo pacman -S --needed base-devel cmake ninja pkgconf alsa-lib gtk4 \
  gtk4-layer-shell rust wl-clipboard wtype ydotool
```

Rust 1.88 or newer is required. If your distribution's is older, use [rustup](https://rustup.rs).

### 2. Build, install, download a model

```bash
git clone https://github.com/hosteren/paratype && cd paratype
scripts/install.sh                  # installs to ~/.local
scripts/install.sh --autostart      # also start it when you log in (options combine: --vulkan --autostart)
scripts/setup-models.sh --starter   # ~740 MB, checksum verified
```

**Mostly dictating in Danish?** Add `scripts/setup-models.sh --pianissimo-da` (~740 MB, no graphics card needed).
[Pianissimo](https://huggingface.co/KlangAI/pianissimo-da) by Klang gets 7.5% of the words wrong in our Danish test, where the
starter model gets 18.6% wrong (Klang also trained on FLEURS, where that test comes from, so the real gap may be smaller). It is Danish only, so keep the starter for other languages and
[switch between them](#a-profile-for-each-language). Restart Paratype, then choose **DA·Pianissimo** in Settings → Models.

After changing the code or pulling a new version, `scripts/rebuild.sh` builds and installs it
again and restarts Paratype if it was running.

### 3. Choose how to start dictating

**A desktop shortcut (least access).** Start `paratype`, then bind a shortcut to
`paratype toggle` (KDE: System Settings → Keyboard → Shortcuts → Add New →
Command). Press once to start, again to stop. Paratype reads no keys.

**Or hold-to-talk.** Paratype then reads the hotkey from `/dev/input`, which needs the `input` group:

```bash
sudo usermod -aG input "$USER"      # then log out and back in
```

> **Know what this grants:** every program running as your user can then read all keystrokes, including passwords. That is the cost of a global hotkey without compositor support.

### 4. Allow typing (KDE and GNOME)

On KDE Plasma and GNOME Wayland, pasting goes through `ydotool`, which needs
`/dev/uinput`. This rule lets the logged-in user type through it, without the
`input` group and without reading any keys:

```bash
echo 'KERNEL=="uinput", TAG+="uaccess", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/70-paratype-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
systemctl --user enable --now ydotool.service   # unit name varies by distribution
```

Without it, the text is copied to the clipboard and you press Ctrl+V yourself.

### 5. Run

```bash
paratype doctor     # checks model, microphone, hotkey and paste tools
paratype
```

Everything also works from the [command line](docs/CLI.md), for scripts and agents.

## What it types

One line of text. Line breaks become spaces and other control characters except
tab are dropped, so a transcript or a cleanup reply cannot press Enter for you.

A recording stops by itself after five minutes, in case a key sticks or a toggle
is forgotten. Change `max_record_secs` in Settings or with
`paratype config set max_record_secs <seconds>` (`0` removes the limit).

## Cloud models

Everything runs on your computer unless you choose otherwise. If you do, pick a provider in
**Settings → Models**, paste your API key and press **Show models**:

| Provider | Speech | Cleanup |
|---|:---:|:---:|
| Anthropic | | ✓ |
| Google Gemini | | ✓ |
| Groq | ✓ | ✓ |
| Mistral | ✓ | ✓ |
| OpenAI | ✓ | ✓ |
| OpenRouter | | ✓ |
| Any server that speaks the OpenAI format | ✓ | ✓ |

The bar says so whenever your voice or text leaves the computer. If cleanup in the cloud
fails, your words are typed as they were heard and the bar tells you why. These services
charge your account, and a chat subscription does not include them. The key is saved in your
settings file (readable only by you), or name an environment variable that holds it.

## Voice API in the settings file

In `~/.config/paratype/config.toml`:

```toml
[stt]
provider = "api"                    # "local" (default) or "api"
url = "https://api.openai.com/v1"   # with or without /v1
model = "whisper-1"
api_key_env = "OPENAI_API_KEY"      # or api_key = "..." (the file is mode 0600)
```

Your audio is then sent to that URL. There is no silent fallback between local and remote. Use `https://` for anything that is not on your own machine.

### Example: Cohere Nano on your own server

Our speech server, Strube, can serve [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Cohere Labs, Apache-2.0), run by [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (handy-computer, MIT). It needs a fixed language and has **no Danish**.

```toml
language = "en"                     # top of the file; "auto" is refused by this model

[stt]
provider = "api"
url = "http://127.0.0.1:8880"       # your server
model = "cohere-nano"               # "whisper-danish" for Danish (language = "da")
api_key_env = "STRUBE_API_KEY"
```

### A profile for each language

Each speech profile has its own language and either a local model or a server. Danish on this
computer and English on a server, for example:

```toml
profile = "Dansk"                   # the one in use; keep this above the tables

[[asr_profiles]]
name = "Dansk"
model_path = "/path/to/a-danish-model.gguf"
language = "da"

[[asr_profiles]]
name = "English"
language = "en"
[asr_profiles.stt]                  # leave this out for a local model
provider = "api"
url = "http://127.0.0.1:8880"
model = "cohere-nano"
api_key_env = "STRUBE_API_KEY"
```

You can set this up in **Settings → Models** too. Pin the profiles you use with **★**:
the bar then shows which one is active, and a click moves to the next. For a keyboard shortcut, let your
desktop run `paratype profile next`. `↗` before the name means your voice goes to a server. If you switch
while you are talking, that recording still goes where it started.

A profile's
language beats the general `language` setting. A local profile never sends audio anywhere.

## Cleanup

Choose a mode (Clean, Concise or Code) in Settings. Run a local model in-process:

```bash
scripts/setup-models.sh --qwen35-4b
```

![Wrong words after cleanup, by model and prompt](docs/img/cleanup-benchmark.svg)

Seven models, three prompts, the same 474 cases: [method, numbers and every
answer](docs/BENCHMARKS.md#cleanup-models-and-prompts). You can change the prompts in
**Settings → Prompts** and test your own the same way.

Or point `[flow]` at an OpenAI-compatible server, which receives your transcript text:

```toml
[flow]
mode = "clean"
backend = "http"
endpoint = "http://127.0.0.1:8080"  # e.g. llama-server, bound to loopback
model = "Qwen3.5-4B-Q4_K_M"
api_key_env = ""
```

## GPU

`scripts/install.sh --vulkan` builds with Vulkan (install your distribution's Vulkan headers and `glslc`/`shaderc`). Whisper and Flow models use the GPU. Parakeet stays on the CPU by default because its Vulkan output is wrong on this engine.

Models leave memory after 10 minutes without a dictation. They load again as soon as
you start the next one, while you speak, so a short first sentence can take a second or
two longer. Change the time in **Settings → Advanced → Memory**; `0` keeps them loaded.

## Bluetooth headset sounds like static

Some adapter and headset pairs produce noise with mSBC, the wideband call codec. Compare both:

```bash
scripts/bt-check.sh   # records you twice, transcribes and plays back
```

If CVSD wins, choose it in **Settings → Advanced → Bluetooth call codec**. Paratype switches the headset to call mode when you press the hotkey. It switches back as soon as you stop, or after a minute without dictation while **Keep the Bluetooth mic open between dictations** is on.

### Music pauses or sounds worse while dictating

Paratype pauses music and video while you dictate and continues what was playing. Turn that
off in **Settings → General → Music and video**.

Classic Bluetooth cannot play high-quality sound and use the headset's microphone at the same
time, so with a headset's own microphone the sound always stops for a moment. To keep the
music untouched, turn the pause off and choose another microphone; the headset then never
leaves music mode.

### A popup each time the headset switches

On KDE Plasma, call mode replaces the headset's speaker device, and Plasma
announces the new default output. Paratype cannot suppress that while it switches
profiles. Either dictate with another microphone (the headset then never
switches), or turn the announcement off for all devices:

```bash
kwriteconfig6 --file plasmaparc --group General --key DefaultOutputDeviceOsd false
```

If it still appears, log out and in. Set it back with `true`.

## Debugging with your own voice

Turn on **Settings → Advanced → Keep my recordings** and Paratype stores each clip and what it heard in `~/.local/share/paratype/recordings/`, readable only by you, newest 1000 kept. Then compare models or settings without speaking again:

```bash
paratype replay                       # current model
paratype replay /path/to/other.gguf
paratype recordings review            # play each clip and type what you said
```

Write what you really said into a clip's `.json` (`"said"`), or correct it in the HUD, to get a word error rate. Delete the folder to remove everything.

## Known limits

- **GNOME Wayland has no layer-shell.** The HUD is an ordinary window there and can take focus.
- **Pasting.** Where Paratype has to paste (KDE and GNOME Wayland, and long text elsewhere) it presses Shift+Insert, which works in terminals as well as ordinary windows. If you have bound that key to something else, turn off **Put my clipboard back afterwards** and paste by hand.
- The default model (Parakeet v3) gets 13.3% of words wrong on 1,577 held-out FLEURS clips: 5.9% in English, 18.6% in Danish. For Danish a Whisper model does much better; see [benchmarks](docs/BENCHMARKS.md) and the offline [experiments explainer](docs/experiments-explainer.html). Ekko is experimental and currently unreliable.
- Logs hold timings and lengths, not your words. Set `PARATYPE_LOG_TRANSCRIPTS=1` to include text while debugging.

## Development

```bash
cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build core/build --parallel
cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

```text
core/                  C++17 + GGML engines (libparatype_core, paratype-bench)
crates/
  paratype-core-sys/   FFI wrapper and build script
  paratype-audio/      capture, level meter, noise gate
  paratype-hotkey/     evdev hold/toggle listener
  paratype-inject/     paste, voice API, Flow cleanup
  paratype-app/        GTK4 HUD, Settings, themes, CLI
themes/                built-in HUD themes
```

See [CONTRIBUTING.md](CONTRIBUTING.md) to send a change and [SECURITY.md](SECURITY.md) to report a vulnerability.

## How this was built

Paratype's code was written by AI agents (Claude, Mistral, Antigravity) under Trolle Karlsson's direction. What that means, and what the project borrows from others: [docs/HOW-IT-WAS-BUILT.md](docs/HOW-IT-WAS-BUILT.md).

## Licences

MIT, see [`LICENSE`](LICENSE). Vendored code and downloadable models keep their own licences: [`docs/NOTICES.md`](docs/NOTICES.md).

## Support / Tip Crypto

Built independently in Denmark — voluntary tips keep it free, local-first, and ad-free. Not a purchase or tax-deductible charity.

If Paratype saves you time, visit **[trolle.tech/tip](https://trolle.tech/tip)** for live QR codes and one-click copy, or send directly to any of these Trezor Safe 3 receive addresses (offline fallback: [`docs/tip.html`](docs/tip.html)):

- **Base / Arbitrum / Optimism / Ethereum:** `0x3E1d4AD28baad018bBe919546ddb262B96dEEFAD`
- **Solana:** `CNSRZ3UegtmHySsduJPQ4uNTTzA5Ut4N5J4Cau3kBG78`
- **Bitcoin:** `bc1qug5n7c74g867tv6979trvxdcxlvpsnc00vay0z`
