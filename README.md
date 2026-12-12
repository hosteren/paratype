# Paratype

Local-first, ultra-fast voice dictation for Linux Wayland and X11 — built in **Rust + C++17 / GGML + GTK4**.

> Hold **Alt+Super**, speak naturally, release. Paratype captures audio, transcribes locally on CPU/GPU via `parakeet.cpp` (`parakeet-redux`), optionally polishes grammar and punctuation locally via 1-bit/ternary `Ternary-Bonsai-2-2B`, and pastes straight into your active window without ever stealing keyboard focus.

---

## Why Paratype?

- **Zero focus stealing on Wayland:** Uses `gtk4-layer-shell` with `KeyboardInteractivity::None` so your terminal, editor, or browser keeps focus the entire time.
- **Native speed, tiny footprint:** In-process `libparatype_core` (C++17 + GGML) transcribes speech with zero Python interpreter startup and no torch bloat.
- **Hold-to-Talk & Toggle hotkeys:** Direct `evdev` global listener defaulting to Hold `Alt + Super` (`KEY_LEFTALT + KEY_LEFTMETA`), configurable in `config.toml` or Settings.
- **Local "Wispr Flow" cleanup:** Optional loopback `llama-server` pass (`http://127.0.0.1:8080`) using `Ternary-Bonsai-2-2B` (~550 MB) with `<think>` stripping, personal vocabulary hints, and fail-open fallback to raw transcription.
- **Multilingual & Larynx remote ready:** Supports multilingual models (`--lang auto|en|sv|de|...`) and an optional remote Larynx HTTP STT backend.
- **Nordic Paper & Ink UI:** High-contrast Dark and Light themes, crisp `1px` borders, live RMS waveform bars, tabular mono millisecond telemetry, and `prefers-reduced-motion` support.

## Architecture

```text
core/                        C++17 + GGML Parakeet engine (libparatype_core + paratype-bench)
crates/
  paratype-core-sys/         Safe Rust FFI wrapper + build.rs around libparatype_core
  paratype-audio/            cpal audio capture, live RMS waveform meter, noise-floor gate
  paratype-hotkey/           Configurable evdev Hold / Toggle listener + /dev/input doctor
  paratype-inject/           Wayland/X11 clipboard-preserving injector + FlowClient + Larynx HTTP
  paratype-app/              GTK4 + gtk4-layer-shell floating pill, Settings, Doctor UI
```

## Quick Start (Ubuntu / Debian Wayland or X11)

### 1. Install System Dependencies

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libasound2-dev libgtk-4-dev libgtk4-layer-shell-dev \
  wl-clipboard wtype xsel xdotool

# Allow non-root global hotkey detection via /dev/input (log out & back in afterwards)
sudo usermod -aG input "$USER"
```

Install Rust if you do not have `cargo` yet:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Arch Linux / CachyOS

```bash
sudo pacman -S --needed \
  base-devel cmake ninja pkgconf \
  alsa-lib gtk4 gtk4-layer-shell rust \
  wl-clipboard ydotool vulkan-headers shaderc

# Allow non-root global hotkey detection via /dev/input and ydotool (/dev/uinput):
sudo usermod -aG input "$USER"
echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' \
  | sudo tee /etc/udev/rules.d/80-uinput.rules
sudo udevadm control --reload-rules && sudo udevadm trigger

# Log out and back in once, then enable ydotoold on KDE Plasma / GNOME Wayland:
systemctl --user enable --now ydotool.service
```

To enable GPU acceleration with Vulkan (`AMD` / `Intel` / `NVIDIA`), configure CMake with `-DPARATYPE_VULKAN=ON` below.

### 2. Build the C++ Speech Core & Run the Rust Workspace

```bash
cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build core/build --parallel

# Benchmark the C++ core directly on a 16 kHz WAV file:
./core/build/paratype-bench /path/to/parakeet-redux-Q8_0.gguf /path/to/sample.wav

# Run tests and launch the floating pill app:
cargo test --workspace
cargo run --release -p paratype-app
```

### 3. Optional Local Flow Cleanup (`Ternary-Bonsai-2-2B`)

Run a loopback-only `llama-server` (`127.0.0.1:8080`) with `Ternary-Bonsai-2-2B-Q2_0.gguf`:

```bash
llama-server -m /path/to/Ternary-Bonsai-2-2B-Q2_0.gguf \
  --host 127.0.0.1 --port 8080 -c 4096 --min-p 0
```

Paratype formats requests with `enable_thinking: false` and strips any residual `<think>...</think>` blocks automatically. If the Flow server is offline or slow, Paratype fails open and injects the raw Parakeet transcript immediately.

## Licenses & Attributions

MIT License — see [`LICENSE`](LICENSE) and [`docs/NOTICES.md`](docs/NOTICES.md).

## Support / Tip Crypto

If Paratype saves you time, you can tip crypto via our offline QR page in [`docs/tip.html`](docs/tip.html) or directly to any of these Trezor Safe 3 receive addresses:

- **Base / Arbitrum / Optimism / Ethereum:** `0x3E1d4AD28baad018bBe919546ddb262B96dEEFAD`
- **Solana:** `CNSRZ3UegtmHySsduJPQ4uNTTzA5Ut4N5J4Cau3kBG78`
- **Bitcoin:** `bc1qug5n7c74g867tv6979trvxdcxlvpsnc00vay0z`
