# Installing Paratype (for AI agents, and careful humans)

You are installing a dictation tool for a person, on their machine. It uses the
microphone and can type into windows. Read [docs/TRUST.md](docs/TRUST.md) first.

## Ask before you do any of these

State what it grants and wait for a yes. If the answer is no, skip it; Paratype
still installs and works.

1. Anything with `sudo`, including installing packages.
2. Adding the user to the `input` group (lets their programs read every key).
3. Writing the `/dev/uinput` udev rule (lets their programs type).
4. Enabling a `ydotool` service.
5. Downloading a model (name the size; about 740 MB for the starter).
6. Pointing speech or cleanup at any server (`--allow-remote`).

Never turn on recordings, never read their recordings or logs, and never put an
API key on a command line or in a file you write.

## Requirements

Linux with Wayland or X11, and PipeWire or PulseAudio. KDE Plasma is what it is
used on daily; GNOME Wayland works with the limits in the README. Ubuntu 26.04,
Debian 13 or Arch-family for the package names below. Rust 1.88+.

## Steps

1. Check what is there: `cat /etc/os-release`, `rustc --version`, `echo $XDG_SESSION_TYPE $XDG_CURRENT_DESKTOP`.
2. Install the packages listed under **Quick start → Dependencies** in [README.md](README.md). *(ask: sudo)*
3. From a clone of this repository:
   ```bash
   scripts/install.sh            # builds from source into ~/.local, no root
   scripts/install.sh --vulkan   # instead, if they have a GPU and Vulkan headers
   # add --autostart to either to start Paratype at login (only if the user asks)
   ```
4. Download a speech model *(ask: size)*:
   ```bash
   scripts/setup-models.sh --starter
   ```
   If they mostly dictate in Danish, offer `--pianissimo-da` as well (another 740 MB, Danish only, no graphics card needed).
5. Offer the two ways to start dictating, least access first:
   - a desktop shortcut running `paratype toggle` (no special access);
   - hold-to-talk, which needs the `input` group *(ask)*.
6. For automatic pasting on KDE or GNOME, follow **Allow typing** in the README *(ask)*. Without it, text lands on the clipboard.

## Verify

```bash
paratype doctor --json
```

Success is exit code 0 and `"ready": true`. Explain any `hint` to the user rather
than acting on it yourself. Then ask them to start `paratype` and dictate one
sentence: only they can confirm it works.

## Uninstall

```bash
scripts/uninstall.sh            # the program
scripts/uninstall.sh --purge    # and settings, recordings, models (ask first)
```

## Using it from an agent

See [docs/CLI.md](docs/CLI.md) and [skills/paratype/SKILL.md](skills/paratype/SKILL.md).
