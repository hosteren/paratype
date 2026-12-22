# What Paratype does on your machine

Paratype hears you and types for you. That is a lot of trust, so here is what it
touches and how to check each claim yourself.

## Network: nothing by default

Speech recognition and cleanup run on your machine. There is no telemetry, no
account and no update check.

| Connects when | To | Sends |
|---|---|---|
| you choose a voice API (**off** by default) | the URL you entered | your audio |
| you turn cleanup on **and** use the HTTP backend, or "auto" with no local model loaded | the endpoint you entered (default: this machine, port 8080) | your text |
| you run `scripts/setup-models.sh` | huggingface.co, pinned versions, checksums verified | nothing of yours |
| you build from source | crates.io | nothing of yours |
| you run the [model factory](FACTORY.md) | huggingface.co | nothing of yours |

On a machine with other accounts, "auto" can reach whatever listens on port 8080
if you have no local cleanup model: another user could bind it and read, or add to,
your text. Choose "On this computer" or switch cleanup off there.

While audio goes to a server the HUD says **Sending to server**, and
`paratype doctor` shows the address. Local mode never falls back to a server.

**Check it:** this runs recognition with no network at all.

```bash
unshare --user --map-root-user --net paratype transcribe some.wav
```

## Microphone

Opened while you dictate. One exception: with a Bluetooth microphone and **Keep
the Bluetooth mic open** on, the first dictation switches the headset to call
mode and it stays open until a minute of silence.

## Keyboard

- The built-in hold-to-talk hotkey reads `/dev/input`, which means the `input`
  group. Every program running as you can then read all keys. You can avoid this
  completely: bind a desktop shortcut to `paratype toggle`.
- Typing the result on KDE and GNOME needs `/dev/uinput` (through `ydotool`).
  It allows sending keys, not reading them.

## Files

| Where | What |
|---|---|
| `~/.config/paratype/` | settings (readable only by you; holds API keys if you enter them), themes |
| `~/.cache/paratype/` | models |
| `~/.local/share/paratype/recordings/` | your clips and what was heard, **only if you turn on Keep recordings** |

Logs contain timings and lengths, not your words, unless you set
`PARATYPE_LOG_TRANSCRIPTS=1`. `PARATYPE_DEBUG_WAV=1` keeps the last clip in your
runtime directory. The clipboard and the primary selection (middle click) are used
for pasting and then restored.

## Who else can control it

Programs running as you can call `paratype start` over your session D-Bus, and so
start the microphone. The HUD shows while it records. Nothing listens on the
network.

## Remove it

`scripts/uninstall.sh` removes the program; `--purge` also removes settings,
recordings and models.

## Found a problem?

See [SECURITY.md](../SECURITY.md).
