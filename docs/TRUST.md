# What Paratype does on your machine

Paratype hears you and types for you. That is a lot of trust, so here is what it
touches and how to check each claim yourself.

## Network: nothing by default

Speech recognition and cleanup run on your machine. There is no telemetry, no
account and no update check.

| Connects when | To | Sends |
|---|---|---|
| you choose a cloud provider or server for speech (**off** by default) | that provider | your audio |
| you choose a cloud provider or server for cleanup, or "Automatic" with no local model | that provider (default: this machine, port 8080) | your text, your word list where it fits, and the prompt |
| you press **Show models** or **Test it** in Settings | the provider on screen | your API key; one made-up sentence |
| you run `scripts/setup-models.sh` | huggingface.co, pinned versions, checksums verified | nothing of yours |
| you build from source | crates.io | nothing of yours |
| you run the [model factory](FACTORY.md) | huggingface.co | nothing of yours |

On a machine with other accounts, "auto" can reach whatever listens on port 8080
if you have no local cleanup model: another user could bind it and read, or add to,
your text. Choose "On this computer" or switch cleanup off there.

While audio goes to a server the HUD says **Sending to server**, and **Sending text to
server** when only text does. `paratype doctor` shows the addresses. A key is only sent to the
provider you entered it for: choosing another one in Settings clears it. Local mode never falls back to a server.

**Check it:** this runs recognition with no network at all.

```bash
unshare --user --map-root-user --net paratype transcribe some.wav
```

## Microphone

Opened while you dictate. If the one you chose is not connected, Paratype uses the system's
default and the bar names it for as long as it listens. One exception: with a Bluetooth microphone and **Keep
the Bluetooth mic open** on, the first dictation switches the headset to call
mode and it stays open until a minute of silence.

## Media players

While you dictate, Paratype asks the players on your desktop whether they are playing, and
tells them to pause and continue. It does not read what is playing.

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
| `~/.local/share/paratype/history.jsonl` | local history and stats (`0600`), **only if you turn on Keep dictation history** |
| `~/.local/share/paratype/meetings/` | dual-track meeting transcripts (`0600`), **only when you start `paratype meet`** |
| `~/.local/share/paratype/annotations/` | `.ptnote` screen/ink/voice bundles (`0700`/`0600`), **only when you run `paratype annotate`** |
| `~/.local/share/paratype/local-api.json` | loopback port + auto-generated bearer token (`0600`), **only while Local API is running** |

By default nothing listens on the network. If you explicitly turn on the **Local API**
in Settings → Advanced, Paratype binds strictly to `127.0.0.1` (default port `47733`),
auto-generates a 32-byte bearer token when none is configured (redacted from
`paratype config`), writes an owner-only `local-api.json` discovery file (removed on
exit), supports live PCM `/v1/streams` (protected by `X-Paratype-Stream-Token`), refuses
`/v1/history` when history is off (`403`), and refuses to proxy to a remote speech
profile unless `local_api.allow_remote = true` (`403`).

External transform commands (`flow.transform_command`) are empty/off by default, run
without a shell, time out after 500 ms (failing open), and require `--allow-exec` when
set via `paratype config set`.

`paratype mcp` is strictly read-only over stdio (no GUI, no network ports, no writes).

Per-app context rules are off by default; when enabled they read the focused window
app ID/title via local compositor tools (`hyprctl`, `swaymsg`, `niri`, `kdotool`, or
`xdotool`) with a 120 ms timeout, never log window titles by default, and only switch
to a remote speech profile if you already ticked it for Quick Switch.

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
