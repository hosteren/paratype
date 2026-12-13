---
name: paratype
description: Use when the user wants to transcribe an audio file locally, check or change their Paratype dictation setup, start or stop dictation, or compare speech models on their machine.
---

# Using Paratype

Local voice dictation with a command line. Full reference: `paratype --help`.

| Task | Command |
|---|---|
| Is it set up? | `paratype doctor --json` |
| Is it running or recording? | `paratype status --json` (exit 3: not running) |
| Transcribe a file | `paratype transcribe file.wav --json` |
| Read a setting | `paratype config get <key>` |
| Change a setting | `paratype config set <key> <value>`, then ask the user to restart Paratype |
| Installed models | `paratype models list --json` |
| Compare models | `paratype score clips.jsonl --model <path>` |

`transcribe` takes 16-bit or float WAV; convert other formats first
(`ffmpeg -i in.mp3 -ar 16000 -ac 1 out.wav`).

## Limits

- `start` and `toggle` turn on the user's microphone, and the result is typed into
  their focused window. Only do it when they ask.
- Recordings and their transcripts are the user's speech. Do not list, read or
  delete them unless asked.
- Do not add `--allow-remote` unless the user asked for that server: it sends
  their audio or text off the machine.
