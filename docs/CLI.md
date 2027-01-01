# Command line

Everything a person or an agent needs without opening the HUD. `--json` gives
machine-readable output; errors go to stderr.

| Command | What it does |
|---|---|
| `paratype` | start the dictation HUD |
| `paratype doctor [--json]` | check model, microphones, paste tools and keyboard access |
| `paratype status [--json]` | is it running, is it recording |
| `paratype toggle` \| `start` \| `stop` | control the running app |
| `paratype repaste` | re-paste the most recent dictation (daemon, or newest saved history entry when stopped) |
| `paratype rewrite [start\|stop\|toggle\|<cmd>] [--from-clipboard]` | voice-rewrite selected text on the running app, or run a headless rewrite |
| `paratype meet start \| stop \| status \| summarize <file.md>` | bot-free dual-track PipeWire meeting transcript (mic + system audio) and Flow summary |
| `paratype annotate [screen\|window\|region] \| list [--json] \| show <id>` | capture screenshot + ink marks + voice narration into an atomic `.ptnote` bundle |
| `paratype mcp` | run a read-only stdio MCP server (`list_meetings`, `search_transcripts`, `get_transcript`, `get_meeting_notes`, `list_annotations`) |
| `paratype history list [--limit N] \| search <q> \| stats \| export <file> \| clear [--json]` | query, export, or clear opt-in local dictation history |
| `paratype profile next` \| `<name>` | switch speech profile in the running app. `next` goes round the ones pinned with `★` in Settings → Models; a server you did not pin needs `--allow-remote` |
| `paratype transcribe <file.wav>… [--model m] [--lang l] [--words] [--nbest] [--json]` | print what was said (plus word confidences / N-best when requested); nothing is typed or stored |
| `paratype config get [key] [--json]` | show settings; API keys are never printed |
| `paratype config set <key> <value>` | change one setting, checked for name and type |
| `paratype config path` | where the config file is |
| `paratype models list [--json]` | speech profiles: local models and servers, `*` marks the active one |
| `paratype config set profile <name>` | the same when the app is not running; `--allow-remote` if it is a server |
| `paratype recordings list [--json]` \| `review` \| `delete <name\|all>` | your opt-in recordings |
| `paratype replay [model]` | transcribe the recordings again and score them |
| `paratype score <clips.jsonl> [--model m]` | word error rate of a model (always JSON) |
| `paratype clean <cases.jsonl> [--model m] [--prompts p.toml] [--confidence-hints] [--adaptive-gating] [--adaptive-min-conf f] [--rover] [--verify off\|diff\|restt]` | run cleanup on test cases, with the app's own prompts and safety checks (always JSON) |
| `paratype theme …` | list, copy, check, preview, add and [describe themes](THEMES.md) |
| `paratype settings --png <folder>` | save a picture of every Settings page; changes nothing |

Exit codes: `0` done, `1` failed (`doctor`: something needed is missing), `2`
wrong usage, `3` the app is not running.

WAV files may be 16-bit PCM or 32-bit float.

## Dictate without keyboard access

The built-in hotkey reads `/dev/input`, which means joining the `input` group and
letting your user's programs see every key press. You can skip that: bind a
desktop shortcut to `paratype toggle` instead (KDE: System Settings → Keyboard →
Shortcuts → Add New → Command). Press once to start, again to stop. Pasting on
KDE and GNOME still needs `/dev/uinput`; see the README for a rule that grants
typing without key reading.

`toggle`, `start`, `stop` and `status` travel over your session D-Bus. Nothing
listens on the network. Any program running as you can use them, so it can also
start the microphone; the HUD shows when it is recording.

## Settings that send data away

`config set` refuses to point speech or cleanup at a server (`stt.provider`,
`stt.url`, `flow.backend`, `flow.endpoint`, or a `profile` that uses one) unless you add `--allow-remote`.
`transcribe --model` and `replay <model>` always run on this computer; `score` uses the
server when one is active, even with `--model`.
API keys and tokens cannot be set from the command line: put an API key in an environment
variable and set `stt.api_key_env` to its name (or configure `local_api.token` in Settings).

## Optional cleanup verification

`flow_verify` defaults to `off`. Set `paratype config set flow_verify diff`
(or `restt` for the phonetic-key alignment proxy) to check cleaned output
against the raw transcript and fall back to the raw transcript on `drop`,
`swap`, or `insert`. When enabled, stderr logs one
`[paratype] flow verify=<mode> verdict=<pass|fail> reason=<...>` line per
dictation. See `docs/BENCHMARKS.md` for measured limits.

## MCP server for coding agents

`paratype mcp` speaks read-only MCP over stdio (no GUI launch, no network ports,
no API keys). Add it to any MCP client:

```json
{
  "mcpServers": {
    "paratype": {
      "command": "paratype",
      "args": ["mcp"]
    }
  }
}
```

## Case lists for `clean`

One JSON object per line. `heard` is one guess or several; `mode` (`clean`,
`concise` or `code`), `languages` and `hints` are optional.

```json
{"id": "a1", "mode": "clean", "heard": ["um meet at three no wait four"]}
```

Each answer has `text` (what would be typed), `model_wrote`, `check` (what the safety
check decided), `verify`, `adaptive_skip` and `ms`.

## Clip lists for `score`

One JSON object per line; `lang` is optional and groups the result.

```json
{"wav": "/path/clip.wav", "text": "what was actually said", "lang": "en"}
```
