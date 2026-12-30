# Command Mode Over Selected Text — Bounded Experiment

- **Date:** 2026-12-30
- **Status:** default-OFF experiment (`[flow] command_mode = false`); normal dictation path untouched.
- **Code:** `crates/paratype-inject/src/command_mode.rs` (`read_primary_selection`, `transform_selection`, `run_command`), flag in `FlowConfig`.
- **Test / report generator:** `cargo test --workspace -- command_mode`

## Local constraints

- No GGUF Flow weights and no `llama-server` are expected on the test host; the default-endpoint probe below records what this machine actually had.
- No `wl-clipboard`/`xsel` on the test host; the primary-selection probe below records what this machine actually had.
- The 5 fixture texts x 3 commands run through the real `cloud::chat` reqwest path against a loopback OpenAI-compatible stub with a deterministic toy editor. The latency below is transport + JSON overhead, **not** model inference latency; output text shows the plumbing, not model quality.

## Fixture transforms (5 texts x 3 commands)

| # | Fixture (first 40 chars) | Command | Output chars | Latency (ms) |
|---:|---|---|---:|---:|
| 1 | the quarterly report is due friday and w | `summarize` | 82 | 3.55 |
| 2 | the quarterly report is due friday and w | `fix grammar` | 82 | 3.71 |
| 3 | the quarterly report is due friday and w | `title case` | 81 | 3.47 |
| 4 | we are going to refactor the audio pipel | `summarize` | 56 | 3.04 |
| 5 | we are going to refactor the audio pipel | `fix grammar` | 56 | 3.24 |
| 6 | we are going to refactor the audio pipel | `title case` | 55 | 2.74 |
| 7 | mødet er på torsdag klokken ti i mødelok | `summarize` | 45 | 2.87 |
| 8 | mødet er på torsdag klokken ti i mødelok | `fix grammar` | 45 | 3.31 |
| 9 | mødet er på torsdag klokken ti i mødelok | `title case` | 44 | 2.96 |
| 10 | please review the pull request when you  | `summarize` | 54 | 2.81 |
| 11 | please review the pull request when you  | `fix grammar` | 54 | 2.75 |
| 12 | please review the pull request when you  | `title case` | 53 | 2.71 |
| 13 | the server crashed twice last night beca | `summarize` | 62 | 2.58 |
| 14 | the server crashed twice last night beca | `fix grammar` | 62 | 2.66 |
| 15 | the server crashed twice last night beca | `title case` | 61 | 2.85 |

Total: 15 transforms, mean 3.02 ms, min 2.58 ms, max 3.71 ms.

## Failure modes

| Case | Observed |
|---|---|
| No selection (blank primary) | rejected before network: `no text is selected` |
| Long text (5000 chars) | rejected before network: `the selection is too long (4999 characters, limit 4000)` |
| Empty command | rejected before network: `no command was given` |
| Flag off (`command_mode = false`) | `command mode is off` |
| Model unavailable (closed loopback port) | failed in 2.00 ms: `could not reach the server` |
| Default endpoint `127.0.0.1:8080` probe | unavailable: the server does not know this model or address (7.10 ms) |
| Wayland/X11 primary selection probe | unavailable: no typing or clipboard tool found in PATH (install wtype/wl-clipboard or xdotool/xsel) (0.90 ms) |

## Findings

- The flag defaults to `false` and `run_command` refuses before reading the selection or the clipboard when off; no dictation path calls it.
- Selection reading and replacement reuse `paratype-inject` tools (`wl-paste --primary`, `xsel -op`, `inject_text`); selection limits (4000 chars) fail closed before any request.
- Wiring a hotkey/gesture and choosing local in-process Flow (`FlowEngine`) vs HTTP remains an owner decision; this experiment covers the HTTP backend only.

## Reproducibility

```bash
cargo test --workspace -- command_mode
```
