# How Paratype was built

Paratype is written by AI coding agents, directed and published by
[Trolle Karlsson](https://github.com/hosteren).

## Who did what

| Contributor | Role |
|---|---|
| Trolle Karlsson | Idea, requirements, decisions, testing on real hardware, maintainer |
| Claude (Anthropic) | Code, audit, documentation |
| Mistral | Code |
| Antigravity (Google) | Code |

Commits made by Claude in the final pre-release pass carry a
`Co-Authored-By` line. Earlier commits do not record which agent wrote them, so
there is no reliable per-file split and we do not claim one.

## What that means for you

- Treat it as young software. Assume not every line has had a human review.
- Tests, lint and a secret, static-analysis and dependency scan run on every
  push. They do not prove the code is correct.
- Benchmarks were run by agents, on one machine, and were also used to tune the
  settings. See [BENCHMARKS.md](BENCHMARKS.md).
- Issues that say "this claim is wrong" are welcome.

## What it stands on

- [ggml](https://github.com/ggml-org/ggml),
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and
  [parakeet.cpp](https://github.com/mudler/parakeet.cpp): the speech engines,
  vendored under `core/`.
- [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp):
  published the ternary GGUF format that `core/bonsai` reads.
- [Wispr Flow](https://wisprflow.ai): the idea of cleaning up dictation with a
  language model, and the origin of the "Flow" name here. No code or affiliation.
- [MergeKit](https://github.com/arcee-ai/mergekit): the merge methods
  re-implemented in `scripts/merge-whisper-ggml.py`.
- Models and their licences: [NOTICES.md](NOTICES.md).
