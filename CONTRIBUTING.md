# Contributing

Pull requests are welcome, from people and from people working with AI agents.
This is a spare-time project, so reviews are best effort.

## Before you open one

- For anything larger than a fix or a theme, open an issue first.
- Run the checks CI runs:
  ```bash
  cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release
  cmake --build core/build --parallel
  cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
  ```
  If you touch a model loader, also run `scripts/sanitize-loader.sh`.
- A bug fix comes with a test that fails without it, or says why it cannot.
- Keep it to one change. Smaller is merged sooner.

## Rules

- Say what you actually ran, and on what hardware.
- If an AI agent wrote part of it, say so, ideally with a `Co-Authored-By` line.
  You are still responsible for it.
- Licence: your contribution is MIT, like the project. Do not paste in GPL code
  or code you cannot license.
- Never commit model weights, recordings, keys or personal paths.
- Paratype handles keystrokes, audio and pasted text. Changes that send data
  anywhere new must be opt-in and documented.

Themes are the easiest place to start: [docs/THEMES.md](docs/THEMES.md).
Security problems go through [SECURITY.md](SECURITY.md), not public issues.
AI agents: also follow [AGENTS.md](AGENTS.md).
Everyone follows the [code of conduct](CODE_OF_CONDUCT.md).
