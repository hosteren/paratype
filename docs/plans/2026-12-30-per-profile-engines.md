# Plan: every profile chooses its own engine

- **Date:** 2026-12-30
- **Status:** Steps 1 to 3 built; step 4 proposed
- **Why:** Danish and English are best on different models ([report](../reports/2026-12-30-pianissimo-and-nano-screening.md)),
  and people should be able to bring their own model or API.

## The problem

A profile is a name, a local file and a language. The speech API (`[stt]`) is one setting for the whole app.
So "Danish on Pianissimo, English on Nano" cannot be set up, and switching to an API means editing settings each time.

## What it should look like

```toml
[[asr_profiles]]
name = "Dansk"
model_path = "/path/to/pianissimo-da-Q8_0.gguf"
language = "da"

[[asr_profiles]]
name = "English"
language = "en"
[asr_profiles.stt]                  # no such table = a local file
provider = "api"
url = "http://127.0.0.1:8880"
model = "cohere-nano"
api_key_env = "STRUBE_API_KEY"
```

## Step 1: profiles that can hold an API

Built in `crates/paratype-app/src/config.rs`: `AsrProfile` has an optional `stt`, and the setting `profile` names the one in use.
Choosing a profile (`select_profile`) fills in the top-level `model_path` and `stt`, so the code that reads those did not have to
change and an older version still starts. A table without `provider = "api"`, or an unknown profile name, sends nothing.

Still open: `paratype score --model <file>` uses the server when a server profile is active. Changing `score.rs` makes every recorded
factory result stale, so fix it the next time those are rerun.

Four things in today's code would break this, so they come first:

| Today | Problem | Fix |
|---|---|---|
| Startup removes profiles whose file does not exist | Every API profile would be deleted | Only check profiles that use a file |
| `redact` in `commands.rs` does not look inside lists | `paratype config` would print a profile's API key | Look inside lists; test it with a planted key |
| `config set` asks for `--allow-remote` only for `stt.*` and `flow.*` | Making a server profile active would skip that protection | Ask for it there too |
| The active profile is found by file path, and the top-level `language` beats the profile's | API profiles have no path, and "English" could run as Danish | Find it by name; the profile's language wins when it is set |

**Existing settings keep working.** If `[stt] provider = "api"` is set and no profile has an API, it becomes a profile called
"My server" and stays active. The old `[stt]` table is left in the file, so an older version still starts.

**Privacy rules that must not change** ([TRUST.md](../TRUST.md)): the bar says "Sending to server" whenever audio leaves,
a local profile never falls back to a server, a key goes only to the address it was entered for, and unencrypted addresses give a warning.

## Step 2: switching (built)

- Settings → Speech has one list for local models and servers (`profiles_page.rs`). You tick the ones to switch between.
- The bar shows the active profile when two or more are ticked. A click, or `paratype profile next`, moves on.
- The new model loads in the background, and a dictation started meanwhile waits for it.
- A switch during a recording waits until it ends: the engine is read when a recording *stops*, so switching at once could have sent
  words started locally to a server. A switch is also handled before a start that arrives with it.

## Step 3: Pianissimo as a download (built)

`scripts/setup-models.sh --pianissimo-da`, shown as "DA·Pianissimo". It is offered as the Danish choice for computers without a
graphics card, and is not the default: the planned test on spontaneous Danish has **not** been done. The clips must be ones it was not
trained on, and its training included CoRal, Common Voice, FLEURS and FT Speech. Own corrected dictations are the best source.

Found on the way: five-minute recordings take 7.7 GB of memory, and Parakeet, the default, gets 56% of the words wrong on Danish ones
([numbers](../reports/2026-12-30-pianissimo-and-nano-screening.md)). Next: split long recordings at pauses.

## Step 4: more local models through transcribe.cpp

1. Start with Nano on a server that already runs it, such as Strube. That needs no new code after step 1.
2. If it proves useful, add a small helper program, built on transcribe.cpp's Rust bindings, that listens on `127.0.0.1` only.
   transcribe.cpp has no server of its own. A separate program is needed because it brings its own patched `ggml`, which could clash with ours.
3. Label models honestly: **Tested by us** (measured, with our settings) or **Bring your own** (works, no promises).

## Corrections

Replacements and sound-alike hints from the word list already work on text from every engine; the hints need cleanup to be on.
Only the hint given to Whisper *during* recognition is local. Test names with Nano before adding anything.

## Not in this plan

- Choosing the language automatically. A wrong guess sends Danish to a model that does not know it. Look again once profiles are in daily use.
- Changing the default model.

## Done when

- `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` pass.
- New tests cover: an API profile survives a restart; a planted key is never printed; an old `[stt]` setup still works;
  the profile's language wins; a local profile with a missing file gives an error and sends nothing.
- By hand: Danish on Pianissimo, switch, English on Nano, and the bar is right both times.

Undo: revert the commits. The old `[stt]` table is still in the settings file.
