# HUD themes

A theme is one TOML file of colours, shape, fonts and visible parts. You (or your
AI agent) can write one without touching Rust or CSS.

![Six of the built-in themes](img/themes.png)

![Moo-F-O in every state: grazing, beamed up, on board, returned, crashed](img/moofo.png)

## Ask an AI for one

Give your agent this file and a sentence:

> Read docs/THEMES.md and make me a Paratype theme that looks like an old radio
> with a green glow. Show me the picture before I choose it.

## Describe a look

In **Settings → Look**, type a sentence such as "an old radio with a green glow" and
press **Make three looks**. Your own cleanup model picks the colours, a character, a
wave and a few words; Paratype builds the themes and makes sure they are readable. Try
each one on the real bar, and save the one you like. It becomes an ordinary theme file,
so you can keep editing it. The same from a terminal, which keeps all three:

```bash
paratype theme describe "an old radio with a green glow"
```

If cleanup runs on a server, the sentence is sent to that server.

## Instructions for an agent

If `paratype` is not on your `PATH` (for example in a source checkout), prefix the
`paratype` commands below with `cargo run -p paratype-app --` instead of `paratype`.
When GTK4 dev headers or a desktop session are unavailable, run the zero-dependency
Python verifier directly (Python 3.11+ stdlib only, no `libgtk-4-dev` needed):

```bash
python3 scripts/verify_theme.py <file.toml>                      # check one theme file
python3 scripts/verify_theme.py --all                            # check themes/*.toml + BUILTIN parity
python3 scripts/verify_theme.py --all --preview-html docs/theme-preview.html
```

It mirrors `Theme::problems()` and `Layer::problems()`, reports exact WCAG 2.2 ratios
and APCA-W3 `0.0.98G-4g` `Lc` values per pair, flags pure `#000000`/`#ffffff` as
non-fatal halation warnings, verifies state distinctness and voice reactivity on
layered themes, and emits a self-contained offline HTML showcase of all five states.

1. Start from the closest theme: `paratype theme new <id> [from]`. It writes
   `~/.config/paratype/themes/<id>.toml`. Use `moofo` or `solar-vellum` as `from` for
   pictures and motion, or `paper-ink` for a plain bar. `<id>` is lowercase with dashes.
2. Edit the values. Unknown keys are errors, so do not invent new ones.
3. Run `python3 scripts/verify_theme.py <file.toml>` (or `paratype theme check <id>`)
   until it prints `ok:`.
4. Look at every state in both palettes, and fix what looks wrong:
   ```bash
   paratype theme preview <id> --state all --png /tmp/<id>.png
   paratype theme preview <id> --state all --light --png /tmp/<id>-light.png
   ```
   This opens a window for about a second and needs a desktop session. Without one,
   inspect the inline SVG preview produced by `--preview-html`.
5. Ask yourself: with the text covered, can you still tell ready, listening,
   thinking, done and error apart? If not, change the layers.
6. Show the person the picture. They pick the theme in **Settings → Look**.

By hand, leave `paratype theme preview <id> --state all` open: it follows the file
each time you save. `paratype theme add <file.toml>` checks a theme someone sent you
and adds it to Settings. A file in your theme folder overrides the built-in of the
same name.

## File format

`name`, `[dark]` and `[light]` are required. Everything else has a default.

```toml
name = "My Theme"
description = "One line, shown by `paratype theme list`."

[shape]            # pixels
radius = 6         # 0-40
border = 1         # 0-4
padding_x = 12     # 0-32
padding_y = 7      # 0-24
gap = 0            # 0-24; 0 joins preview, bar and status into one card
preview_below = false

[fonts]            # comma-separated family names, no quotes or CSS
ui = "Inter, Segoe UI, sans-serif"
mono = "JetBrains Mono, Fira Code, monospace"
preview = "Georgia, Times New Roman, serif"

[waveform]
style = "bars"     # bars | line | dots
width = 92         # 24-320
height = 20        # 8-96

[show]             # right-click on the bar always opens Settings
waveform = true
timer = false      # the seconds/ms label; off unless a theme asks for it
settings = true
quit = true
status = true

[words]            # optional, at most 32 characters each
ready = "Ready"
listening = "Listening…"
thinking = "Transcribing…"

[dark]             # every colour is "#rrggbb"
well = "#181512"       # speech preview and Settings window background
surface = "#211d19"    # HUD bar, status, cards
chip = "#2b2520"       # small buttons
text = "#f1ece3"
muted = "#c4b8a8"
border = "#423a33"
accent = "#e07856"     # waveform, record button, highlights
accent_ink = "#181310" # text on top of accent
ok = "#4ade80"         # ready
warn = "#fbbf24"       # listening
error = "#fb7185"

[light]            # same eleven keys
well = "#f6f2ea"
surface = "#fdfbf7"
chip = "#ede6d9"
text = "#1d1916"
muted = "#574f47"
border = "#d1c7b8"
accent = "#b84326"
accent_ink = "#fdfbf7"
ok = "#17693b"
warn = "#92400e"
error = "#b91c1c"
```

## Layers: pictures and motion

Without layers the HUD shows the plain waveform. Add `[[layer]]` tables and they are
drawn instead, first one at the back, on a canvas of `[waveform]` `width` x `height`.

```toml
[[layer]]
kind = "sprite"          # see below
color = "state"          # state, or a palette name such as accent, ok, muted
when = ["listening"]     # ready, listening, thinking, done, error; leave out for all
x = 35                   # the layer's box, in percent of the canvas
y = 30
w = 28
h = 67
opacity = 100
motion = "lift"          # still, pulse, blink, bob, lift, spin
speed = 5                # 1-12
frames = ["""
.#.
###
""", """
###
.#.
"""]
```

| Kind | Draws | Own settings |
|---|---|---|
| `bars`, `line`, `dots` | the recent loudness of your voice | |
| `meter` | segments that light up with your voice | `count` 1-60 |
| `ring` | a circle or arc; `spin` turns it | `sweep` 10-360, `thickness` 1-8 |
| `stars` | drifting stars that streak while thinking | `count` 1-60, `speed` |
| `beam` | a cone of light from the top | |
| `sprite` | your own pixel art | `frames`, `speed`, `voice` |

- **`color = "state"`** is `ok` for ready and done, `accent` for listening, `warn` for thinking
  and `error` for errors, in the theme's own palette. It is the default.
- **`motion = "lift"`** raises a sprite as you speak louder.
- **`voice = true`** picks the sprite's frame by loudness: a mouth that opens.
- **Sprites** are text, one character per pixel: `.` clear, `#` the layer's colour,
  `a` accent, `t` text, `m` muted, `b` border, `o` ok, `w` warn, `e` error, `k` well.
  All frames need the same size: up to 8 frames of 48x32. They are scaled up in whole
  steps to fit their box.
- **Done** shows for 1.6 seconds, then becomes ready.
- **An idle HUD rests:** motion stops 20 seconds after the last dictation, and never
  starts if the desktop has animations turned off.

At most 16 layers. Your own `[words]` replace only those three phrases: the hotkey,
errors and "Sending to server" cannot be reworded.

## What `check` enforces

Contrast (WCAG ratio), in both palettes:

| Pair | Minimum |
|---|---|
| `text` on `surface` and on `well` | 4.5 |
| `muted` on `surface` | 4.5 |
| `accent_ink` on `accent` | 4.5 |
| `ok`, `warn`, `error` on `surface`; `ok` on `well` | 4.5 |
| `accent` on `chip` and on `surface` | 3.0 |

Themes are data only: colours and font names are validated, so a shared theme
cannot inject CSS or load files. For anything the format cannot express, your
personal `~/.config/paratype/flair.css` (GTK CSS) is applied on top.

## Contributing a theme

Add `themes/<id>.toml`, list it in `BUILTIN` in
`crates/paratype-app/src/theme.rs`, and run `cargo test --workspace`.
