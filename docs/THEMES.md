# HUD themes

A theme is one TOML file of colours, shape, fonts and visible parts. You (or your
AI agent) can write one without touching Rust or CSS.

![The six built-in themes](img/themes.png)

## Instructions for an agent

1. Copy the closest built-in from [`themes/`](../themes) to
   `~/.config/paratype/themes/<id>.toml`. `<id>` is lowercase with dashes.
2. Edit the values. Unknown keys are errors, so do not invent new ones.
3. Run `paratype theme check ~/.config/paratype/themes/<id>.toml` until it
   prints `ok:`.
4. Look at your work, in both palettes, and fix what looks wrong:
   ```bash
   paratype theme preview <id> --png /tmp/<id>.png
   paratype theme preview <id> --light --png /tmp/<id>-light.png
   paratype theme preview <id> --state error --png /tmp/<id>-error.png
   ```
   `preview` opens a window for under a second and needs a desktop session.
5. Ask the person to select it in **Settings → HUD → HUD theme**, or set
   `hud_theme = "<id>"` in `~/.config/paratype/config.toml` and restart.

A file in your theme folder overrides the built-in of the same name.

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
height = 20        # 8-64

[show]             # right-click on the bar always opens Settings
waveform = true
timer = true
profile = true
settings = true
quit = true
status = true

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
