#!/usr/bin/env python3
"""Zero-dependency headless validator & HTML preview generator for Paratype themes.

Mirrors Theme::problems() and Layer::problems() from
crates/paratype-app/src/theme.rs and crates/paratype-app/src/canvas.rs, adds
APCA-W3 0.0.98G-4g Lc scoring, non-fatal halation warnings, headless
state-distinctness / voice-reactivity checks, bidirectional BUILTIN parity,
and a self-contained interactive HTML theme showcase.

Requires Python 3.11+ standard library only (tomllib).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import tomllib
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
THEMES_DIR = REPO_ROOT / "themes"
THEME_RS = REPO_ROOT / "crates" / "paratype-app" / "src" / "theme.rs"

STATES = ("ready", "listening", "thinking", "done", "error")
WAVE_STYLES = ("bars", "line", "dots")
LAYER_KINDS = ("bars", "line", "dots", "meter", "ring", "stars", "beam", "sprite")
LAYER_MOTIONS = ("still", "pulse", "blink", "bob", "lift", "spin")
COLOR_TOKENS = (
    "state",
    "accent",
    "text",
    "muted",
    "border",
    "ok",
    "warn",
    "error",
    "well",
    "surface",
    "chip",
)
PALETTE_KEYS = (
    "well",
    "surface",
    "chip",
    "text",
    "muted",
    "border",
    "accent",
    "accent_ink",
    "ok",
    "warn",
    "error",
)
TOP_KEYS = {
    "name",
    "description",
    "shape",
    "fonts",
    "waveform",
    "show",
    "words",
    "layer",
    "dark",
    "light",
}
SHAPE_KEYS = {"radius", "border", "padding_x", "padding_y", "gap", "preview_below"}
FONT_KEYS = {"ui", "mono", "preview"}
WAVEFORM_KEYS = {"style", "width", "height"}
SHOW_KEYS = {"waveform", "timer", "settings", "quit", "status"}
WORDS_KEYS = {"ready", "listening", "thinking"}
LAYER_KEYS = {
    "kind",
    "color",
    "when",
    "x",
    "y",
    "w",
    "h",
    "opacity",
    "motion",
    "speed",
    "count",
    "sweep",
    "thickness",
    "frames",
    "voice",
}

DEFAULT_SHAPE = {
    "radius": 6,
    "border": 1,
    "padding_x": 12,
    "padding_y": 7,
    "gap": 0,
    "preview_below": False,
}
DEFAULT_FONTS = {
    "ui": "Inter, Segoe UI, sans-serif",
    "mono": "JetBrains Mono, Fira Code, monospace",
    "preview": "Georgia, Times New Roman, serif",
}
DEFAULT_WAVEFORM = {
    "style": "bars",
    "width": 92,
    "height": 20,
}
DEFAULT_SHOW = {
    "waveform": True,
    "timer": False,
    "settings": True,
    "quit": True,
    "status": True,
}
DEFAULT_WORDS = {
    "ready": "",
    "listening": "",
    "thinking": "",
}
DEFAULT_LAYER = {
    "kind": "bars",
    "color": "state",
    "when": [],
    "x": 0,
    "y": 0,
    "w": 100,
    "h": 100,
    "opacity": 100,
    "motion": "still",
    "speed": 4,
    "count": 12,
    "sweep": 360,
    "thickness": 2,
    "frames": [],
    "voice": False,
}

MAX_LAYERS = 16
MAX_FRAMES = 8
MAX_COLS = 48
MAX_ROWS = 32
SPRITE_CHAR_MAP = {
    "#": None,  # layer's own color
    "a": "accent",
    "t": "text",
    "m": "muted",
    "b": "border",
    "o": "ok",
    "w": "warn",
    "e": "error",
    "k": "well",
}
NEW_CRAFT_IDS = ("solar-vellum", "admiralty-sonar", "atelier-quill")

CONTRAST_RULES = (
    ("text on surface", "text", "surface", 4.5),
    ("text on well", "text", "well", 4.5),
    ("muted on surface", "muted", "surface", 4.5),
    ("accent_ink on accent", "accent_ink", "accent", 4.5),
    ("accent on chip", "accent", "chip", 3.0),
    ("accent on surface", "accent", "surface", 3.0),
    ("ok on surface", "ok", "surface", 4.5),
    ("warn on surface", "warn", "surface", 4.5),
    ("error on surface", "error", "surface", 4.5),
    ("ok on well", "ok", "well", 4.5),
)

HEX_RE = re.compile(r"^#([0-9a-fA-F]{6})$")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _has_control_char(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in text)


def _rust_lines(text: str) -> list[str]:
    """Match Rust str::lines() on frame text after trim_matches('\\n')."""
    stripped = text.strip("\n")
    if not stripped:
        return []
    lines = stripped.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]


def parse_rgb_u8(hex_color: str) -> tuple[int, int, int] | None:
    if not isinstance(hex_color, str):
        return None
    m = HEX_RE.match(hex_color)
    if not m:
        return None
    d = m.group(1)
    return (int(d[0:2], 16), int(d[2:4], 16), int(d[4:6], 16))


def parse_rgb_f64(hex_color: str) -> tuple[float, float, float] | None:
    rgb = parse_rgb_u8(hex_color)
    if rgb is None:
        return None
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def wcag_luminance(rgb: tuple[float, float, float]) -> float:
    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])


def wcag_contrast(fg: str, bg: str) -> float | None:
    a = parse_rgb_f64(fg)
    b = parse_rgb_f64(bg)
    if a is None or b is None:
        return None
    la, lb = wcag_luminance(a), wcag_luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def apca_lc(fg: str, bg: str) -> float | None:
    """Exact APCA-W3 0.0.98G-4g Lc contrast between hex foreground and background.

    Positive Lc = dark text on light background (BoW).
    Negative Lc = light text on dark background (WoB).
    """
    fg_rgb = parse_rgb_u8(fg)
    bg_rgb = parse_rgb_u8(bg)
    if fg_rgb is None or bg_rgb is None:
        return None

    main_trc = 2.4
    s_rco, s_gco, s_bco = 0.2126729, 0.7151522, 0.0721750
    norm_bg, norm_txt = 0.56, 0.57
    rev_txt, rev_bg = 0.62, 0.65
    blk_thrs, blk_clmp = 0.022, 1.414
    scale_bow, scale_wob = 1.14, 1.14
    lo_bow_offset, lo_wob_offset = 0.027, 0.027
    lo_clip, delta_y_min = 0.1, 0.0005

    def to_y(rgb: tuple[int, int, int]) -> float:
        y = (
            s_rco * (rgb[0] / 255.0) ** main_trc
            + s_gco * (rgb[1] / 255.0) ** main_trc
            + s_bco * (rgb[2] / 255.0) ** main_trc
        )
        return y if y > blk_thrs else y + (blk_thrs - y) ** blk_clmp

    y_txt = to_y(fg_rgb)
    y_bg = to_y(bg_rgb)
    if abs(y_bg - y_txt) < delta_y_min:
        return 0.0

    if y_bg > y_txt:
        sapc = (y_bg**norm_bg - y_txt**norm_txt) * scale_bow
        return 0.0 if sapc < lo_clip else (sapc - lo_bow_offset) * 100.0
    sapc = (y_bg**rev_bg - y_txt**rev_txt) * scale_wob
    return 0.0 if sapc > -lo_clip else (sapc + lo_wob_offset) * 100.0


def _check_unknown_keys(
    table: dict[str, Any], allowed: set[str], label: str, errors: list[str]
) -> None:
    for key in table:
        if key not in allowed:
            errors.append(f"{label}unknown field {key!r}")


def _resolve_state_color(color: str, state: str) -> str:
    if color != "state":
        return color
    if state in ("ready", "done"):
        return "ok"
    if state == "listening":
        return "accent"
    if state == "thinking":
        return "warn"
    return "error"


def _layer_signature(layer: dict[str, Any], state: str) -> tuple[Any, ...]:
    kind = layer["kind"]
    return (
        kind,
        _resolve_state_color(layer["color"], state),
        layer["x"],
        layer["y"],
        layer["w"],
        layer["h"],
        layer["opacity"],
        layer["motion"],
        layer["speed"],
        layer["count"],
        layer["sweep"],
        layer["thickness"],
        tuple(layer["frames"]),
        layer["voice"],
        kind == "stars" and state == "thinking",
    )


def _validate_layer(
    raw: Any, index: int, canvas: tuple[int, int], errors: list[str]
) -> dict[str, Any] | None:
    prefix = f"[[layer]] {index + 1}: "
    if not isinstance(raw, dict):
        errors.append(f"{prefix}expected table")
        return None
    _check_unknown_keys(raw, LAYER_KEYS, prefix, errors)

    layer = dict(DEFAULT_LAYER)
    layer["when"] = list(DEFAULT_LAYER["when"])
    layer["frames"] = list(DEFAULT_LAYER["frames"])

    if "kind" not in raw:
        errors.append(f"{prefix}missing required field 'kind'")
        return None

    for key, val in raw.items():
        if key not in LAYER_KEYS:
            continue
        if key == "kind":
            if not isinstance(val, str) or val not in LAYER_KINDS:
                errors.append(f"{prefix}invalid kind {val!r}")
                return None
            layer[key] = val
        elif key == "color":
            if not isinstance(val, str) or val not in COLOR_TOKENS:
                errors.append(f"{prefix}invalid color token {val!r}")
            else:
                layer[key] = val
        elif key == "when":
            if not isinstance(val, list) or not all(
                isinstance(s, str) and s in STATES for s in val
            ):
                errors.append(f"{prefix}when must be a list of state names")
            else:
                layer[key] = list(val)
        elif key in ("x", "y", "w", "h", "opacity", "speed", "count", "thickness"):
            if not _is_strict_int(val) or not (0 <= val <= 255):
                errors.append(f"{prefix}{key} must be an integer 0-255")
            else:
                layer[key] = val
        elif key == "sweep":
            if not _is_strict_int(val) or not (0 <= val <= 65535):
                errors.append(f"{prefix}sweep must be an integer 0-65535")
            else:
                layer[key] = val
        elif key == "motion":
            if not isinstance(val, str) or val not in LAYER_MOTIONS:
                errors.append(f"{prefix}invalid motion {val!r}")
            else:
                layer[key] = val
        elif key == "frames":
            if not isinstance(val, list) or not all(isinstance(f, str) for f in val):
                errors.append(f"{prefix}frames must be a list of strings")
            else:
                layer[key] = list(val)
        elif key == "voice":
            if not isinstance(val, bool):
                errors.append(f"{prefix}voice must be a boolean")
            else:
                layer[key] = val

    # Mirror Layer::problems()
    if (
        layer["x"] + layer["w"] > 100
        or layer["y"] + layer["h"] > 100
        or layer["w"] == 0
        or layer["h"] == 0
    ):
        errors.append(f"{prefix}x + w and y + h must stay within 1-100 percent")

    if layer["opacity"] > 100 or not (1 <= layer["speed"] <= 12):
        errors.append(f"{prefix}limits: opacity 0-100, speed 1-12")

    if (
        not (1 <= layer["count"] <= 60)
        or not (10 <= layer["sweep"] <= 360)
        or not (1 <= layer["thickness"] <= 8)
    ):
        errors.append(f"{prefix}limits: count 1-60, sweep 10-360, thickness 1-8")

    if layer["motion"] == "spin" and layer["kind"] != "ring":
        errors.append(f'{prefix}motion "spin" works on a ring only')

    if layer["kind"] != "sprite":
        if layer["frames"] or layer["voice"]:
            errors.append(f'{prefix}frames and voice belong to kind "sprite"')
        return layer

    # Sprite validation
    frames = layer["frames"]
    all_rows = [_rust_lines(f) for f in frames]
    cols = max((len(r) for rs in all_rows for r in rs), default=0)
    height = max((len(rs) for rs in all_rows), default=0)
    if not frames or len(frames) > MAX_FRAMES or cols == 0:
        errors.append(f"{prefix}a sprite needs 1-{MAX_FRAMES} frames")
        return layer

    if cols > MAX_COLS or height > MAX_ROWS:
        errors.append(f"{prefix}a frame may be {MAX_COLS} wide and {MAX_ROWS} high")

    for fi, frame in enumerate(frames):
        lines = all_rows[fi]
        if len(lines) != height or any(len(r) != cols for r in lines):
            errors.append(
                f"{prefix}frame {fi + 1}: every row must be {cols} characters and every frame {height} rows"
            )
        for ch in frame:
            if ch not in (".", " ", "\n") and ch not in SPRITE_CHAR_MAP:
                errors.append(
                    f"{prefix}frame {fi + 1}: {ch!r} is not one of . # a t m b o w e k"
                )
                break

    room_w = (canvas[0] * layer["w"]) // 100
    room_h = (canvas[1] * layer["h"]) // 100
    if room_w < cols or room_h < height:
        errors.append(
            f"{prefix}the {cols}x{height} sprite needs a bigger box than {room_w}x{room_h} pixels"
        )
    return layer


def validate_theme_data(
    raw_text: str,
    theme_id: str = "<input>",
    path: str = "",
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    contrast_results: dict[str, list[dict[str, Any]]] = {"dark": [], "light": []}

    result: dict[str, Any] = {
        "id": theme_id,
        "path": path,
        "name": "",
        "description": "",
        "ok": False,
        "layered": False,
        "errors": errors,
        "warnings": warnings,
        "contrast": contrast_results,
        "parsed": None,
    }

    try:
        data = tomllib.loads(raw_text)
    except tomllib.TOMLDecodeError as exc:
        errors.append(f"TOML parse error: {exc}")
        return result

    _check_unknown_keys(data, TOP_KEYS, "", errors)

    # Required top-level fields
    for req in ("name", "dark", "light"):
        if req not in data:
            errors.append(f"missing required field {req!r}")

    name = data.get("name", "")
    description = data.get("description", "")
    if "name" in data and not isinstance(name, str):
        errors.append("name must be a string")
        name = ""
    if "description" in data and not isinstance(description, str):
        errors.append("description must be a string")
        description = ""
    result["name"] = name
    result["description"] = description

    for label, text in (("name", name), ("description", description)):
        if _has_control_char(text):
            errors.append(f"{label} must not contain control characters")

    # Shape
    shape = dict(DEFAULT_SHAPE)
    if "shape" in data:
        raw_shape = data["shape"]
        if not isinstance(raw_shape, dict):
            errors.append("[shape] must be a table")
        else:
            _check_unknown_keys(raw_shape, SHAPE_KEYS, "[shape] ", errors)
            for k, v in raw_shape.items():
                if k not in SHAPE_KEYS:
                    continue
                if k == "preview_below":
                    if not isinstance(v, bool):
                        errors.append("[shape] preview_below must be a boolean")
                    else:
                        shape[k] = v
                else:
                    if not _is_strict_int(v) or not (0 <= v <= 255):
                        errors.append(f"[shape] {k} must be an integer 0-255")
                    else:
                        shape[k] = v
    if (
        shape["radius"] > 40
        or shape["border"] > 4
        or shape["padding_x"] > 32
        or shape["padding_y"] > 24
        or shape["gap"] > 24
    ):
        errors.append(
            "[shape] limits: radius 40, border 4, padding_x 32, padding_y 24, gap 24"
        )

    # Fonts
    fonts = dict(DEFAULT_FONTS)
    if "fonts" in data:
        raw_fonts = data["fonts"]
        if not isinstance(raw_fonts, dict):
            errors.append("[fonts] must be a table")
        else:
            _check_unknown_keys(raw_fonts, FONT_KEYS, "[fonts] ", errors)
            for k, v in raw_fonts.items():
                if k not in FONT_KEYS:
                    continue
                if not isinstance(v, str):
                    errors.append(f"[fonts] {k} must be a string")
                else:
                    fonts[k] = v
    for k in ("ui", "mono", "preview"):
        val = fonts[k]
        if not val.strip() or not all(
            c.isascii() and (c.isalnum() or c in " ,-_") for c in val
        ):
            errors.append(f"[fonts] {k}: use comma-separated font family names only")

    # Waveform
    waveform = dict(DEFAULT_WAVEFORM)
    if "waveform" in data:
        raw_wave = data["waveform"]
        if not isinstance(raw_wave, dict):
            errors.append("[waveform] must be a table")
        else:
            _check_unknown_keys(raw_wave, WAVEFORM_KEYS, "[waveform] ", errors)
            for k, v in raw_wave.items():
                if k not in WAVEFORM_KEYS:
                    continue
                if k == "style":
                    if not isinstance(v, str) or v not in WAVE_STYLES:
                        errors.append(f"[waveform] invalid style {v!r}")
                    else:
                        waveform[k] = v
                else:
                    if not _is_strict_int(v) or not (0 <= v <= 65535):
                        errors.append(f"[waveform] {k} must be an integer 0-65535")
                    else:
                        waveform[k] = v
    if not (24 <= waveform["width"] <= 320) or not (8 <= waveform["height"] <= 96):
        errors.append("[waveform] width must be 24-320 and height 8-96")

    # Show
    show = dict(DEFAULT_SHOW)
    if "show" in data:
        raw_show = data["show"]
        if not isinstance(raw_show, dict):
            errors.append("[show] must be a table")
        else:
            _check_unknown_keys(raw_show, SHOW_KEYS, "[show] ", errors)
            for k, v in raw_show.items():
                if k not in SHOW_KEYS:
                    continue
                if not isinstance(v, bool):
                    errors.append(f"[show] {k} must be a boolean")
                else:
                    show[k] = v

    # Words
    words = dict(DEFAULT_WORDS)
    if "words" in data:
        raw_words = data["words"]
        if not isinstance(raw_words, dict):
            errors.append("[words] must be a table")
        else:
            _check_unknown_keys(raw_words, WORDS_KEYS, "[words] ", errors)
            for k, v in raw_words.items():
                if k not in WORDS_KEYS:
                    continue
                if not isinstance(v, str):
                    errors.append(f"[words] {k} must be a string")
                else:
                    words[k] = v
    for k in ("ready", "listening", "thinking"):
        val = words[k]
        if len(val) > 32 or _has_control_char(val):
            errors.append(f"[words] {k}: at most 32 plain characters")

    # Palettes + WCAG + APCA + Halation warnings
    palettes: dict[str, dict[str, str]] = {}
    for mode in ("dark", "light"):
        raw_pal = data.get(mode)
        if not isinstance(raw_pal, dict):
            if mode in data:
                errors.append(f"[{mode}] must be a table")
            continue
        _check_unknown_keys(raw_pal, set(PALETTE_KEYS), f"[{mode}] ", errors)
        pal: dict[str, str] = {}
        for token in PALETTE_KEYS:
            if token not in raw_pal:
                errors.append(f"[{mode}] missing required field {token!r}")
                continue
            val = raw_pal[token]
            if not isinstance(val, str) or parse_rgb_u8(val) is None:
                errors.append(f"[{mode}] {token} = {val!r} is not #rrggbb")
            else:
                pal[token] = val
                low = val.lower()
                if low == "#000000" or low == "#ffffff":
                    warnings.append(
                        f"[{mode}] {token} uses pure {low} (halation risk)"
                    )
        palettes[mode] = pal

        for label, fg_tok, bg_tok, minimum in CONTRAST_RULES:
            fg_hex = pal.get(fg_tok)
            bg_hex = pal.get(bg_tok)
            if not fg_hex or not bg_hex:
                continue
            ratio = wcag_contrast(fg_hex, bg_hex)
            lc = apca_lc(fg_hex, bg_hex)
            if ratio is None or lc is None:
                continue
            passed = ratio >= minimum
            contrast_results[mode].append(
                {
                    "label": label,
                    "fg": fg_tok,
                    "bg": bg_tok,
                    "fg_hex": fg_hex,
                    "bg_hex": bg_hex,
                    "ratio": round(ratio, 2),
                    "min": minimum,
                    "ok": passed,
                    "apca_lc": round(lc, 2),
                }
            )
            if not passed:
                errors.append(
                    f"[{mode}] {label}: contrast {ratio:.2f} is below {minimum}"
                )

    # Layers
    layers: list[dict[str, Any]] = []
    raw_layers = data.get("layer", [])
    if "layer" in data and not isinstance(raw_layers, list):
        errors.append("layer must be an array of tables ([[layer]])")
        raw_layers = []
    if len(raw_layers) > MAX_LAYERS:
        errors.append(f"at most {MAX_LAYERS} layers")
    canvas = (waveform["width"], waveform["height"])
    for idx, raw_layer in enumerate(raw_layers):
        parsed_layer = _validate_layer(raw_layer, idx, canvas, errors)
        if parsed_layer is not None:
            layers.append(parsed_layer)

    # Headless state-distinctness & voice-reactivity check for layered themes
    if layers:
        result["layered"] = True
        sigs: dict[str, tuple[Any, ...]] = {}
        for state in STATES:
            active = [
                _layer_signature(layer, state)
                for layer in layers
                if not layer["when"] or state in layer["when"]
            ]
            sigs[state] = tuple(active)
        for i in range(len(STATES)):
            for j in range(i + 1, len(STATES)):
                sa, sb = STATES[i], STATES[j]
                if sigs[sa] == sigs[sb]:
                    errors.append(
                        f"layered theme states {sa!r} and {sb!r} have identical visible signatures"
                    )
        listening_active = [
            layer
            for layer in layers
            if not layer["when"] or "listening" in layer["when"]
        ]
        voice_reactive = any(
            l["kind"] in ("bars", "line", "dots", "meter")
            or l["motion"] == "lift"
            or l["voice"] is True
            for l in listening_active
        )
        if not voice_reactive:
            errors.append(
                'layered theme "listening" state has no voice-reactive element '
                '(bars, line, dots, meter, motion="lift", or voice=true)'
            )

    result["ok"] = len(errors) == 0
    if palettes.get("dark") and palettes.get("light"):
        result["parsed"] = {
            "id": theme_id,
            "name": name,
            "description": description,
            "shape": shape,
            "fonts": fonts,
            "waveform": waveform,
            "show": show,
            "words": words,
            "layers": layers,
            "dark": palettes["dark"],
            "light": palettes["light"],
        }
    return result


def validate_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return {
            "id": path.stem,
            "path": str(path),
            "name": "",
            "description": "",
            "ok": False,
            "layered": False,
            "errors": [f"cannot read file: {exc}"],
            "warnings": [],
            "contrast": {"dark": [], "light": []},
            "parsed": None,
        }
    return validate_theme_data(raw, theme_id=path.stem, path=str(path))


def parse_builtin_ids(theme_rs_path: Path = THEME_RS) -> list[tuple[str, str]]:
    """Extract (id, relative_toml_path) tuples from BUILTIN in theme.rs."""
    text = theme_rs_path.read_text(encoding="utf-8")
    m = re.search(
        r"pub\(crate\)\s+const\s+BUILTIN\s*:\s*&\[\(&str,\s*&str\)\]\s*=\s*&\[(.*?)\];",
        text,
        re.DOTALL,
    )
    if not m:
        raise ValueError(f"could not locate BUILTIN array in {theme_rs_path}")
    block = m.group(1)
    entries = re.findall(
        r'\(\s*"([^"]+)"\s*,\s*include_str!\("([^"]+)"\)\s*,?\s*\)',
        block,
        re.DOTALL,
    )
    return entries


def check_builtin_parity(
    themes_dir: Path = THEMES_DIR,
    theme_rs_path: Path = THEME_RS,
) -> dict[str, Any]:
    errors: list[str] = []
    disk_ids = sorted(p.stem for p in themes_dir.glob("*.toml"))
    try:
        builtin_entries = parse_builtin_ids(theme_rs_path)
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "disk_ids": disk_ids,
            "builtin_ids": [],
            "errors": [str(exc)],
        }

    builtin_ids = [item[0] for item in builtin_entries]
    if len(builtin_ids) != len(set(builtin_ids)):
        seen: set[str] = set()
        for bid in builtin_ids:
            if bid in seen:
                errors.append(f"duplicate BUILTIN entry {bid!r} in theme.rs")
            seen.add(bid)

    disk_set = set(disk_ids)
    builtin_set = set(builtin_ids)

    for tid in sorted(disk_set - builtin_set):
        errors.append(f"themes/{tid}.toml is missing from BUILTIN in theme.rs")
    for bid in sorted(builtin_set - disk_set):
        errors.append(f"BUILTIN entry {bid!r} in theme.rs has no themes/{bid}.toml")

    for bid, rel_path in builtin_entries:
        resolved = (theme_rs_path.parent / rel_path).resolve()
        expected = (themes_dir / f"{bid}.toml").resolve()
        if resolved != expected:
            errors.append(
                f"BUILTIN entry {bid!r} includes {rel_path!r}, expected themes/{bid}.toml"
            )

    return {
        "ok": len(errors) == 0,
        "disk_ids": disk_ids,
        "builtin_ids": builtin_ids,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# SVG HUD preview renderer (mirrors crates/paratype-app/src/canvas.rs)
# ---------------------------------------------------------------------------

_SAMPLE_BARS = {
    "ready": [0.08] * 20,
    "listening": [
        0.18,
        0.36,
        0.58,
        0.42,
        0.74,
        0.92,
        0.68,
        0.84,
        0.52,
        0.96,
        0.76,
        0.62,
        0.48,
        0.72,
        0.55,
        0.34,
        0.46,
        0.30,
        0.22,
        0.14,
    ],
    "thinking": [
        0.22,
        0.28,
        0.36,
        0.44,
        0.38,
        0.26,
        0.20,
        0.30,
        0.42,
        0.50,
        0.42,
        0.30,
        0.20,
        0.26,
        0.36,
        0.44,
        0.34,
        0.24,
        0.18,
        0.14,
    ],
    "done": [0.16, 0.24, 0.34, 0.28, 0.42, 0.32, 0.22, 0.16, 0.12, 0.10] * 2,
    "error": [0.10, 0.14, 0.08, 0.12] * 5,
}
_SAMPLE_LEVEL = {
    "ready": 0.22,
    "listening": 0.68,
    "thinking": 0.48,
    "done": 1.0,
    "error": 0.25,
}
_STATE_META = {
    "ready": ("Ready", "ok", "✓", "132 ms"),
    "listening": ("Listening…", "accent", "●", "2.4 s"),
    "thinking": ("Transcribing…", "warn", "●", "2.4 s"),
    "done": ("Typed", "ok", "✓", "132 ms"),
    "error": ("Mic error", "error", "✕", "err"),
}


def _tok_hex(token: str, pal: dict[str, str], state: str) -> str:
    resolved = _resolve_state_color(token, state)
    return pal.get(resolved, pal["accent"])


def _svg_arc_path(cx: float, cy: float, r: float, start_deg: float, sweep_deg: float) -> str:
    if sweep_deg >= 359.5:
        return (
            f"M {cx + r:.2f} {cy:.2f} "
            f"A {r:.2f} {r:.2f} 0 1 0 {cx - r:.2f} {cy:.2f} "
            f"A {r:.2f} {r:.2f} 0 1 0 {cx + r:.2f} {cy:.2f}"
        )
    s_rad = math.radians(start_deg)
    e_rad = math.radians(start_deg + sweep_deg)
    x1, y1 = cx + r * math.cos(s_rad), cy + r * math.sin(s_rad)
    x2, y2 = cx + r * math.cos(e_rad), cy + r * math.sin(e_rad)
    large = 1 if sweep_deg > 180.0 else 0
    return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 {large} 1 {x2:.2f} {y2:.2f}"


def _render_layer_svg(
    layer: dict[str, Any],
    cw: float,
    ch: float,
    pal: dict[str, str],
    state: str,
    clip_id: str,
    grad_id: str,
) -> tuple[str, str]:
    lx = layer["x"] / 100.0 * cw
    ly = layer["y"] / 100.0 * ch
    lw = layer["w"] / 100.0 * cw
    lh = layer["h"] / 100.0 * ch
    opacity = layer["opacity"] / 100.0
    color = _tok_hex(layer["color"], pal, state)
    kind = layer["kind"]
    level = _SAMPLE_LEVEL[state]
    bars = _SAMPLE_BARS[state]
    defs = f'<clipPath id="{clip_id}"><rect x="0" y="0" width="{lw:.2f}" height="{lh:.2f}"/></clipPath>'
    parts: list[str] = []

    if kind == "bars":
        n = len(bars)
        gap = 2.0
        bw = (lw - gap * (n - 1)) / n
        for i, val in enumerate(bars):
            lv = max(0.08, min(1.0, val))
            bh = max(2.0, lh * lv)
            bx = i * (bw + gap)
            by = (lh - bh) * 0.5
            parts.append(
                f'<rect x="{bx:.2f}" y="{by:.2f}" width="{max(1.5, bw):.2f}" height="{bh:.2f}" '
                f'rx="0.5" fill="{color}"/>'
            )
    elif kind == "line":
        n = len(bars)
        step = lw / max(1, n - 1)
        pts = []
        for i, val in enumerate(bars):
            lv = max(0.08, min(1.0, val))
            swing = -0.5 if i % 2 == 0 else 0.5
            py = lh * 0.5 + swing * max(1.0, lh - 2.0) * lv
            pts.append(f"{i * step:.2f},{py:.2f}")
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" '
            f'stroke-width="1.5" stroke-linejoin="round"/>'
        )
    elif kind == "dots":
        sampled = bars[::2]
        step = lw / max(1, len(sampled))
        for i, val in enumerate(sampled):
            lv = max(0.08, min(1.0, val))
            r = min(lh * 0.5, step * 0.5 * (0.35 + 0.65 * lv))
            cx = (i + 0.5) * step
            parts.append(f'<circle cx="{cx:.2f}" cy="{lh * 0.5:.2f}" r="{r:.2f}" fill="{color}"/>')
    elif kind == "meter":
        count = layer["count"]
        along = lw if lw >= lh else lh
        size = (along + 2.0) / count - 2.0
        lit = max(1, math.ceil(level * count))
        for i in range(min(count, lit)):
            at = i * (size + 2.0)
            if lw >= lh:
                parts.append(
                    f'<rect x="{at:.2f}" y="0" width="{max(1.0, size):.2f}" height="{lh:.2f}" fill="{color}"/>'
                )
            else:
                parts.append(
                    f'<rect x="0" y="{lh - at - size:.2f}" width="{lw:.2f}" height="{max(1.0, size):.2f}" fill="{color}"/>'
                )
    elif kind == "ring":
        thick = float(layer["thickness"])
        radius = (min(lw, lh) - thick) * 0.5
        if radius > 0:
            start = -90.0 if layer["motion"] != "spin" else -35.0
            d = _svg_arc_path(lw * 0.5, lh * 0.5, radius, start, float(layer["sweep"]))
            parts.append(
                f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{thick:.1f}" '
                f'stroke-linecap="round"/>'
            )
    elif kind == "stars":
        warp = state == "thinking"
        for i in range(layer["count"]):
            depth = 0.35 + 0.65 * ((i * 0.754877 + 0.37) % 1.0)
            sx = lw - (((i * 0.618034 + 0.37) % 1.0) * lw)
            sy = ((i * 0.569840 + 0.37) % 1.0) * max(1.0, lh - 1.5)
            slen = 14.0 * depth if warp else 1.5
            sx = max(0.0, sx - slen * 0.5)
            parts.append(
                f'<rect x="{sx:.2f}" y="{sy:.2f}" width="{slen:.2f}" height="1.5" '
                f'fill="{color}" fill-opacity="{depth:.2f}"/>'
            )
    elif kind == "beam":
        defs += (
            f'<linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0%" stop-color="{color}" stop-opacity="{opacity * 0.8:.2f}"/>'
            f'<stop offset="100%" stop-color="{color}" stop-opacity="{opacity * 0.15:.2f}"/>'
            f"</linearGradient>"
        )
        parts.append(
            f'<polygon points="{lw * 0.38:.2f},0 {lw * 0.62:.2f},0 {lw:.2f},{lh:.2f} 0,{lh:.2f}" '
            f'fill="url(#{grad_id})"/>'
        )
    elif kind == "sprite":
        frames = layer["frames"]
        if frames:
            if layer["voice"]:
                idx = min(len(frames) - 1, int(level * len(frames)))
            else:
                idx = 0
            lines = _rust_lines(frames[idx])
            height = len(lines)
            cols = max((len(r) for r in lines), default=0)
            if cols > 0 and height > 0:
                cell = max(1.0, math.floor(min(lw / cols, lh / height)))
                left = math.floor((lw - cell * cols) * 0.5)
                spare = lh - cell * height
                if layer["motion"] == "lift":
                    top = round(spare * (1.0 - level))
                else:
                    top = round(spare * 0.5)
                for y, row in enumerate(lines):
                    for x, ch in enumerate(row):
                        if ch in (".", " "):
                            continue
                        if ch == "#":
                            px_color = color
                        elif ch in SPRITE_CHAR_MAP and SPRITE_CHAR_MAP[ch] is not None:
                            px_color = pal[SPRITE_CHAR_MAP[ch]]  # type: ignore[index]
                        else:
                            continue
                        parts.append(
                            f'<rect x="{left + x * cell:.1f}" y="{top + y * cell:.1f}" '
                            f'width="{cell:.1f}" height="{cell:.1f}" fill="{px_color}"/>'
                        )

    group = (
        f'<g transform="translate({lx:.2f},{ly:.2f})" clip-path="url(#{clip_id})" '
        f'opacity="{opacity:.2f}">{"".join(parts)}</g>'
    )
    return defs, group


def _render_hud_svg(
    theme: dict[str, Any],
    mode: str,
    state: str,
    uid_prefix: str,
) -> str:
    pal = theme[mode]
    shape = theme["shape"]
    wf = theme["waveform"]
    words = theme["words"]
    layers = theme["layers"] or [
        {
            **DEFAULT_LAYER,
            "kind": wf["style"],
            "color": "accent",
            "when": [],
        }
    ]

    label, status_tok, mark, tele = _STATE_META[state]
    if state == "ready" and words["ready"]:
        label = words["ready"]
    elif state == "listening" and words["listening"]:
        label = words["listening"]
    elif state == "thinking" and words["thinking"]:
        label = words["thinking"]

    cw, ch = float(wf["width"]), float(wf["height"])
    rad = min(int(shape["radius"]), 18)
    bw = int(shape["border"])
    gap = min(int(shape["gap"]), 8)

    bar_pad_x = 10
    bar_pad_y = 6
    dot_zone = 20
    btn_zone = 0
    if theme["show"]["settings"]:
        btn_zone += 18
    if theme["show"]["quit"]:
        btn_zone += 18
    if btn_zone > 0:
        btn_zone += 4

    inner_w = max(210.0, dot_zone + cw + btn_zone + bar_pad_x * 2)
    bar_h = ch + bar_pad_y * 2
    status_h = 22 if theme["show"]["status"] else 0
    total_w = inner_w + 4
    total_h = bar_h + (gap + status_h if status_h else 0) + 4

    bar_border = pal["border"]
    if state == "listening":
        bar_border = pal["accent"]
    elif state == "error":
        bar_border = pal["error"]

    status_color = pal["text"]
    if state in ("ready", "done"):
        status_color = pal["ok"]
    elif state == "listening":
        status_color = pal["warn"]
    elif state == "error":
        status_color = pal["error"]

    defs_list: list[str] = []
    groups: list[str] = []
    active = [l for l in layers if not l["when"] or state in l["when"]]
    for li, layer in enumerate(active):
        d, g = _render_layer_svg(
            layer,
            cw,
            ch,
            pal,
            state,
            f"{uid_prefix}-c{li}",
            f"{uid_prefix}-g{li}",
        )
        defs_list.append(d)
        groups.append(g)

    bx, by = 2.0, 2.0
    canvas_x = bx + bar_pad_x + dot_zone
    canvas_y = by + bar_pad_y

    # Joined card vs separated pills
    bar_rx = rad
    if status_h and gap == 0:
        bar_path = (
            f"M {bx + rad},{by} H {bx + inner_w - rad} "
            f"Q {bx + inner_w},{by} {bx + inner_w},{by + rad} "
            f"V {by + bar_h} H {bx} V {by + rad} "
            f"Q {bx},{by} {bx + rad},{by} Z"
        )
        sy = by + bar_h
        status_path = (
            f"M {bx},{sy} H {bx + inner_w} "
            f"V {sy + status_h - rad} "
            f"Q {bx + inner_w},{sy + status_h} {bx + inner_w - rad},{sy + status_h} "
            f"H {bx + rad} "
            f"Q {bx},{sy + status_h} {bx},{sy + status_h - rad} Z"
        )
        bar_shape = (
            f'<path d="{bar_path}" fill="{pal["surface"]}" '
            f'stroke="{bar_border}" stroke-width="{bw}"/>'
        )
        status_shape = (
            f'<path d="{status_path}" fill="{pal["surface"]}" '
            f'stroke="{pal["border"]}" stroke-width="{bw}"/>'
        )
    else:
        bar_shape = (
            f'<rect x="{bx}" y="{by}" width="{inner_w:.1f}" height="{bar_h:.1f}" '
            f'rx="{bar_rx}" fill="{pal["surface"]}" stroke="{bar_border}" stroke-width="{bw}"/>'
        )
        sy = by + bar_h + gap
        status_shape = (
            f'<rect x="{bx}" y="{sy}" width="{inner_w:.1f}" height="{status_h:.1f}" '
            f'rx="{min(bar_rx, 11)}" fill="{pal["surface"]}" stroke="{pal["border"]}" stroke-width="{bw}"/>'
            if status_h
            else ""
        )

    rec_fill = pal["accent"] if state == "listening" else pal["chip"]
    rec_dot = pal["accent_ink"] if state == "listening" else pal["muted"]
    btns_svg = ""
    btn_x = bx + inner_w - bar_pad_x - 14
    if theme["show"]["quit"]:
        btns_svg += (
            f'<rect x="{btn_x:.1f}" y="{by + bar_h * 0.5 - 7:.1f}" width="14" height="14" rx="{min(rad, 5)}" '
            f'fill="{pal["chip"]}" stroke="{pal["border"]}" stroke-width="0.7"/>'
            f'<text x="{btn_x + 7:.1f}" y="{by + bar_h * 0.5 + 3.2:.1f}" font-size="9" '
            f'text-anchor="middle" fill="{pal["text"]}" font-family="ui-monospace, monospace">×</text>'
        )
        btn_x -= 18
    if theme["show"]["settings"]:
        btns_svg += (
            f'<rect x="{btn_x:.1f}" y="{by + bar_h * 0.5 - 7:.1f}" width="14" height="14" rx="{min(rad, 5)}" '
            f'fill="{pal["chip"]}" stroke="{pal["border"]}" stroke-width="0.7"/>'
            f'<circle cx="{btn_x + 7:.1f}" cy="{by + bar_h * 0.5:.1f}" r="2.6" '
            f'fill="none" stroke="{pal["text"]}" stroke-width="1"/>'
        )

    status_text_svg = ""
    if status_h:
        short_label = html.escape(label if len(label) <= 19 else label[:18] + "…")
        status_text_svg = (
            f'<text x="{bx + 9:.1f}" y="{sy + 14.5:.1f}" font-size="9.5" font-weight="600" '
            f'fill="{status_color}" font-family="system-ui, sans-serif">{mark} {short_label}</text>'
            f'<text x="{bx + inner_w - 9:.1f}" y="{sy + 14.5:.1f}" font-size="8.5" '
            f'text-anchor="end" fill="{pal["muted"]}" font-family="ui-monospace, monospace">{tele}</text>'
        )

    return (
        f'<svg class="hud-svg hud-{mode}" viewBox="0 0 {total_w:.1f} {total_h:.1f}" '
        f'width="100%" aria-hidden="true" shape-rendering="geometricPrecision">'
        f'<defs>{"".join(defs_list)}</defs>'
        f'{bar_shape}'
        f'<rect x="{bx + bar_pad_x:.1f}" y="{by + bar_h * 0.5 - 7.5:.1f}" width="15" height="15" '
        f'rx="{min(rad, 7)}" fill="{rec_fill}" stroke="{bar_border}" stroke-width="0.8"/>'
        f'<circle cx="{bx + bar_pad_x + 7.5:.1f}" cy="{by + bar_h * 0.5:.1f}" r="3.2" fill="{rec_dot}"/>'
        f'<g transform="translate({canvas_x:.1f},{canvas_y:.1f})">{"".join(groups)}</g>'
        f'{btns_svg}'
        f'{status_shape}'
        f'{status_text_svg}'
        f"</svg>"
    )


def _contrast_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    text_pairs = [c for c in items if c["min"] >= 4.5]
    min_ratio = min((c["ratio"] for c in text_pairs), default=0.0)
    min_lc = min((abs(c["apca_lc"]) for c in text_pairs), default=0.0)
    if min_ratio >= 7.0:
        grade = "AAA"
    elif min_ratio >= 4.5:
        grade = "AA"
    else:
        grade = "FAIL"
    return {"min_ratio": round(min_ratio, 2), "min_lc": round(min_lc, 1), "grade": grade}


def generate_preview_html(results: list[dict[str, Any]], out_path: Path) -> None:
    valid = [r for r in results if r.get("parsed") is not None]
    new_count = sum(1 for r in valid if r["id"] in NEW_CRAFT_IDS)
    classic_count = len(valid) - new_count
    warn_count = sum(len(r["warnings"]) for r in valid)
    fail_count = sum(1 for r in results if not r["ok"])

    cards_html: list[str] = []
    for r in valid:
        t = r["parsed"]
        tid = r["id"]
        group = "craft" if tid in NEW_CRAFT_IDS else "classic"
        group_label = "New Craft" if group == "craft" else "Classic"
        dark_sum = _contrast_summary(r["contrast"]["dark"])
        light_sum = _contrast_summary(r["contrast"]["light"])
        shape = t["shape"]
        wf = t["waveform"]

        states_html = []
        for state in STATES:
            svg_dark = _render_hud_svg(t, "dark", state, f"{tid}-d-{state}")
            svg_light = _render_hud_svg(t, "light", state, f"{tid}-l-{state}")
            st_title = state.capitalize()
            states_html.append(
                f'<div class="hud-cell">'
                f'<span class="hud-state-label">{html.escape(st_title)}</span>'
                f'<div class="hud-stage" data-state="{state}">'
                f'{svg_dark}{svg_light}'
                f"</div></div>"
            )

        hal_badge = ""
        if r["warnings"]:
            n_w = len(r["warnings"])
            hal_title = html.escape("; ".join(r["warnings"]))
            hal_badge = (
                f'<span class="pill pill-warn" title="{hal_title}">'
                f'{n_w} halation note{"s" if n_w != 1 else ""}</span>'
            )
        else:
            hal_badge = '<span class="pill pill-ok">0 halation</span>'

        swatch_tokens = ("well", "surface", "chip", "text", "muted", "accent", "ok", "warn", "error")
        dark_sw = "".join(
            f'<span class="sw" style="background:{t["dark"][k]}" title="dark {k}: {t["dark"][k]}"></span>'
            for k in swatch_tokens
        )
        light_sw = "".join(
            f'<span class="sw" style="background:{t["light"][k]}" title="light {k}: {t["light"][k]}"></span>'
            for k in swatch_tokens
        )

        # Full 10-pair contrast ledger rows per mode
        ledger_rows = []
        for mode in ("dark", "light"):
            for c in r["contrast"][mode]:
                cls = "pass-cell" if c["ok"] else "fail-cell"
                tier = "AAA" if c["ratio"] >= 7.0 else ("AA" if c["ok"] else "FAIL")
                ledger_rows.append(
                    f"<tr><td>{mode}</td><td>{html.escape(c['label'])}</td>"
                    f'<td class="mono">{c["fg_hex"]} / {c["bg_hex"]}</td>'
                    f'<td class="mono">{c["ratio"]:.2f}:1</td>'
                    f'<td class="mono">Lc {c["apca_lc"]:+.1f}</td>'
                    f'<td class="{cls}">{tier}</td></tr>'
                )

        search_blob = html.escape(f"{tid} {t['name']} {t['description']} {group}".lower())
        cards_html.append(
            f'<article class="theme-card" data-group="{group}" data-id="{html.escape(tid)}" data-search="{search_blob}">'
            f'<header class="card-head">'
            f'<div class="card-title-row">'
            f'<h3>{html.escape(t["name"])}</h3>'
            f'<div class="badges">'
            f'<span class="pill pill-id mono">{html.escape(tid)}</span>'
            f'<span class="pill pill-group {"pill-craft" if group == "craft" else ""}">{group_label}</span>'
            f"</div></div>"
            f'<p class="card-desc">{html.escape(t["description"])}</p>'
            f'<div class="meta-strip mono">'
            f'<span>r={shape["radius"]}px</span>'
            f'<span>b={shape["border"]}px</span>'
            f'<span>gap={shape["gap"]}px</span>'
            f'<span>{wf["width"]}×{wf["height"]} {wf["style"]}</span>'
            f'<span>{"layered (" + str(len(t["layers"])) + ")" if t["layers"] else "waveform"}</span>'
            f"</div>"
            f"</header>"
            f'<div class="hud-grid">{"".join(states_html)}</div>'
            f'<footer class="card-foot">'
            f'<div class="swatch-row">'
            f'<div class="swatches sw-dark" aria-label="Dark palette">{dark_sw}</div>'
            f'<div class="swatches sw-light" aria-label="Light palette">{light_sw}</div>'
            f"</div>"
            f'<div class="score-pills">'
            f'<span class="pill pill-score mono">Dark min {dark_sum["min_ratio"]:.2f}:1 ({dark_sum["grade"]}) · |Lc| {dark_sum["min_lc"]:.0f}</span>'
            f'<span class="pill pill-score mono">Light min {light_sum["min_ratio"]:.2f}:1 ({light_sum["grade"]}) · |Lc| {light_sum["min_lc"]:.0f}</span>'
            f"{hal_badge}"
            f"</div>"
            f'<details class="ledger">'
            f'<summary>Contrast &amp; APCA ledger (20 pairs)</summary>'
            f'<div class="table-wrap"><table class="ledger-table">'
            f"<thead><tr><th>Mode</th><th>Pair</th><th>Hex</th><th>WCAG</th><th>APCA</th><th>Grade</th></tr></thead>"
            f'<tbody>{"".join(ledger_rows)}</tbody>'
            f"</table></div></details>"
            f"</footer></article>"
        )

    doc = f"""<!doctype html>
<html lang="en" data-mode="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Paratype HUD Theme Showcase</title>
<style>
  /* Solar Vellum (Cobalt Blueprint Edition) — Dark default, 1-click Light toggle */
  :root, :root[data-mode="dark"], :root:not([data-mode]) {{
    --bg: #09192d;
    --surface: #12243a;
    --surface-2: #1c314a;
    --border: #2f4763;
    --border-strong: #51759b;
    --ink: #f4f0e6;
    --muted: #afc0d1;
    --accent: #f7be5f;
    --accent-ink: #061325;
    --accent-2: #6fcaed;
    --ok: #74d499;
    --warn: #f0c665;
    --err: #f88684;
    --grid-line: rgba(111, 202, 237, 0.06);
  }}
  :root[data-mode="light"] {{
    --bg: #f2ede0;
    --surface: #faf6ee;
    --surface-2: #e7e0d0;
    --border: #cfc6b3;
    --border-strong: #5b7690;
    --ink: #081e3e;
    --muted: #3d5069;
    --accent: #773e0c;
    --accent-ink: #faf7f0;
    --accent-2: #1d4d87;
    --ok: #16623a;
    --warn: #7f4c03;
    --err: #932325;
    --grid-line: rgba(29, 77, 135, 0.06);
  }}
  *, *::before, *::after {{ box-sizing: border-box; }}
  html {{ font-size: 16px; }}
  body {{
    margin: 0;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.55;
    color: var(--ink);
    background-color: var(--bg);
    background-image:
      linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
      linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
    background-size: 28px 28px;
    min-height: 100vh;
  }}
  .skip-link {{
    position: fixed;
    left: 12px;
    top: 12px;
    z-index: 100;
    padding: 8px 14px;
    background: var(--accent);
    color: var(--accent-ink);
    border-radius: 5px;
    font-weight: 700;
    text-decoration: none;
    opacity: 0;
    pointer-events: none;
  }}
  .skip-link:focus {{ opacity: 1; pointer-events: auto; }}
  :focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 28px 20px 56px; }}
  .masthead {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 18px;
    padding-bottom: 22px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 22px;
  }}
  .eyebrow {{
    margin: 0 0 4px;
    font-size: 12px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent-2);
    font-weight: 700;
  }}
  h1 {{
    margin: 0 0 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: clamp(1.5rem, 3.2vw, 2.25rem);
    line-height: 1.2;
    letter-spacing: -0.02em;
  }}
  .lead {{ margin: 0; max-width: 66ch; color: var(--muted); font-size: 0.96rem; }}
  .stats-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
  }}
  .stat-chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 5px;
    font-size: 12px;
    color: var(--ink);
  }}
  .stat-chip strong {{ color: var(--accent); }}
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 22px;
    padding: 12px 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  .tab-group {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  button, .search-input {{
    font: inherit;
    font-size: 13px;
    border-radius: 5px;
    border: 1px solid var(--border-strong);
    background: var(--surface-2);
    color: var(--ink);
    padding: 7px 12px;
    cursor: pointer;
    transition: border-color 180ms cubic-bezier(0.22, 1, 0.36, 1), background-color 180ms cubic-bezier(0.22, 1, 0.36, 1);
  }}
  button:hover {{ border-color: var(--accent); }}
  button[aria-pressed="true"] {{
    background: var(--accent);
    color: var(--accent-ink);
    border-color: var(--accent);
    font-weight: 700;
  }}
  .search-wrap {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .search-input {{ min-width: 190px; cursor: text; background: var(--bg); }}
  .search-input::placeholder {{ color: var(--muted); }}
  .section-heading {{
    margin: 0 0 14px;
    font-size: 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    color: var(--muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, 560px), 1fr));
    gap: 20px;
  }}
  .grid > * {{ min-width: 0; }}
  .theme-card {{
    display: flex;
    flex-direction: column;
    gap: 14px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px;
  }}
  .theme-card[data-group="craft"] {{ border-color: var(--border-strong); }}
  .theme-card[hidden] {{ display: none; }}
  .card-title-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .card-title-row h3 {{
    margin: 0;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 1.08rem;
  }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .card-desc {{ margin: 6px 0 8px; color: var(--muted); font-size: 0.9rem; }}
  .meta-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 12px;
    font-size: 11.5px;
    color: var(--muted);
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--ink);
  }}
  .pill-craft {{ border-color: var(--accent); color: var(--accent); background: var(--bg); }}
  .pill-ok {{ border-color: var(--ok); color: var(--ok); background: var(--bg); }}
  .pill-warn {{ border-color: var(--warn); color: var(--warn); background: var(--bg); }}
  .hud-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 195px), 1fr));
    gap: 10px;
  }}
  .hud-grid > * {{ min-width: 0; }}
  .hud-cell {{
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding: 8px;
    border-radius: 6px;
    background: var(--bg);
    border: 1px solid var(--border);
  }}
  .hud-state-label {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  .hud-stage {{ display: block; width: 100%; }}
  .hud-svg {{ display: block; width: 100%; height: auto; }}
  :root[data-mode="dark"] .hud-light,
  :root:not([data-mode]) .hud-light {{ display: none; }}
  :root[data-mode="light"] .hud-dark {{ display: none; }}
  .card-foot {{ display: flex; flex-direction: column; gap: 10px; margin-top: auto; }}
  .swatch-row {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .swatches {{ display: inline-flex; border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }}
  .sw {{ width: 18px; height: 14px; display: block; }}
  :root[data-mode="dark"] .sw-light,
  :root:not([data-mode]) .sw-light {{ display: none; }}
  :root[data-mode="light"] .sw-dark {{ display: none; }}
  .score-pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .ledger {{ border-top: 1px solid var(--border); padding-top: 8px; }}
  .ledger summary {{
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    color: var(--accent-2);
    list-style-position: inside;
  }}
  .table-wrap {{ overflow-x: auto; margin-top: 8px; }}
  .ledger-table {{
    width: 100%;
    min-width: 480px;
    border-collapse: collapse;
    font-size: 11.5px;
  }}
  .ledger-table th, .ledger-table td {{
    text-align: left;
    padding: 4px 8px;
    border-bottom: 1px solid var(--border);
  }}
  .ledger-table th {{ color: var(--muted); font-weight: 700; }}
  .pass-cell {{ color: var(--ok); font-weight: 700; }}
  .fail-cell {{ color: var(--err); font-weight: 700; }}
  .empty-state {{
    padding: 28px;
    text-align: center;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--muted);
  }}
  .page-foot {{
    margin-top: 36px;
    padding-top: 16px;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 12.5px;
  }}
  @media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{ transition-duration: 0ms !important; animation-duration: 0ms !important; }}
  }}
  @media (max-width: 600px) {{
    .wrap {{ padding: 18px 12px 40px; }}
    .theme-card {{ padding: 14px; }}
  }}
</style>
</head>
<body>
<a class="skip-link" href="#main">Skip to themes</a>
<div class="wrap">
  <header class="masthead">
    <div>
      <p class="eyebrow mono">Paratype · Zero-Dependency Theme Verifier</p>
      <h1>Paratype HUD Theme Showcase</h1>
      <p class="lead">
        Headless preview of built-in HUD themes rendered directly from TOML palettes, shapes, sprites, and layers.
        Every state (ready, listening, thinking, done, error) is checked for distinct geometry, voice reactivity,
        WCAG 2.2 contrast, and APCA-W3 Lc legibility.
      </p>
      <div class="stats-row mono">
        <span class="stat-chip"><strong>{len(valid)}</strong> built-in themes</span>
        <span class="stat-chip"><strong>{fail_count}</strong> verifier errors</span>
        <span class="stat-chip"><strong>{warn_count}</strong> halation notes</span>
        <span class="stat-chip"><strong>20</strong> contrast pairs / theme</span>
      </div>
    </div>
    <div>
      <button id="mode-toggle" type="button" aria-pressed="false" aria-label="Toggle light or dark mode">
        Switch to Light
      </button>
    </div>
  </header>

  <main id="main">
    <h2 class="section-heading">Browse &amp; Filter Themes</h2>
    <div class="controls-bar" role="region" aria-label="Theme filters">
      <div class="tab-group" role="group" aria-label="Theme groups">
        <button type="button" class="filter-btn" data-filter="all" aria-pressed="true">All ({len(valid)})</button>
        <button type="button" class="filter-btn" data-filter="craft" aria-pressed="false">New Craft ({new_count})</button>
        <button type="button" class="filter-btn" data-filter="classic" aria-pressed="false">Classic ({classic_count})</button>
      </div>
      <div class="search-wrap">
        <label class="mono" for="theme-search" style="font-size:12px;color:var(--muted);">Filter</label>
        <input id="theme-search" class="search-input" type="search" placeholder="Search name, id, style…" aria-label="Filter themes by name, id, or description">
      </div>
    </div>

    <div id="theme-grid" class="grid">
      {"".join(cards_html)}
    </div>
    <p id="empty-state" class="empty-state" hidden>No themes match the current filter.</p>
  </main>

  <footer class="page-foot">
    Generated by <code class="mono">scripts/verify_theme.py --all --preview-html</code>.
    Self-contained offline HTML: zero CDNs, zero external fonts, zero runtime network calls.
  </footer>
</div>

<script>
(function () {{
  const root = document.documentElement;
  const modeBtn = document.getElementById('mode-toggle');
  const filterBtns = Array.from(document.querySelectorAll('.filter-btn'));
  const searchInput = document.getElementById('theme-search');
  const cards = Array.from(document.querySelectorAll('.theme-card'));
  const emptyState = document.getElementById('empty-state');
  let activeFilter = 'all';

  function setMode(mode) {{
    root.setAttribute('data-mode', mode);
    const isLight = mode === 'light';
    modeBtn.setAttribute('aria-pressed', String(isLight));
    modeBtn.textContent = isLight ? 'Switch to Dark' : 'Switch to Light';
  }}

  modeBtn.addEventListener('click', function () {{
    const next = root.getAttribute('data-mode') === 'light' ? 'dark' : 'light';
    setMode(next);
  }});

  function applyFilters() {{
    const q = searchInput.value.trim().toLowerCase();
    let shown = 0;
    for (const card of cards) {{
      const groupOk = activeFilter === 'all' || card.dataset.group === activeFilter;
      const queryOk = !q || (card.dataset.search || '').includes(q);
      const visible = groupOk && queryOk;
      card.hidden = !visible;
      if (visible) shown += 1;
    }}
    emptyState.hidden = shown > 0;
  }}

  for (const btn of filterBtns) {{
    btn.addEventListener('click', function () {{
      activeFilter = btn.dataset.filter || 'all';
      for (const b of filterBtns) {{
        b.setAttribute('aria-pressed', String(b === btn));
      }}
      applyFilters();
    }});
  }}

  searchInput.addEventListener('input', applyFilters);
  setMode('dark');
}})();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def _print_human(results: list[dict[str, Any]], parity: dict[str, Any] | None) -> None:
    for r in results:
        status = "ok" if r["ok"] else "FAIL"
        label = r["name"] or r["id"]
        dark_s = _contrast_summary(r["contrast"]["dark"]) if r["contrast"]["dark"] else None
        light_s = _contrast_summary(r["contrast"]["light"]) if r["contrast"]["light"] else None
        extra = ""
        if dark_s and light_s:
            extra = (
                f"  [dark min {dark_s['min_ratio']:.2f}:1 {dark_s['grade']} |Lc| {dark_s['min_lc']:.0f}; "
                f"light min {light_s['min_ratio']:.2f}:1 {light_s['grade']} |Lc| {light_s['min_lc']:.0f}]"
            )
        print(f"{status}: {r['id']} ({label}){extra}")
        for err in r["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
        for warn in r["warnings"]:
            print(f"  WARN:  {warn}")
    if parity is not None:
        if parity["ok"]:
            print(
                f"ok: BUILTIN parity ({len(parity['disk_ids'])} files == {len(parity['builtin_ids'])} entries)"
            )
        else:
            print("FAIL: BUILTIN parity", file=sys.stderr)
            for err in parity["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Headless validator & HTML showcase generator for Paratype HUD themes."
    )
    parser.add_argument("files", nargs="*", help="Theme TOML file(s) to validate")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Validate every themes/*.toml and check bidirectional BUILTIN parity with theme.rs",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument(
        "--preview-html",
        metavar="PATH",
        help="Write a self-contained interactive HTML theme showcase",
    )
    args = parser.parse_args(argv)

    if not args.all and not args.files:
        parser.error("pass one or more theme TOML files, or --all")

    targets: list[Path] = []
    if args.all:
        targets.extend(sorted(THEMES_DIR.glob("*.toml")))
    for f in args.files:
        targets.append(Path(f))

    results = [validate_file(p) for p in targets]
    parity = check_builtin_parity() if args.all else None

    if args.preview_html:
        generate_preview_html(results, Path(args.preview_html))

    passed = sum(1 for r in results if r["ok"])
    failed = len(results) - passed
    parity_ok = True if parity is None else parity["ok"]
    all_ok = failed == 0 and parity_ok

    if args.json:
        public_results = []
        for r in results:
            item = dict(r)
            item.pop("parsed", None)
            public_results.append(item)
        payload = {
            "ok": all_ok,
            "themes_checked": len(results),
            "passed": passed,
            "failed": failed,
            "warnings": sum(len(r["warnings"]) for r in results),
            "parity": parity,
            "themes": public_results,
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_human(results, parity)
        if args.preview_html:
            print(f"wrote preview: {args.preview_html}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
