"""Unit tests for scripts/verify_theme.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_theme as vt

BASE_THEME = """\
name = "Test Theme"
description = "Clean test theme."

[dark]
well = "#101620"
surface = "#182130"
chip = "#223045"
text = "#f2eee4"
muted = "#b2c0d2"
border = "#4a6280"
accent = "#f2be5c"
accent_ink = "#101620"
ok = "#6ed4a4"
warn = "#f2c46d"
error = "#f88684"

[light]
well = "#f0ebe0"
surface = "#faf6ee"
chip = "#e5dfd2"
text = "#101e34"
muted = "#40526a"
border = "#6b7f96"
accent = "#773e0c"
accent_ink = "#faf6ee"
ok = "#16623a"
warn = "#7f4c03"
error = "#932325"
"""

LAYERED_BASE = (
    BASE_THEME
    + """
[waveform]
width = 100
height = 40

[[layer]]
kind = "sprite"
color = "ok"
when = ["ready"]
x = 40
y = 20
w = 20
h = 60
frames = [\"\"\"
.#.
###
.#.
\"\"\"]

[[layer]]
kind = "meter"
color = "accent"
when = ["listening"]
x = 10
y = 30
w = 80
h = 40
count = 10

[[layer]]
kind = "ring"
color = "warn"
when = ["thinking"]
x = 30
y = 10
w = 40
h = 80
sweep = 260
thickness = 2
motion = "spin"

[[layer]]
kind = "ring"
color = "ok"
when = ["done"]
x = 30
y = 10
w = 40
h = 80
sweep = 360
thickness = 2

[[layer]]
kind = "sprite"
color = "error"
when = ["error"]
x = 40
y = 20
w = 20
h = 60
motion = "blink"
frames = [\"\"\"
#.#
.#.
#.#
\"\"\"]
"""
)


class VerifyThemeTests(unittest.TestCase):
    def test_valid_minimal_theme_passes(self) -> None:
        res = vt.validate_theme_data(BASE_THEME, theme_id="minimal")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["warnings"], [])
        self.assertEqual(len(res["contrast"]["dark"]), 10)
        self.assertEqual(len(res["contrast"]["light"]), 10)

    def test_rejects_bad_hex_and_css_injection(self) -> None:
        bad = BASE_THEME.replace("#f2be5c", "red; } * { color: red")
        res = vt.validate_theme_data(bad, theme_id="inject")
        self.assertFalse(res["ok"])
        self.assertTrue(any("not #rrggbb" in e for e in res["errors"]), res["errors"])

    def test_rejects_unknown_toml_key(self) -> None:
        bad = BASE_THEME + "\n[shapes]\nradius = 2\n"
        res = vt.validate_theme_data(bad, theme_id="unknown-key")
        self.assertFalse(res["ok"])
        self.assertTrue(any("unknown field 'shapes'" in e for e in res["errors"]), res["errors"])

    def test_rejects_control_char_escape_in_name_desc_and_words(self) -> None:
        for field_line in (
            ('name = "Test Theme"', 'name = "Bad\\u001b]52;c;AA\\u0007"'),
            ('description = "Clean test theme."', 'description = "Bad\\u0007desc"'),
        ):
            bad = BASE_THEME.replace(field_line[0], field_line[1])
            res = vt.validate_theme_data(bad, theme_id="ctrl")
            self.assertFalse(res["ok"])
            self.assertTrue(any("control characters" in e for e in res["errors"]), res["errors"])

        bad_words = BASE_THEME + '\n[words]\nready = "Ok\\u001b[2J"\n'
        res = vt.validate_theme_data(bad_words, theme_id="ctrl-words")
        self.assertFalse(res["ok"])
        self.assertTrue(any("[words] ready:" in e for e in res["errors"]), res["errors"])

    def test_rejects_low_contrast_floor(self) -> None:
        faint = BASE_THEME.replace('text = "#f2eee4"', 'text = "#222c3c"')
        res = vt.validate_theme_data(faint, theme_id="faint")
        self.assertFalse(res["ok"])
        self.assertTrue(any("contrast" in e for e in res["errors"]), res["errors"])

    def test_rejects_font_injection(self) -> None:
        bad = BASE_THEME + '\n[fonts]\nui = "Inter; url(https://x)"\n'
        res = vt.validate_theme_data(bad, theme_id="bad-font")
        self.assertFalse(res["ok"])
        self.assertTrue(any("[fonts] ui:" in e for e in res["errors"]), res["errors"])

    def test_rejects_sprite_overflow_uneven_row_and_bad_char(self) -> None:
        overflow = (
            BASE_THEME
            + """
[waveform]
width = 24
height = 8

[[layer]]
kind = "sprite"
x = 0
y = 0
w = 20
h = 50
frames = [\"\"\"
######
######
######
######
######
\"\"\"]
"""
        )
        res = vt.validate_theme_data(overflow, theme_id="overflow")
        self.assertFalse(res["ok"])
        self.assertTrue(any("needs a bigger box" in e for e in res["errors"]), res["errors"])

        uneven = (
            BASE_THEME
            + """
[[layer]]
kind = "sprite"
frames = [\"\"\"
#.#
.#
\"\"\"]
"""
        )
        res = vt.validate_theme_data(uneven, theme_id="uneven")
        self.assertFalse(res["ok"])
        self.assertTrue(any("every row must be 3" in e for e in res["errors"]), res["errors"])

        bad_char = (
            BASE_THEME
            + """
[[layer]]
kind = "sprite"
frames = [\"\"\"
#?#
\"\"\"]
"""
        )
        res = vt.validate_theme_data(bad_char, theme_id="bad-char")
        self.assertFalse(res["ok"])
        self.assertTrue(any("'?' is not one of" in e for e in res["errors"]), res["errors"])

    def test_rejects_spin_on_non_ring(self) -> None:
        bad = (
            BASE_THEME
            + """
[[layer]]
kind = "meter"
motion = "spin"
"""
        )
        res = vt.validate_theme_data(bad, theme_id="bad-spin")
        self.assertFalse(res["ok"])
        self.assertTrue(any('motion "spin" works on a ring only' in e for e in res["errors"]), res["errors"])

    def test_rejects_identical_states_in_layered_theme(self) -> None:
        bad = (
            BASE_THEME
            + """
[[layer]]
kind = "bars"
color = "accent"
"""
        )
        res = vt.validate_theme_data(bad, theme_id="same-states")
        self.assertFalse(res["ok"])
        self.assertTrue(any("identical visible signatures" in e for e in res["errors"]), res["errors"])

    def test_rejects_non_voice_reactive_listening_state(self) -> None:
        bad = LAYERED_BASE.replace(
            'kind = "meter"\ncolor = "accent"\nwhen = ["listening"]\nx = 10\ny = 30\nw = 80\nh = 40\ncount = 10',
            'kind = "ring"\ncolor = "accent"\nwhen = ["listening"]\nx = 20\ny = 10\nw = 60\nh = 80\nsweep = 180',
        )
        res = vt.validate_theme_data(bad, theme_id="no-voice")
        self.assertFalse(res["ok"])
        self.assertTrue(any("no voice-reactive element" in e for e in res["errors"]), res["errors"])

    def test_valid_layered_theme_passes(self) -> None:
        res = vt.validate_theme_data(LAYERED_BASE, theme_id="layered-ok")
        self.assertTrue(res["ok"], res["errors"])
        self.assertTrue(res["layered"])

    def test_halation_warning_is_non_fatal(self) -> None:
        hal = BASE_THEME.replace('well = "#101620"', 'well = "#000000"').replace(
            'surface = "#faf6ee"', 'surface = "#ffffff"'
        )
        res = vt.validate_theme_data(hal, theme_id="halation")
        self.assertTrue(res["ok"], res["errors"])
        self.assertTrue(any("#000000" in w for w in res["warnings"]), res["warnings"])
        self.assertTrue(any("#ffffff" in w for w in res["warnings"]), res["warnings"])

    def test_apca_sanity_vectors(self) -> None:
        bow = vt.apca_lc("#000000", "#ffffff")
        wob = vt.apca_lc("#ffffff", "#000000")
        same = vt.apca_lc("#778899", "#778899")
        assert bow is not None and wob is not None and same is not None
        self.assertAlmostEqual(bow, 106.04, delta=0.1)
        self.assertAlmostEqual(wob, -107.88, delta=0.1)
        self.assertEqual(same, 0.0)

    def test_builtin_parity_and_all_themes_pass(self) -> None:
        parity = vt.check_builtin_parity()
        self.assertTrue(parity["ok"], parity["errors"])
        self.assertGreaterEqual(len(parity["disk_ids"]), 10)
        for tid in parity["disk_ids"]:
            res = vt.validate_file(vt.THEMES_DIR / f"{tid}.toml")
            self.assertTrue(res["ok"], f"{tid}: {res['errors']}")
        for craft_id in vt.NEW_CRAFT_IDS:
            res = vt.validate_file(vt.THEMES_DIR / f"{craft_id}.toml")
            self.assertEqual(res["warnings"], [], f"{craft_id} should have zero halation warnings")

    def test_cli_json_and_preview_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_html = Path(tmp) / "preview.html"
            rc = vt.main(["--all", "--preview-html", str(out_html)])
            self.assertEqual(rc, 0)
            html_text = out_html.read_text(encoding="utf-8")
            self.assertIn("Paratype HUD Theme Showcase", html_text)
            self.assertNotIn("https://", html_text)
            self.assertNotIn("http://", html_text)

            # Check single file JSON mode via direct call capturing stdout
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_json = vt.main(["--json", str(vt.THEMES_DIR / "solar-vellum.toml")])
            self.assertEqual(rc_json, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["themes_checked"], 1)


if __name__ == "__main__":
    unittest.main()
