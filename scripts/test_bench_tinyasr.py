"""Unit tests for scripts/bench-tinyasr.py (pure stdlib unittest).

Tests that need the real TinyASR library and models run only when they are under
$XDG_CACHE_HOME (or ~/.cache) + /paratype/tinyasr. Full runs always go through a
subprocess, because the script's "spawn" workers cannot re-import a module that
was loaded through importlib.
"""

from __future__ import annotations

import array
import contextlib
import importlib.util
import io
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "bench-tinyasr.py"
_SPEC = importlib.util.spec_from_file_location("bench_tinyasr", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)

DA_PACK = "nl-sv-no-da-is-af"
EN_PACK = "en-ru-uk"
LIB_REL = Path("src-repo/target/release/libtinyasr.so")
MODEL_NAMES = (f"{DA_PACK}.tzf", f"{EN_PACK}.tzf", "silero_vad.onnx", "tinylid.bin")
REAL_ROOT = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "paratype" / "tinyasr"
HAVE_REAL = (REAL_ROOT / LIB_REL).is_file() and all((REAL_ROOT / "models" / n).is_file() for n in MODEL_NAMES)
SENTINEL = "zzqxsentinel vvkwreference"

HYPS_KEYS = {
    "wav",
    "lang",
    "used_lang",
    "detect_p",
    "text",
    "heard",
    "errors",
    "words",
    "loop",
    "audio_s",
    "stt_ms",
    "detect_ms",
    "error",
}
SUMMARY_KEYS = {
    "model",
    "packs",
    "mode",
    "beam",
    "threads",
    "jobs",
    "lang_mode",
    "clips",
    "failed",
    "loops",
    "no_speech",
    "wer",
    "detect_accuracy",
    "audio_s",
    "load_ms",
    "stt_ms",
    "detect_ms",
    "peak_rss_mib",
}


# --- WAV helpers -------------------------------------------------------------


def _chunk(tag: bytes, body: bytes) -> bytes:
    return struct.pack("<4sI", tag, len(body)) + body + (b"\x00" if len(body) % 2 else b"")


def _write_wav(
    path: Path,
    data: bytes,
    *,
    fmt: int = 1,
    bits: int = 16,
    channels: int = 1,
    rate: int = 16000,
    extensible: bool = False,
    before_data: bytes = b"",
) -> None:
    block = channels * bits // 8
    tag = 0xFFFE if extensible else fmt
    body = struct.pack("<HHIIHH", tag, channels, rate, rate * block, block, bits)
    if extensible:
        guid = struct.pack("<H", fmt) + bytes.fromhex("000000001000800000aa00389b71")
        body += struct.pack("<HHI", 22, bits, 0) + guid
    chunks = _chunk(b"fmt ", body) + before_data + _chunk(b"data", data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sI4s", b"RIFF", 4 + len(chunks), b"WAVE") + chunks)


def _i16(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}h", *values)


def _f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _write_silence(path: Path, duration_s: float = 1.0) -> None:
    n = int(16000 * duration_s)
    _write_wav(path, b"\x00\x00\x00\x00" * n, fmt=3, bits=32)


def _write_clips(path: Path, clips: list[dict]) -> None:
    path.write_text("".join(json.dumps(c) + "\n" for c in clips), encoding="utf-8")


def _write_dummy_root(root: Path) -> None:
    """A root where every file exists but none is a real library or model."""
    for rel in (LIB_REL, *(Path("models") / n for n in MODEL_NAMES)):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"not a model\n" * 100)


def _link_real_root(root: Path, *, omit: tuple[str, ...] = (), corrupt: tuple[str, ...] = ()) -> None:
    """Mirror the real root with symlinks, leaving out or corrupting some model files."""
    (root / LIB_REL).parent.mkdir(parents=True, exist_ok=True)
    (root / LIB_REL).symlink_to((REAL_ROOT / LIB_REL).resolve())
    (root / "models").mkdir(parents=True, exist_ok=True)
    for name in MODEL_NAMES:
        if name in corrupt:
            (root / "models" / name).write_bytes(b"not a model\n" * 100)
        elif name not in omit:
            (root / "models" / name).symlink_to((REAL_ROOT / "models" / name).resolve())


def _run_script(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *(str(a) for a in args)],
        capture_output=True,
        check=False,
        text=True,
        timeout=300,
    )


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    """Call main() for failures that happen before any worker starts."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = bench.main(argv)
        except SystemExit as exc:  # argparse
            rc = exc.code
    return rc, out.getvalue(), err.getvalue()


class _TmpCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def assert_one_line_error(self, rc: int, stdout: str, stderr: str) -> None:
        self.assertEqual(rc, 2, stderr)
        self.assertNotIn("Traceback", stderr)
        self.assertEqual(len(stderr.strip().splitlines()), 1, stderr)
        self.assertEqual(stdout.strip(), "")

    def assert_names_line(self, message: str, line: int) -> None:
        # Drop paths first: a temporary directory name may contain digits.
        cleaned = message.replace(str(self.tmp.resolve()), "").replace(str(self.tmp), "")
        self.assertRegex(cleaned, rf"(?<!\d){line}(?!\d)")


class LoadAudioTests(_TmpCase):
    def assert_samples(self, path: Path, expected: list[float]) -> None:
        got = bench.load_audio(path)
        self.assertIsInstance(got, array.array)
        self.assertEqual(got.typecode, "f")
        self.assertEqual(len(got), len(expected))
        for have, want in zip(got, expected):
            self.assertAlmostEqual(have, want, places=6)

    def test_float32_mono(self):
        path = self.tmp / "f.wav"
        _write_wav(path, _f32(0.0, 0.25, -0.5, 1.0), fmt=3, bits=32)
        self.assert_samples(path, [0.0, 0.25, -0.5, 1.0])

    def test_int16_is_divided_by_32768(self):
        path = self.tmp / "i.wav"
        _write_wav(path, _i16(0, 16384, -32768, 32767))
        self.assert_samples(path, [0.0, 0.5, -1.0, 32767 / 32768])

    def test_stereo_is_averaged_to_mono(self):
        pcm = self.tmp / "si.wav"
        flt = self.tmp / "sf.wav"
        _write_wav(pcm, _i16(16384, 0, -16384, -16384), channels=2)
        _write_wav(flt, _f32(0.5, -0.5, 1.0, 0.5), fmt=3, bits=32, channels=2)
        self.assert_samples(pcm, [0.25, -0.5])
        self.assert_samples(flt, [0.0, 0.75])

    def test_extensible_uses_the_subformat(self):
        flt = self.tmp / "ef.wav"
        pcm = self.tmp / "ei.wav"
        _write_wav(flt, _f32(0.25, -0.25), fmt=3, bits=32, extensible=True)
        _write_wav(pcm, _i16(16384, -16384), extensible=True)
        self.assert_samples(flt, [0.25, -0.25])
        self.assert_samples(pcm, [0.5, -0.5])

    def test_skips_odd_sized_unknown_chunk_and_its_pad_byte(self):
        path = self.tmp / "odd.wav"
        _write_wav(path, _i16(16384, -16384), before_data=_chunk(b"junk", b"abc"))
        self.assert_samples(path, [0.5, -0.5])

    def test_rejects_empty_garbage_unsupported_and_missing(self):
        (self.tmp / "zero.wav").write_bytes(b"")
        (self.tmp / "garbage.wav").write_bytes(b"this is not a wave file at all" * 4)
        (self.tmp / "header.wav").write_bytes(b"RIFF\x04\x00\x00\x00WAVE")
        _write_wav(self.tmp / "nosamples.wav", b"")
        _write_wav(self.tmp / "pcm8.wav", b"\x80" * 16, bits=8)
        _write_wav(self.tmp / "alaw.wav", b"\x00" * 16, fmt=6, bits=8, extensible=True)
        _write_wav(self.tmp / "cut.wav", _i16(1, 2, 3, 4))
        (self.tmp / "cut.wav").write_bytes((self.tmp / "cut.wav").read_bytes()[:-4])
        names = ("zero", "garbage", "header", "nosamples", "pcm8", "alaw", "cut", "missing")
        for name in names:
            with self.subTest(name=name), self.assertRaises(ValueError) as ctx:
                bench.load_audio(self.tmp / f"{name}.wav")
            self.assertTrue(str(ctx.exception).strip())

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not installed")
    def test_8khz_is_resampled_with_ffmpeg(self):
        path = self.tmp / "narrow.wav"
        tone = [int(8000 * math.sin(2 * math.pi * 440 * i / 8000)) for i in range(8000)]
        _write_wav(path, _i16(*tone), rate=8000)
        got = bench.load_audio(path)
        self.assertEqual(got.typecode, "f")
        self.assertAlmostEqual(len(got), 16000, delta=200)
        self.assertGreater(max(got), 0.1)
        self.assertLessEqual(max(got), 1.0)

    def test_missing_ffmpeg_is_a_value_error(self):
        path = self.tmp / "narrow.wav"
        _write_wav(path, _i16(*([0] * 800)), rate=8000)
        no_path = {"PATH": str(self.tmp / "no-bin")}
        with mock.patch.dict(os.environ, no_path), self.assertRaises(ValueError):
            bench.load_audio(path)


class TextAndStatsTests(unittest.TestCase):
    def test_join_words(self):
        self.assertEqual(bench.join_words([]), "")
        words = [
            {"text": "Hello", "start": 0.0, "end": 0.2},
            {"text": ",", "start": 0.2, "end": 0.2, "join": True},
            {"text": "world", "start": 0.3, "end": 0.6, "join": False},
        ]
        self.assertEqual(bench.join_words(words), "Hello, world")
        self.assertEqual(bench.join_words([{"text": "Hej", "join": True}, {"text": "dig"}]), "Hej dig")

    def test_apply_events_commit_appends_and_partial_eou_are_ignored(self):
        words = bench.apply_events([], [{"type": "commit", "words": [{"text": "a"}]}])
        words = bench.apply_events(
            words,
            [
                {"type": "partial", "words": [{"text": "nope"}]},
                {"type": "commit", "words": [{"text": "b"}]},
                {"type": "eou"},
            ],
        )
        self.assertEqual([w["text"] for w in words], ["a", "b"])
        self.assertEqual(bench.apply_events(words, []), words)

    def test_apply_events_replace_replaces_all_committed_words(self):
        words = bench.apply_events(
            [{"text": "old"}, {"text": "older"}],
            [
                {"type": "replace", "words": [{"text": "new"}]},
                {"type": "commit", "words": [{"text": "tail"}]},
            ],
        )
        self.assertEqual([w["text"] for w in words], ["new", "tail"])

    def test_percentile_is_nearest_rank(self):
        values = [40.0, 15.0, 50.0, 20.0, 35.0]
        for q, want in ((0, 15.0), (30, 20.0), (40, 20.0), (50, 35.0), (95, 50.0), (100, 50.0)):
            with self.subTest(q=q):
                self.assertEqual(bench.percentile(values, q), want)
        self.assertEqual(bench.percentile([float(i) for i in range(1, 21)], 95), 19.0)
        self.assertEqual(bench.percentile([1.0, 2.0, 3.0, 4.0], 50), 2.0)
        self.assertEqual(bench.percentile([7.0], 95), 7.0)
        self.assertEqual(bench.percentile([], 50), 0.0)


class LoadClipsTests(_TmpCase):
    def test_parses_clips_skipping_blank_lines(self):
        absolute = self.tmp / "elsewhere" / "c.wav"
        path = self.tmp / "clips.jsonl"
        path.write_text(
            "\n".join(
                [
                    json.dumps({"wav": "audio/a.wav", "text": "God dag", "lang": "da"}),
                    "",
                    json.dumps({"wav": "b.wav", "text": "Good day", "lang": "en"}),
                    "   ",
                    json.dumps({"wav": str(absolute), "text": "no language"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        clips = bench.load_clips(path)
        self.assertEqual([c["lang"] for c in clips], ["da", "en", None])
        self.assertEqual([c["line"] for c in clips], [1, 3, 5])
        self.assertEqual([c["text"] for c in clips], ["God dag", "Good day", "no language"])
        for clip in clips:
            self.assertIsInstance(clip["wav"], str)
            self.assertTrue(Path(clip["wav"]).is_absolute())
        self.assertEqual(Path(clips[0]["wav"]).resolve(), (self.tmp / "audio/a.wav").resolve())
        self.assertEqual(Path(clips[2]["wav"]).resolve(), absolute.resolve())

    def test_errors_name_the_line_number(self):
        good = json.dumps({"wav": "a.wav", "text": "x", "lang": "da"})
        bad_lines = {
            "json": "{not-json",
            "not object": "[1, 2]",
            "no wav": json.dumps({"text": "x", "lang": "da"}),
            "no text": json.dumps({"wav": "a.wav", "lang": "da"}),
            "wav type": json.dumps({"wav": 5, "text": "x", "lang": "da"}),
            "text type": json.dumps({"wav": "a.wav", "text": 5, "lang": "da"}),
            "lang": json.dumps({"wav": "a.wav", "text": "x", "lang": "sv"}),
        }
        path = self.tmp / "clips.jsonl"
        for name, bad in bad_lines.items():
            with self.subTest(name=name):
                lines = [good, "", good, "", good, "", bad, good]  # bad is line 7
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                with self.assertRaises(ValueError) as ctx:
                    bench.load_clips(path)
                self.assert_names_line(str(ctx.exception), 7)


def _row(lang: str | None = "da", **over: object) -> dict:
    row = {
        "wav": "/x/a.wav",
        "lang": lang,
        "used_lang": lang or "en",
        "detect_p": None,
        "detected": None,
        "text": "en to tre fire",
        "heard": "en to tre fire",
        "errors": 0,
        "words": 4,
        "loop": False,
        "audio_s": 1.0,
        "stt_ms": 10.0,
        "detect_ms": None,
        "error": None,
        "no_speech": False,
    }
    row.update(over)
    return row


def _settings(**over: object) -> dict:
    settings = {
        "packs": {"da": DA_PACK, "en": EN_PACK},
        "mode": "file",
        "beam": 4,
        "threads": 1,
        "jobs": 1,
        "lang_mode": "given",
        "load_ms": 12.5,
        "peak_rss_mib": 99.0,
    }
    settings.update(over)
    return settings


class SummariseTests(unittest.TestCase):
    def test_settings_wer_sums_and_timing(self):
        rows = [
            _row("da", errors=1, words=4, audio_s=1.0, stt_ms=30.0),
            _row("da", errors=2, words=6, audio_s=2.0, stt_ms=10.0),
            _row("en", errors=0, words=5, audio_s=3.0, stt_ms=20.0),
        ]
        out = bench.summarise(rows, _settings())
        self.assertEqual(set(out), SUMMARY_KEYS)
        self.assertEqual(out["model"], "tinyasr")
        for key, value in _settings().items():
            self.assertEqual(out[key], value, key)
        self.assertEqual((out["clips"], out["failed"], out["loops"], out["no_speech"]), (3, 0, 0, 0))
        for group, errors, words, wer in (("all", 3, 15, 20.0), ("da", 3, 10, 30.0), ("en", 0, 5, 0.0)):
            self.assertEqual(out["wer"][group]["errors"], errors, group)
            self.assertEqual(out["wer"][group]["words"], words, group)
            self.assertAlmostEqual(out["wer"][group]["wer"], wer, places=2)
        self.assertAlmostEqual(out["audio_s"], 6.0, places=2)
        self.assertAlmostEqual(out["stt_ms"]["total"], 60.0, places=2)
        self.assertAlmostEqual(out["stt_ms"]["median"], 20.0, places=2)
        self.assertAlmostEqual(out["stt_ms"]["p95"], 30.0, places=2)
        self.assertIsNone(out["detect_ms"])
        self.assertIsNone(out["detect_accuracy"])

    def test_planted_repetition_loop_is_counted(self):
        rows = [
            # "ja" x8 collapses to one "ja": scored 0 errors against the reference "ja".
            _row("da", text="ja", heard=" ".join(["ja"] * 8), errors=0, words=1, loop=True),
            _row("da", errors=1, words=4),
        ]
        out = bench.summarise(rows, _settings())
        self.assertEqual(out["loops"], 1)
        self.assertEqual((out["wer"]["all"]["errors"], out["wer"]["all"]["words"]), (1, 5))
        self.assertAlmostEqual(out["wer"]["all"]["wer"], 20.0, places=2)

    def test_failed_clip_is_excluded_from_sums_and_timing(self):
        rows = [
            _row("da", errors=1, words=4, audio_s=1.0, stt_ms=10.0),
            _row("en", errors=50, words=50, audio_s=500.0, stt_ms=9000.0, error="boom"),
        ]
        out = bench.summarise(rows, _settings())
        self.assertEqual((out["clips"], out["failed"]), (2, 1))
        self.assertEqual((out["wer"]["all"]["errors"], out["wer"]["all"]["words"]), (1, 4))
        self.assertEqual(out["wer"]["en"], {"errors": 0, "words": 0, "wer": None})
        self.assertAlmostEqual(out["audio_s"], 1.0, places=2)
        for key in ("total", "median", "p95"):
            self.assertAlmostEqual(out["stt_ms"][key], 10.0, places=2)

    def test_group_without_clips_has_null_wer(self):
        out = bench.summarise([_row("da")], _settings())
        self.assertEqual(out["wer"]["en"], {"errors": 0, "words": 0, "wer": None})

    def test_all_failed_gives_null_wer_and_zero_percentiles(self):
        out = bench.summarise([_row("da", error="boom")], _settings())
        for group in ("all", "da", "en"):
            self.assertIsNone(out["wer"][group]["wer"], group)
        self.assertEqual(out["stt_ms"]["median"], 0.0)
        self.assertEqual(out["stt_ms"]["p95"], 0.0)

    def test_detect_accuracy_counts_no_speech_as_wrong(self):
        ran = {"detect_p": 0.9, "detect_ms": 2.0}
        rows = [
            _row("da", detected="da", **ran),
            _row("da", detected="en", used_lang="en", **ran),
            _row("da", detected="", used_lang="en", no_speech=True, detect_ms=4.0),
            _row("en", detected="en", **ran),
            # Detection worked, transcription failed: detection still counts.
            _row("en", detected="en", error="file_new failed", **ran),
            # Detection itself failed: not counted.
            _row("en", detected=None, error="detect failed"),
            # No reference language: not counted.
            _row(None, detected="da", used_lang="da", **ran),
        ]
        out = bench.summarise(rows, _settings(lang_mode="detect"))
        self.assertEqual(out["detect_accuracy"]["da"], {"right": 1, "clips": 3})
        self.assertEqual(out["detect_accuracy"]["en"], {"right": 2, "clips": 2})
        self.assertEqual(out["no_speech"], 1)
        self.assertEqual(out["failed"], 2)
        self.assertAlmostEqual(out["detect_ms"]["total"], 12.0, places=2)
        self.assertAlmostEqual(out["detect_ms"]["median"], 2.0, places=2)
        self.assertAlmostEqual(out["detect_ms"]["p95"], 4.0, places=2)


class MainBadInputTests(_TmpCase):
    def setUp(self):
        super().setUp()
        self.clips = self.tmp / "clips.jsonl"
        _write_silence(self.tmp / "a.wav")
        _write_clips(self.clips, [{"wav": "a.wav", "text": "hej", "lang": "da"}])
        self.empty_root = self.tmp / "empty-root"
        self.empty_root.mkdir()

    def test_bad_arguments_exit_2(self):
        base = [str(self.clips), "--root", str(self.empty_root)]
        for option, value in (
            ("--beam", "0"),
            ("--threads", "0"),
            ("--jobs", "0"),
            ("--limit", "0"),
            ("--beam", "x"),
            ("--mode", "live"),
            ("--lang", "sv"),
        ):
            with self.subTest(option=option, value=value):
                rc, out, err = _run_main([*base, option, value])
                self.assertEqual(rc, 2)
                self.assertIn(f"argument {option}", err)
                self.assertNotIn("Traceback", err)
                self.assertEqual(out, "")

    def test_no_arguments_exit_2(self):
        rc, out, err = _run_main([])
        self.assertEqual(rc, 2)
        self.assertNotIn("Traceback", err)
        self.assertEqual(out, "")

    def test_missing_clip_list_exit_2(self):
        dummy = self.tmp / "dummy-root"
        _write_dummy_root(dummy)
        self.assert_one_line_error(*_run_main([str(self.tmp / "nope.jsonl"), "--root", str(dummy)]))

    def test_missing_library_and_models_exit_2(self):
        proc = _run_script(self.clips, "--root", self.empty_root)
        self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)

    def test_missing_model_file_exit_2(self):
        for name in (f"{DA_PACK}.tzf", "silero_vad.onnx"):
            with self.subTest(name=name):
                root = self.tmp / f"without-{name}"
                _write_dummy_root(root)
                (root / "models" / name).unlink()
                proc = _run_script(self.clips, "--root", root)
                self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)

    def test_unloadable_library_exit_2(self):
        root = self.tmp / "dummy-root"
        _write_dummy_root(root)
        proc = _run_script(self.clips, "--root", root)
        self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)

    def test_bad_clip_list_exit_2_names_the_line(self):
        root = self.tmp / "dummy-root"
        _write_dummy_root(root)
        good = json.dumps({"wav": "a.wav", "text": "hej", "lang": "da"})
        for name, bad in (
            ("malformed", "{not-json"),
            ("no lang with given", json.dumps({"wav": "a.wav", "text": "hej"})),
        ):
            with self.subTest(name=name):
                self.clips.write_text("\n".join([good] * 6 + [bad]) + "\n", encoding="utf-8")
                proc = _run_script(self.clips, "--root", root)
                self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)
                self.assert_names_line(proc.stderr, 7)


@unittest.skipUnless(HAVE_REAL, f"TinyASR library and models not found under {REAL_ROOT}")
class RealLibraryTests(_TmpCase):
    def setUp(self):
        super().setUp()
        self.clips = self.tmp / "clips.jsonl"
        self.hyps = self.tmp / "hyps.jsonl"
        _write_silence(self.tmp / "da.wav", 1.0)
        _write_silence(self.tmp / "en.wav", 1.5)

    def write_two_clips(self) -> None:
        _write_clips(
            self.clips,
            [
                {"wav": "da.wav", "text": SENTINEL, "lang": "da"},
                {"wav": "en.wav", "text": SENTINEL, "lang": "en"},
            ],
        )

    def run_bench(self, *args: object, root: Path = REAL_ROOT) -> subprocess.CompletedProcess:
        return _run_script(self.clips, "--root", root, *args)

    def parse_summary(self, proc: subprocess.CompletedProcess) -> dict:
        lines = proc.stdout.strip()
        self.assertTrue(lines, proc.stderr)
        summary = json.loads(lines)  # exactly one JSON object, nothing else
        self.assertEqual(set(summary), SUMMARY_KEYS)
        return summary

    def read_hyps(self) -> list[dict]:
        rows = [json.loads(line) for line in self.hyps.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            self.assertLessEqual(HYPS_KEYS, set(row))
        return rows

    def assert_no_transcripts(self, proc: subprocess.CompletedProcess, rows: list[dict]) -> None:
        for stream in (proc.stdout, proc.stderr):
            for word in SENTINEL.split():
                self.assertNotIn(word, stream)
            for row in rows:
                if len(row["heard"] or "") > 3:
                    self.assertNotIn(row["heard"].lower(), stream.lower())

    def test_file_and_stream_modes_report_json_and_hyps(self):
        self.write_two_clips()
        for mode in ("file", "stream"):
            with self.subTest(mode=mode):
                proc = self.run_bench("--mode", mode, "--hyps", self.hyps)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                summary = self.parse_summary(proc)
                self.assertEqual(summary["mode"], mode)
                self.assertEqual((summary["clips"], summary["failed"]), (2, 0))
                self.assertAlmostEqual(summary["audio_s"], 2.5, places=2)
                self.assertIsNone(summary["detect_accuracy"])
                self.assertIsNone(summary["detect_ms"])
                self.assertGreater(summary["load_ms"], 0)
                self.assertGreater(summary["peak_rss_mib"], 0)
                rows = self.read_hyps()
                self.assertEqual([Path(r["wav"]).name for r in rows], ["da.wav", "en.wav"])
                self.assertEqual([r["used_lang"] for r in rows], ["da", "en"])
                self.assert_no_transcripts(proc, rows)

    def test_two_jobs_keep_input_order(self):
        names = ["da.wav", "en.wav"] * 3
        _write_clips(self.clips, [{"wav": n, "text": SENTINEL, "lang": n[:2]} for n in names])
        proc = self.run_bench("--jobs", "2", "--hyps", self.hyps)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.parse_summary(proc)["jobs"], 2)
        self.assertEqual([Path(r["wav"]).name for r in self.read_hyps()], names)

    def test_given_language_loads_only_the_needed_pack(self):
        root = self.tmp / "root"
        _link_real_root(root, omit=(f"{EN_PACK}.tzf", "tinylid.bin"))
        _write_clips(self.clips, [{"wav": "da.wav", "text": SENTINEL, "lang": "da"}])
        proc = self.run_bench(root=root)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.parse_summary(proc)["failed"], 0)

    def test_detect_on_silence_is_no_speech(self):
        _write_clips(
            self.clips,
            [
                {"wav": "da.wav", "text": SENTINEL, "lang": "da"},
                {"wav": "en.wav", "text": SENTINEL},
            ],
        )
        proc = self.run_bench("--lang", "detect", "--hyps", self.hyps)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = self.parse_summary(proc)
        self.assertEqual(summary["no_speech"], 2)
        self.assertEqual(summary["detect_accuracy"]["da"], {"right": 0, "clips": 1})
        self.assertEqual(summary["detect_accuracy"]["en"], {"right": 0, "clips": 0})
        self.assertIsNotNone(summary["detect_ms"])
        for row in self.read_hyps():
            self.assertEqual(row["used_lang"], "en")
            self.assertIsNone(row["detect_p"])

    def test_one_missing_wav_fails_that_clip_only(self):
        _write_clips(
            self.clips,
            [
                {"wav": "da.wav", "text": SENTINEL, "lang": "da"},
                {"wav": "gone.wav", "text": SENTINEL, "lang": "da"},
                {"wav": "en.wav", "text": SENTINEL, "lang": "en"},
            ],
        )
        proc = self.run_bench("--hyps", self.hyps)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)
        summary = self.parse_summary(proc)
        self.assertEqual((summary["clips"], summary["failed"]), (3, 1))
        self.assertAlmostEqual(summary["audio_s"], 2.5, places=2)
        rows = self.read_hyps()
        self.assertEqual([bool(r["error"]) for r in rows], [False, True, False])
        self.assert_no_transcripts(proc, rows)

    @unittest.skipUnless(shutil.which("espeak-ng") and shutil.which("ffmpeg"), "espeak-ng and ffmpeg needed")
    def test_recognised_speech_stays_off_stdout_and_stderr(self):
        wav = self.tmp / "speech.wav"
        subprocess.run(
            ["espeak-ng", "-v", "en", "-w", str(wav), "the quick brown fox jumps over the lazy dog"],
            check=True,
            capture_output=True,
        )
        _write_clips(self.clips, [{"wav": "speech.wav", "text": SENTINEL, "lang": "en"}])
        for mode in ("file", "stream"):
            with self.subTest(mode=mode):
                proc = self.run_bench("--mode", mode, "--hyps", self.hyps)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.parse_summary(proc)
                rows = self.read_hyps()
                self.assertTrue(rows[0]["heard"].strip())
                self.assert_no_transcripts(proc, rows)

    def test_corrupt_model_exits_2_with_one_line(self):
        self.write_two_clips()
        for name, extra in (
            (f"{DA_PACK}.tzf", ()),
            ("silero_vad.onnx", ()),
            ("tinylid.bin", ("--lang", "detect")),
        ):
            with self.subTest(name=name):
                root = self.tmp / f"corrupt-{name}"
                _link_real_root(root, corrupt=(name,))
                proc = self.run_bench(*extra, root=root)
                self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)

    def test_wrong_pack_for_a_language_fails_without_traceback(self):
        _write_clips(self.clips, [{"wav": "da.wav", "text": SENTINEL, "lang": "da"}])
        proc = self.run_bench("--da-pack", EN_PACK)
        self.assertNotIn("Traceback", proc.stderr)
        self.assertIn(proc.returncode, (1, 2), proc.stderr)
        if proc.returncode == 1:
            summary = self.parse_summary(proc)
            self.assertEqual((summary["clips"], summary["failed"]), (1, 1))
        else:
            self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)

    def test_empty_clip_list_exits_2(self):
        self.clips.write_text("\n\n", encoding="utf-8")
        proc = self.run_bench()
        self.assert_one_line_error(proc.returncode, proc.stdout, proc.stderr)


if __name__ == "__main__":
    unittest.main()
