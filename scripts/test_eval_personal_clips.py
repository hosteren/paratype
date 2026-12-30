"""Unit tests for scripts/eval_personal_clips.py (pure stdlib unittest)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "eval_personal_clips.py"
_SPEC = importlib.util.spec_from_file_location("eval_personal_clips", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
epc = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = epc
_SPEC.loader.exec_module(epc)


def _write_pcm_wav(path: Path, duration_s: float, sample_rate: int = 16000) -> None:
    n_frames = int(round(duration_s * sample_rate))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x00\x00" * n_frames)


def _write_float32_wav(path: Path, duration_s: float, sample_rate: int = 16000) -> None:
    n_frames = int(round(duration_s * sample_rate))
    data = b"\x00\x00\x00\x00" * n_frames
    byte_rate = sample_rate * 4
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, sample_rate, byte_rate, 4, 32)
    data_chunk = struct.pack("<4sI", b"data", len(data)) + data
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(riff + fmt_chunk + data_chunk)


def _write_fake_executable(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


class ManifestParsingTests(unittest.TestCase):
    def test_parses_valid_tsv_and_resolves_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "clips.tsv"
            manifest.write_text(
                "\n".join(
                    [
                        "# comment line",
                        "audio_path\tlang\treference_text",
                        "audio/d1.wav\tda\tHej med dig",
                        "audio/e1.wav\tEN\tHello world",
                        "audio/m1.wav\tmix\tVi tester WER nu",
                        "audio/s1.wav\tda\t",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            clips = epc.load_manifest(manifest)
            self.assertEqual(len(clips), 4)
            self.assertEqual(clips[0].audio_path, (root / "audio/d1.wav").resolve())
            self.assertEqual(clips[1].lang, "en")
            self.assertEqual(clips[2].lang, "mix")
            self.assertEqual(clips[3].reference_text, "")

    def test_parses_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "clips.jsonl"
            rows = [
                {"audio_path": "a.wav", "lang": "da", "reference_text": "God dag"},
                {"audio_path": "b.wav", "lang": "en", "reference_text": "Good day"},
                {"audio_path": "c.wav", "lang": "mix", "reference_text": "En test"},
            ]
            manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            clips = epc.load_manifest(manifest)
            self.assertEqual([c.lang for c in clips], ["da", "en", "mix"])
            self.assertEqual(clips[0].reference_text, "God dag")

    def test_rejects_invalid_lang_missing_cols_and_bad_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            bad_lang_tsv = root / "bad_lang.tsv"
            bad_lang_tsv.write_text("audio_path\tlang\treference_text\na.wav\tsw\thello\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "invalid lang"):
                epc.load_manifest(bad_lang_tsv)

            missing_col_tsv = root / "missing_col.tsv"
            missing_col_tsv.write_text("audio_path\tlang\na.wav\tda\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "missing required TSV columns"):
                epc.load_manifest(missing_col_tsv)

            wrong_width_tsv = root / "wrong_width.tsv"
            wrong_width_tsv.write_text("audio_path\tlang\treference_text\na.wav\tda\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "expected 3 TSV columns"):
                epc.load_manifest(wrong_width_tsv)

            missing_field_jsonl = root / "missing_field.jsonl"
            missing_field_jsonl.write_text(json.dumps({"audio_path": "a.wav", "lang": "da"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "missing required JSONL fields"):
                epc.load_manifest(missing_field_jsonl)

            bad_type_jsonl = root / "bad_type.jsonl"
            bad_type_jsonl.write_text(
                json.dumps({"audio_path": "a.wav", "lang": "da", "reference_text": 123}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(epc.ManifestError, "must be a string"):
                epc.load_manifest(bad_type_jsonl)

            bad_json = root / "broken.jsonl"
            bad_json.write_text("{not-json}\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "invalid JSON"):
                epc.load_manifest(bad_json)

            bad_ext = root / "clips.csv"
            bad_ext.write_text("audio_path,lang,reference_text\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "unsupported manifest extension"):
                epc.load_manifest(bad_ext)

            empty_tsv = root / "empty.tsv"
            empty_tsv.write_text("audio_path\tlang\treference_text\n", encoding="utf-8")
            with self.assertRaisesRegex(epc.ManifestError, "contains no clips"):
                epc.load_manifest(empty_tsv)


class WerAndLoopTests(unittest.TestCase):
    def test_normalization_matches_score_rs_and_danish_letters(self):
        self.assertEqual(epc.normalize_words("Hej, med dig!"), ["hej", "med", "dig"])
        self.assertEqual(epc.normalize_words("Søen æder ål — don't_stop"), ["søen", "æder", "ål", "don't", "stop"])

    def test_substitutions_deletions_insertions(self):
        self.assertEqual(epc.word_edit_counts("send the invoice", "send a invoice now"), (1, 0, 1, 3))
        self.assertEqual(epc.word_edit_counts("one two three four", "one three"), (0, 2, 0, 4))
        self.assertEqual(epc.word_edit_counts("alpha beta", "alpha gamma beta delta"), (0, 0, 2, 2))
        self.assertAlmostEqual(epc.compute_wer("Hej, med dig!", "hej med dig"), 0.0)
        self.assertAlmostEqual(epc.compute_wer("send the invoice", "send a invoice now"), 2 / 3)

    def test_empty_reference_edge_cases(self):
        self.assertEqual(epc.word_edit_counts("", ""), (0, 0, 0, 0))
        self.assertEqual(epc.compute_wer("", ""), 0.0)
        self.assertEqual(epc.word_edit_counts("", "hallucinated words"), (0, 0, 2, 0))
        self.assertIsNone(epc.compute_wer("", "hallucinated words"))

        m = epc.GroupMetrics(clips=1, ref_words=0, errors=2)
        self.assertIsNone(m.wer_percent)
        self.assertEqual(epc._fmt_wer(m), "n/a (+2 ins)")

    def test_loop_detection_heuristic(self):
        # Single word needs 8 repeats (matches guardrails.rs::collapse_loop).
        self.assertIsNone(epc.collapse_loop("no no no no no no no"))
        self.assertEqual(epc.collapse_loop("ja " * 8), "ja")
        self.assertTrue(epc.is_repetition_loop("Ja, ja, ja, ja, ja, ja, ja, ja."))

        # 2-word phrase triggers at 5 consecutive copies.
        self.assertIsNone(epc.collapse_loop("det er det er det er det er"))
        self.assertEqual(epc.collapse_loop("det er " * 5), "det er")
        self.assertFalse(epc.is_repetition_loop("Det er en helt normal sætning uden loop."))


class AudioDurationTests(unittest.TestCase):
    def test_reads_pcm_and_float32_wav_durations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = root / "pcm.wav"
            flt = root / "flt.wav"
            _write_pcm_wav(pcm, 1.25)
            _write_float32_wav(flt, 2.50)
            self.assertAlmostEqual(epc.read_wav_duration_seconds(pcm), 1.25, places=3)
            self.assertAlmostEqual(epc.read_wav_duration_seconds(flt), 2.50, places=3)


class CliDryRunAndSampleTests(unittest.TestCase):
    def test_write_sample_manifest_tsv_and_jsonl_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tsv_path = root / "sample.tsv"
            jsonl_path = root / "sample.jsonl"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc1 = epc.main(["--write-sample-manifest", str(tsv_path)])
                rc2 = epc.main(["--write-sample-manifest", str(jsonl_path)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            tsv_clips = epc.load_manifest(tsv_path)
            jsonl_clips = epc.load_manifest(jsonl_path)
            self.assertEqual({c.lang for c in tsv_clips}, {"da", "en", "mix"})
            self.assertEqual({c.lang for c in jsonl_clips}, {"da", "en", "mix"})

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc3 = epc.main(["--write-sample-manifest", str(tsv_path)])
            self.assertEqual(rc3, 2)
            self.assertIn("refusing to overwrite", err_buf.getvalue())

    def test_dry_run_validates_and_reports_missing_vs_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "clip.wav"
            _write_pcm_wav(audio, 2.0)
            manifest = root / "manifest.tsv"
            manifest.write_text(f"audio_path\tlang\treference_text\n{audio.name}\tda\tHej\n", encoding="utf-8")

            fake_bin = root / "paratype"
            _write_fake_executable(fake_bin)
            fake_model = root / "m1.bin"
            fake_model.write_bytes(b"fake")

            # Missing model => exit 1 with actionable hint, no subprocess executed.
            out_missing = io.StringIO()
            with mock.patch.object(epc.subprocess, "run") as mock_run:
                with contextlib.redirect_stdout(out_missing):
                    rc_miss = epc.main(
                        [
                            str(manifest),
                            "--paratype-bin",
                            str(fake_bin),
                            "--model",
                            f"m1={root / 'absent.bin'}",
                            "--dry-run",
                        ]
                    )
            self.assertEqual(rc_miss, 1)
            mock_run.assert_not_called()
            self.assertIn("[MISSING]", out_missing.getvalue())
            self.assertIn("Planned commands:", out_missing.getvalue())

            # All present => exit 0, still no subprocess executed.
            out_ok = io.StringIO()
            with mock.patch.object(epc.subprocess, "run") as mock_run:
                with contextlib.redirect_stdout(out_ok):
                    rc_ok = epc.main(
                        [
                            str(manifest),
                            "--paratype-bin",
                            str(fake_bin),
                            "--model",
                            f"m1={fake_model}",
                            "--dry-run",
                        ]
                    )
            self.assertEqual(rc_ok, 0)
            mock_run.assert_not_called()
            self.assertIn("[OK]", out_ok.getvalue())


class EndToEndMockedSubprocessTests(unittest.TestCase):
    def test_paratype_score_end_to_end_aggregates_and_renders_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, dur in (("da.wav", 4.0), ("en.wav", 2.0), ("mix.wav", 4.0)):
                _write_pcm_wav(root / name, dur)
            manifest = root / "clips.jsonl"
            manifest.write_text(
                "\n".join(
                    [
                        json.dumps({"audio_path": "da.wav", "lang": "da", "reference_text": "en to tre fire"}),
                        json.dumps({"audio_path": "en.wav", "lang": "en", "reference_text": "hello world"}),
                        json.dumps({"audio_path": "mix.wav", "lang": "mix", "reference_text": "vi tester wer nu"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            fake_bin = root / "paratype"
            _write_fake_executable(fake_bin)
            m1 = root / "q5_0.bin"
            m2 = root / "turbo.bin"
            m1.write_bytes(b"1")
            m2.write_bytes(b"2")

            def fake_run(cmd, env=None, capture_output=True, text=True):
                self.assertEqual(cmd[1], "score")
                self.assertIn("XDG_CONFIG_HOME", env)
                sub_manifest = Path(cmd[2])
                lang = sub_manifest.stem.split("-")[-1]
                is_q5 = Path(cmd[4]).name == "q5_0.bin"
                table = {
                    ("q5_0.bin", "da"): (0, 4, 0),
                    ("q5_0.bin", "en"): (0, 2, 0),
                    ("q5_0.bin", "mix"): (1, 4, 0),
                    ("turbo.bin", "da"): (2, 4, 1),
                    ("turbo.bin", "en"): (0, 2, 0),
                    ("turbo.bin", "mix"): (1, 4, 0),
                }
                errs, words, loops = table[("q5_0.bin" if is_q5 else "turbo.bin", lang)]
                payload = {
                    "model": cmd[4],
                    "clips": 1,
                    "failed": 0,
                    "loops": loops,
                    "wer": {
                        "all": {"errors": errs, "words": words, "wer": 100.0 * errs / words},
                        lang: {"errors": errs, "words": words, "wer": 100.0 * errs / words},
                    },
                }
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

            json_out = root / "out.json"
            stdout_buf = io.StringIO()
            with (
                mock.patch.object(epc.subprocess, "run", side_effect=fake_run),
                mock.patch.object(epc.time, "monotonic", side_effect=[0.0, 1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 3.0, 3.0, 3.5, 3.5, 4.5]),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = epc.main(
                    [
                        str(manifest),
                        "--paratype-bin",
                        str(fake_bin),
                        "--model",
                        f"q5_0={m1}",
                        "--model",
                        f"turbo={m2}",
                        "--json-out",
                        str(json_out),
                    ]
                )

            self.assertEqual(rc, 0)
            md = stdout_buf.getvalue()
            self.assertIn("| **`q5_0`** | all | 3 | 0 | 10 | 1 | 10.00% | 0 | 0.0% | 10.00 | 2.00 | 0.200 | 5.00x |", md)
            self.assertIn("| **`turbo`** | all | 3 | 0 | 10 | 3 | 30.00% | 1 | 33.3% | 10.00 | 2.50 | 0.250 | 4.00x |", md)

            saved = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(saved["backend"], "paratype-score")
            self.assertEqual(len(saved["results"]), 2)
            self.assertAlmostEqual(saved["results"][0]["groups"]["all"]["wer_percent"], 10.0)
            self.assertEqual(saved["results"][1]["groups"]["da"]["loops"], 1)

    def test_whisper_backend_end_to_end_with_loop_collapse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_pcm_wav(root / "da.wav", 2.0)
            _write_pcm_wav(root / "en.wav", 2.0)
            manifest = root / "clips.tsv"
            manifest.write_text(
                "audio_path\tlang\treference_text\n"
                "da.wav\tda\thej\n"
                "en.wav\ten\thello world\n",
                encoding="utf-8",
            )
            fake_bin = root / "whisper-cli"
            _write_fake_executable(fake_bin)
            m = root / "edda.bin"
            m.write_bytes(b"e")

            def fake_run(cmd, capture_output=True, text=True):
                wav = Path(cmd[cmd.index("-f") + 1]).name
                self.assertEqual(cmd[cmd.index("-l") + 1], "auto")
                if wav == "da.wav":
                    return subprocess.CompletedProcess(cmd, 0, stdout="hej " * 8, stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="hello world", stderr="")

            stdout_buf = io.StringIO()
            with (
                mock.patch.object(epc.subprocess, "run", side_effect=fake_run),
                mock.patch.object(epc.time, "monotonic", side_effect=[0.0, 0.5, 0.5, 1.0]),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = epc.main(
                    [
                        str(manifest),
                        "--whisper-bin",
                        str(fake_bin),
                        "--model",
                        f"edda-v0.2={m}",
                    ]
                )

            self.assertEqual(rc, 0)
            md = stdout_buf.getvalue()
            # Loop collapsed to "hej" (0% WER), but loop count is still 1 (50.0% across 2 clips).
            self.assertIn("| **`edda-v0.2`** | all | 2 | 0 | 3 | 0 | 0.00% | 1 | 50.0% | 4.00 | 1.00 | 0.250 | 4.00x |", md)

    def test_nonzero_exit_when_model_or_binary_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "clips.tsv"
            manifest.write_text("audio_path\tlang\treference_text\nmissing.wav\tda\thej\n", encoding="utf-8")
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc = epc.main(
                    [
                        str(manifest),
                        "--paratype-bin",
                        str(root / "no-such-bin"),
                        "--model",
                        f"m={root / 'no-model.bin'}",
                    ]
                )
            self.assertEqual(rc, 1)
            err = err_buf.getvalue()
            self.assertIn("evaluation binary not found", err)
            self.assertIn("audio file(s) missing", err)
            self.assertIn("model file(s) missing", err)


if __name__ == "__main__":
    unittest.main()
