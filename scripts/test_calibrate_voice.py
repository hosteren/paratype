#!/usr/bin/env python3
"""Unit tests for scripts/calibrate_voice.py (pure stdlib, no network or GPU)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_voice as cv


class TestCalibrateVoice(unittest.TestCase):
    def test_prompts_are_stratified_15_dev_10_holdout(self) -> None:
        prompts = cv.stratify_prompts()
        self.assertEqual(len(prompts), 25)
        self.assertEqual(sum(1 for p in prompts if p["split"] == "dev"), 15)
        self.assertEqual(sum(1 for p in prompts if p["split"] == "holdout"), 10)
        for cat in cv.CATEGORIES:
            cat_rows = [p for p in prompts if p["category"] == cat]
            self.assertEqual(sum(1 for p in cat_rows if p["split"] == "dev"), 3, cat)
            self.assertEqual(sum(1 for p in cat_rows if p["split"] == "holdout"), 2, cat)

    def test_deterministic_metrics(self) -> None:
        self.assertEqual(cv.word_errors("Hej, med dig!", "hej med dig"), (0, 3))
        self.assertEqual(cv.entity_hit_rate(["Paratype", "pipeline.rs"], "Open pipeline.rs in paratype"), (2, 2))
        case = {"taken_back": "monday", "kept": "tuesday"}
        self.assertTrue(cv.take_back_solved(case, "Let us meet on Tuesday."))
        self.assertFalse(cv.take_back_solved(case, "Meet Monday or Tuesday."))
        self.assertTrue(cv.is_loop("hello " * 10))
        self.assertFalse(cv.is_loop("hello world hello world"))
        cal = cv.confidence_calibration(
            [{"w": "hello", "conf": 0.95}, {"w": "wrongword", "conf": 0.40}],
            "hello world",
        )
        self.assertEqual(cal["right_n"], 1)
        self.assertEqual(cal["wrong_n"], 1)
        self.assertGreater(cal["right_avg"], cal["wrong_avg"])

    def test_extract_confusion_pairs_filters_stopwords(self) -> None:
        rows = [
            {"heard": "Open paratyp for the build", "intended_ref": "Open Paratype for the build"},
            {"heard": "Check paratyp in the repo", "intended_ref": "Check Paratype in the repo"},
            {"heard": "Send the mail", "intended_ref": "Send for mail"},
        ]
        pairs = cv.extract_confusion_pairs(rows, min_count=2)
        self.assertEqual(pairs, [("paratyp", "paratype")])

    def test_blind_shuffle_roundtrip_and_gemini_schema(self) -> None:
        cands = {"raw": "hello", "flow_a": "Hello.", "flow_b": "Hello!"}
        labeled, mapping = cv.shuffle_blind_candidates(cands, seed="clip-42")
        self.assertEqual(set(mapping.values()), set(cands.keys()))
        self.assertEqual({label for label, _ in labeled}, {"A", "B", "C"})

        payload = cv.build_judge_payload("gemini-helium", "AAAA", labeled, "en", "Hello.")
        self.assertIs(payload["store"], False)
        self.assertEqual(payload["response_format"]["type"], "text")
        self.assertEqual(payload["response_format"]["mime_type"], "application/json")
        self.assertEqual(payload["input"][1]["mime_type"], "audio/wav")

        draft_payload = cv.build_draft_ref_payload("gemini-4-neon", "BBBB")
        self.assertIs(draft_payload["store"], False)
        self.assertEqual(draft_payload["input"][1]["type"], "audio")

        with self.assertRaises(ValueError):
            cv.validate_gemini_model("gemini-2.5-pro")
        with self.assertRaises(ValueError):
            cv.validate_gemini_model("gemini-1.5-flash")

    def test_ingest_deduplicates_by_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "recs"
            calib = Path(tmp) / "calib"
            src.mkdir()
            wav_bytes = b"RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00}\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
            (src / "1.wav").write_bytes(wav_bytes)
            (src / "1.json").write_text(json.dumps({"heard": "hej", "said": "Hej."}), encoding="utf-8")
            (src / "2_dup.wav").write_bytes(wav_bytes)
            wav_unverified = wav_bytes + b"\x00\x00"
            (src / "3_unverified.wav").write_bytes(wav_unverified)
            (src / "3_unverified.json").write_text(json.dumps({"heard": "test", "said": ""}), encoding="utf-8")

            ns = cv.build_parser().parse_args(
                ["--dir", str(calib), "ingest", "--source", str(src), "--verified-only"]
            )
            self.assertEqual(cv.cmd_ingest(ns), 0)
            rows = cv.read_manifest(calib / "manifest.jsonl")
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["verified"])

    def test_lang_detection_and_cross_arch_secondary(self) -> None:
        self.assertEqual(cv.detect_text_lang("Vi skal mødes på kontoret i morgen"), "da")
        self.assertEqual(cv.detect_text_lang("Please check the build and run tests"), "en")
        self.assertEqual(cv.infer_asr_lang(Path("pianissimo-da-Q8_0.gguf")), "da")
        self.assertEqual(cv.infer_asr_lang(Path("ggml-edda-v0.2-q5_0.bin")), "da")
        self.assertEqual(cv.infer_asr_lang(Path("ggml-edda-turbo-en-da-q5_0.bin")), "auto")
        self.assertEqual(cv.infer_asr_lang(Path("parakeet-tdt-0.6b-v3-Q8_0.gguf")), "auto")

        ranked = [
            ("whisper_a", {"path": "/m/ggml-edda-turbo-en-da-q5_0.bin"}),
            ("whisper_b", {"path": "/m/ggml-large-v3-turbo-q5_0.bin"}),
            ("parakeet_a", {"path": "/m/parakeet-tdt-0.6b-v3-Q8_0.gguf"}),
        ]
        self.assertEqual(cv.select_cross_arch_secondary(ranked), "parakeet_a")

    def test_agy_and_vibe_parsers_and_helpers(self) -> None:
        agy_out = 'warning: something\n{"status":"SUCCESS","structured_output":{"results":[{"id":"c1","winner":"A"}]}}\n'
        self.assertEqual(cv.parse_agy_json_output(agy_out), {"results": [{"id": "c1", "winner": "A"}]})

        agy_fallback = '{"status":"SUCCESS","response":"```json\\n{\\"results\\":[]}\\n```"}'
        self.assertEqual(cv.parse_agy_json_output(agy_fallback), {"results": []})

        vibe_out = (
            'Reading API keys...\n'
            + json.dumps([
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": '```json\n{"results":[{"id":"c1"}]}\n```'}]},
            ])
        )
        self.assertEqual(cv.parse_vibe_json_output(vibe_out), {"results": [{"id": "c1"}]})

        self.assertEqual(cv.parse_candidates_arg("a, b , ,c"), ["a", "b", "c"])
        self.assertEqual(cv.parse_candidates_arg(""), [])

        with self.assertRaises(ValueError):
            cv.resolve_backend("vibe", for_audio=True)

        pool = [
            {"id": "tiny", "duration_secs": 0.4},
            {"id": "s1", "duration_secs": 2.0},
            {"id": "s2", "duration_secs": 2.5},
            {"id": "m1", "duration_secs": 6.0},
            {"id": "l1", "duration_secs": 15.0},
        ]
        picked = cv.select_stratified_unverified(pool, 3)
        self.assertEqual([p["id"] for p in picked], ["s2", "m1", "l1"])

    def test_holdout_gate_verdict(self) -> None:
        ok = cv.holdout_gate_verdict(12.0, 8.5, 85.0, 85.0)
        self.assertTrue(ok["passed"])
        regressed = cv.holdout_gate_verdict(8.0, 9.5, 90.0, 90.0)
        self.assertFalse(regressed["passed"])
        dropped_ent = cv.holdout_gate_verdict(10.0, 9.0, 95.0, 90.0)
        self.assertFalse(dropped_ent["passed"])


if __name__ == "__main__":
    unittest.main()
