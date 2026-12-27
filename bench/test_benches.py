#!/usr/bin/env python3
"""Deterministic unit tests for offline bench scripts (`verify_bench`, `spec_probe`)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import spec_probe
import verify_bench


class VerifyBenchTests(unittest.TestCase):
    def test_token_diff_catches_drop_swap_insert(self) -> None:
        drop_v = verify_bench.verify_token_diff(
            "Please upload the quarterly report before Friday.",
            "Please upload the report before Friday.",
            mode="clean",
        )
        self.assertFalse(drop_v.passed)
        self.assertEqual(drop_v.reason, "drop")

        swap_num_v = verify_bench.verify_token_diff(
            "Meet Henrik at 14:30 in room 204.",
            "Meet Henrik at 14:30 in room 207.",
            mode="clean",
        )
        self.assertFalse(swap_num_v.passed)
        self.assertEqual(swap_num_v.reason, "swap")

        swap_name_v = verify_bench.verify_token_diff(
            "Send the package to Aarhus tomorrow.",
            "Send the package to Bergen tomorrow.",
            mode="clean",
        )
        self.assertFalse(swap_name_v.passed)
        self.assertEqual(swap_name_v.reason, "swap")

        insert_v = verify_bench.verify_token_diff(
            "Deploy the service after tests pass.",
            "Deploy um the service after tests pass.",
            mode="clean",
        )
        self.assertFalse(insert_v.passed)
        self.assertEqual(insert_v.reason, "insert")

    def test_token_diff_allows_legitimate_cleanup_and_concise(self) -> None:
        fillers = verify_bench.verify_token_diff(
            "Um so the server is you know really slow today.",
            "The server is really slow today.",
            mode="clean",
        )
        self.assertTrue(fillers.passed)

        da_corr = verify_bench.verify_token_diff(
            "Vi tager toget på torsdag, nej vent, på fredag.",
            "Vi tager toget på fredag.",
            mode="clean",
        )
        self.assertTrue(da_corr.passed)

        code_ok = verify_bench.verify_token_diff(
            "run git commit dash dash amend dash dash no edit",
            "git commit --amend --no-edit",
            mode="code",
        )
        self.assertTrue(code_ok.passed)

        hinted = verify_bench.verify_token_diff(
            "Watch Mister Bowlin tonight.",
            "Watch Mister Ballen tonight.",
            mode="clean",
            hints={"ballen"},
            hint_heard={"bowlin"},
        )
        self.assertTrue(hinted.passed)

        concise = verify_bench.verify_token_diff(
            "Like honestly I feel like maybe we could benchmark all three models.",
            "Let us benchmark all three models.",
            mode="concise",
        )
        self.assertTrue(concise.passed)

    def test_restt_and_logprob_proxies_and_fault_injectors(self) -> None:
        raw = "Ship the build on Friday morning."
        clean = "Ship the build on Friday morning."
        rng = random.Random(42)

        dropped = verify_bench.inject_drop_content_word(raw, clean, "clean", rng)
        self.assertIsNotNone(dropped)
        self.assertFalse(verify_bench.verify_restt_align(raw, dropped or "").passed)

        filled = verify_bench.inject_insert_filler(raw, clean, rng)
        self.assertIsNotNone(filled)
        self.assertFalse(verify_bench.verify_logprob_proxy(raw, filled or "").passed)

        self.assertIsNone(
            verify_bench.inject_drop_content_word(raw, clean, "concise", rng)
        )
        corr_case = {"taken_back": "north", "kept": "marital"}
        mutated = verify_bench.inject_drop_self_correction(
            corr_case, "Actual marital status."
        )
        self.assertEqual(mutated, "Actual north status.")

    def test_loads_all_474_cases(self) -> None:
        cases = verify_bench.load_cases()
        self.assertEqual(len(cases), 474)


class SpecProbeTests(unittest.TestCase):
    def test_ols_regression_exact_line(self) -> None:
        intercept, slope, r2 = spec_probe.ols_regression([1.0, 2.0, 3.0], [10.0, 15.0, 20.0])
        self.assertAlmostEqual(intercept, 5.0, places=6)
        self.assertAlmostEqual(slope, 5.0, places=6)
        self.assertAlmostEqual(r2, 1.0, places=6)

    def test_prefix_and_copy_metrics(self) -> None:
        self.assertEqual(
            spec_probe.prefix_match_rate("a b c d", "a b x d"),
            (2, 4),
        )
        self.assertAlmostEqual(
            spec_probe.lcs_copy_rate("um hello world today", "Hello world today."),
            1.0,
            places=6,
        )

    def test_analyze_prefixes_and_probe_shape(self) -> None:
        prefixes = spec_probe.analyze_prefixes()
        sections = {row["section"] for row in prefixes}
        self.assertTrue({"clean", "clean-da", "concise", "concise-da", "code"} <= sections)

        data = spec_probe.run_probe()
        self.assertEqual(data["cases"], 474)
        self.assertEqual(data["result_files"], 21)
        self.assertIn("gate", data)
        self.assertGreaterEqual(data["gate"]["qwen4b_decode_share"], 0.0)
        self.assertLessEqual(data["gate"]["qwen4b_decode_share"], 1.0)


if __name__ == "__main__":
    unittest.main()
