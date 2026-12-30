"""Unit tests for scripts/merge-whisper-ggml.py."""

from __future__ import annotations

import importlib.util
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_PATH = Path(__file__).resolve().parent / "merge-whisper-ggml.py"
_SPEC = importlib.util.spec_from_file_location("merge_whisper_ggml", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
mw = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mw)


def write_tiny_ggml(
    path: Path,
    tensors: list[tuple[str, np.ndarray]],
    *,
    magic: int = mw.GGML_FILE_MAGIC,
    n_audio_layer: int = 4,
    n_vocab: int = 50257,
) -> None:
    """Write a minimal valid F16 GGML Whisper file for end-to-end CLI tests."""
    n_mel, n_fft = 1, 1
    hparams = [n_vocab, 10, 4, 1, n_audio_layer, 10, 4, 1, 1, n_mel, mw.GGML_FTYPE_MOSTLY_F16]
    with path.open("wb") as f:
        f.write(struct.pack("<I", magic))
        f.write(struct.pack("<11i", *hparams))
        f.write(struct.pack("<2i", n_mel, n_fft))
        f.write(np.zeros((n_mel, n_fft), dtype=np.float32).tobytes())
        f.write(struct.pack("<i", n_vocab))
        for _ in range(n_vocab):
            f.write(struct.pack("<I", 1))
            f.write(b"a")
        for name, arr in tensors:
            arr16 = arr.astype(np.float16)
            name_b = name.encode("utf-8")
            ne = tuple(arr16.shape)
            f.write(struct.pack("<3i", len(ne), len(name_b), 1))
            f.write(struct.pack(f"<{len(ne)}i", *ne))
            f.write(name_b)
            f.write(arr16.tobytes())


def read_ggml_tensors(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        mw.read_header(f)
        while True:
            item = mw.read_tensor(f)
            if item is None:
                break
            _nd, _tt, ne, name, arr = item
            out[name] = arr.reshape(ne).copy()
    return out


class EncoderScheduleTests(unittest.TestCase):
    def test_constant_schedule_is_backward_compatible(self):
        for name in (
            "encoder.conv1.weight",
            "encoder.blocks.0.attn.query.weight",
            "encoder.blocks.15.mlp.0.weight",
            "encoder.blocks.31.attn.out.weight",
            "encoder.ln_post.weight",
        ):
            self.assertAlmostEqual(mw.encoder_layer_alpha(name, 0.60, 32, "constant"), 0.60)
        self.assertEqual(mw.encoder_layer_alpha("encoder.blocks.0.attn.query.weight", 1.5, 32, "constant"), 1.0)
        self.assertEqual(mw.encoder_layer_alpha("encoder.blocks.0.attn.query.weight", -0.2, 32, "constant"), 0.0)

    def test_linear_ramp_endpoints_and_monotonicity(self):
        vals = [
            mw.encoder_layer_alpha(f"encoder.blocks.{i}.attn.query.weight", 0.60, 32, "linear-ramp")
            for i in range(32)
        ]
        self.assertAlmostEqual(vals[0], 0.30, places=6)
        self.assertAlmostEqual(vals[-1], 0.81, places=6)
        for a, b in zip(vals, vals[1:]):
            self.assertLessEqual(a, b)
        self.assertAlmostEqual(mw.encoder_layer_alpha("encoder.conv1.weight", 0.60, 32, "linear-ramp"), 0.30)
        self.assertAlmostEqual(mw.encoder_layer_alpha("encoder.ln_post.weight", 0.60, 32, "linear-ramp"), 0.81)
        # Upper clamp at 1.0
        self.assertEqual(
            mw.encoder_layer_alpha("encoder.blocks.31.attn.query.weight", 0.90, 32, "linear-ramp"), 1.0
        )

    def test_late_boost_early_hold_and_upper_ramp(self):
        vals = [
            mw.encoder_layer_alpha(f"encoder.blocks.{i}.attn.query.weight", 0.60, 32, "late-boost")
            for i in range(32)
        ]
        # Early third (0..9) held at 0.35 * 0.60 = 0.21
        for i in range(10):
            self.assertAlmostEqual(vals[i], 0.21, places=6)
        # Upper two-thirds climb monotonically to min(1.0, 1.25 * 0.60) = 0.75
        self.assertAlmostEqual(vals[10], 0.21, places=6)
        self.assertAlmostEqual(vals[-1], 0.75, places=6)
        self.assertGreater(vals[20], vals[10])
        for a, b in zip(vals, vals[1:]):
            self.assertLessEqual(a, b)
        # Upper clamp at 1.0
        self.assertEqual(
            mw.encoder_layer_alpha("encoder.blocks.31.attn.query.weight", 0.95, 32, "late-boost"), 1.0
        )

    def test_invalid_schedule_and_layer_count_raise(self):
        with self.assertRaises(ValueError):
            mw.encoder_layer_alpha("encoder.blocks.0.attn.query.weight", 0.5, 32, "bogus")
        with self.assertRaises(ValueError):
            mw.encoder_layer_alpha("encoder.blocks.0.attn.query.weight", 0.5, 0, "linear-ramp")


class MergeNegativeControlTests(unittest.TestCase):
    def test_zero_alpha_matches_base_exactly_across_schedules(self):
        rng = np.random.default_rng(7)
        base = rng.standard_normal((4, 4)).astype(np.float16)
        ft = (base.astype(np.float32) + 0.5).astype(np.float16)
        for method in ("linear", "dare_ties", "slerp"):
            for schedule in mw.ENCODER_SCHEDULES:
                merged, _, _ = mw.merge_tensor(
                    method,
                    base,
                    [ft],
                    [1.0],
                    mw.encoder_layer_alpha("encoder.blocks.2.attn.query.weight", 0.0, 4, schedule),
                    2,
                    base.shape,
                    0.6,
                    0.15,
                    0.01,
                    "base",
                    np.random.default_rng(42),
                    np.float16,
                )
                np.testing.assert_array_equal(merged, base.ravel())

    def test_cli_zero_alpha_and_corrupt_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_p = root / "base.bin"
            ft_p = root / "ft.bin"
            bad_shape_p = root / "bad_shape.bin"
            bad_magic_p = root / "bad_magic.bin"
            out_p = root / "out.bin"

            t_base = [
                ("encoder.blocks.0.attn.query.weight", np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float16)),
                ("encoder.blocks.3.attn.query.weight", np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float16)),
                ("decoder.blocks.0.attn.query.weight", np.array([[0.5, -0.5], [1.5, -1.5]], dtype=np.float16)),
            ]
            t_ft = [(n, (a.astype(np.float32) + 2.0).astype(np.float16)) for n, a in t_base]
            t_bad = [
                ("encoder.blocks.0.attn.query.weight", np.zeros((2, 3), dtype=np.float16)),
                t_ft[1],
                t_ft[2],
            ]

            write_tiny_ggml(base_p, t_base)
            write_tiny_ggml(ft_p, t_ft)
            write_tiny_ggml(bad_shape_p, t_bad)
            write_tiny_ggml(bad_magic_p, t_ft, magic=0xDEADBEEF)

            # Negative control: alpha=0.0 produces exact base tensors even with non-constant schedule
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--base",
                    str(base_p),
                    "--finetune",
                    str(ft_p),
                    "--output",
                    str(out_p),
                    "--method",
                    "linear",
                    "--encoder-alpha",
                    "0.0",
                    "--decoder-alpha",
                    "0.0",
                    "--encoder-schedule",
                    "linear-ramp",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("enc_schedule=linear-ramp", res.stdout)
            got = read_ggml_tensors(out_p)
            for name, arr in t_base:
                np.testing.assert_array_equal(got[name], arr)

            # Default schedule behaves identically to constant (layer 0 and layer 3 move equally)
            out_default = root / "out_default.bin"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--base",
                    str(base_p),
                    "--finetune",
                    str(ft_p),
                    "--output",
                    str(out_default),
                    "--method",
                    "linear",
                    "--encoder-alpha",
                    "0.5",
                    "--decoder-alpha",
                    "0.0",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            got_def = read_ggml_tensors(out_default)
            np.testing.assert_allclose(got_def["encoder.blocks.0.attn.query.weight"], t_base[0][1] + 1.0, atol=1e-2)
            np.testing.assert_allclose(got_def["encoder.blocks.3.attn.query.weight"], t_base[1][1] + 1.0, atol=1e-2)

            # Shape mismatch fails cleanly
            bad1 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--base",
                    str(base_p),
                    "--finetune",
                    str(bad_shape_p),
                    "--output",
                    str(root / "bad1.bin"),
                    "--method",
                    "linear",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad1.returncode, 0)
            self.assertIn("Shape mismatch", bad1.stderr)

            # Corrupt GGML magic fails cleanly
            bad2 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--base",
                    str(base_p),
                    "--finetune",
                    str(bad_magic_p),
                    "--output",
                    str(root / "bad2.bin"),
                    "--method",
                    "linear",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad2.returncode, 0)
            self.assertIn("Bad GGML magic", bad2.stderr)


if __name__ == "__main__":
    unittest.main()
