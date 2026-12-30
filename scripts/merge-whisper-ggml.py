#!/usr/bin/env python3
"""Merge Whisper GGML FP16/FP32 models with MergeKit-style weight-space algorithms."""

from __future__ import annotations

import argparse
import math
import os
import re
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np

GGML_FILE_MAGIC = 0x67676D6C
GGML_FTYPE_MOSTLY_F16 = 1

TYPE_META = {
    0: ("F32", np.float32, 4),
    1: ("F16", np.float16, 2),
}

METHODS = (
    "slerp",
    "nuslerp",
    "linear",
    "task_arithmetic",
    "ties",
    "dare_linear",
    "dare_ties",
    "della",
    "della_linear",
    "breadcrumbs",
)

ENCODER_SCHEDULES = ("constant", "linear-ramp", "late-boost")
_ENCODER_BLOCK_RE = re.compile(r"^encoder\.blocks\.(\d+)\.")


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def encoder_layer_alpha(
    name: str,
    base_alpha: float,
    n_audio_layers: int,
    schedule: str,
) -> float:
    """Return the effective merge alpha for an encoder tensor under `schedule`.

    To tune or add a schedule, edit this function (and `ENCODER_SCHEDULES`),
    then run `scripts/merge-whisper-ggml.py --encoder-schedule <name>`.
    """
    if schedule == "constant":
        return clamp01(base_alpha)
    if schedule not in ENCODER_SCHEDULES:
        raise ValueError(f"Unsupported encoder schedule: {schedule}")
    if n_audio_layers <= 0:
        raise ValueError(f"n_audio_layers must be positive, got {n_audio_layers}")

    match = _ENCODER_BLOCK_RE.match(name)
    if match:
        layer_idx = max(0, min(n_audio_layers - 1, int(match.group(1))))
    elif name.startswith("encoder.ln_post."):
        layer_idx = n_audio_layers - 1
    else:
        # Early acoustic front-end (conv1, conv2, positional_embedding)
        layer_idx = 0

    if n_audio_layers == 1:
        return clamp01(base_alpha)

    if schedule == "linear-ramp":
        lo = clamp01(0.5 * base_alpha)
        hi = clamp01(1.35 * base_alpha)
        t = layer_idx / (n_audio_layers - 1)
        return clamp01(lo + (hi - lo) * t)

    # late-boost: hold early third near 0.35x, ramp upper two-thirds toward min(1.0, 1.25x)
    lo = clamp01(0.35 * base_alpha)
    hi = clamp01(1.25 * base_alpha)
    split = max(1, n_audio_layers // 3)
    if layer_idx < split:
        return lo
    denom = max(n_audio_layers - 1 - split, 1)
    t = (layer_idx - split) / denom
    return clamp01(lo + (hi - lo) * t)


def read_header(f: BinaryIO) -> tuple[tuple[int, ...], int, int, bytes, list[bytes]]:
    magic_raw = f.read(4)
    if len(magic_raw) != 4:
        raise RuntimeError("Unexpected EOF reading magic")
    (magic,) = struct.unpack("<I", magic_raw)
    if magic != GGML_FILE_MAGIC:
        raise RuntimeError(f"Bad GGML magic: 0x{magic:08x}")

    hparams = struct.unpack("<11i", f.read(44))
    n_mel, n_fft = struct.unpack("<2i", f.read(8))
    filters_bytes = f.read(n_mel * n_fft * 4)
    if len(filters_bytes) != n_mel * n_fft * 4:
        raise RuntimeError("Truncated mel filters")

    (n_vocab_file,) = struct.unpack("<i", f.read(4))
    vocab: list[bytes] = []
    for _ in range(n_vocab_file):
        (tok_len,) = struct.unpack("<I", f.read(4))
        tok = f.read(tok_len)
        if len(tok) != tok_len:
            raise RuntimeError("Truncated vocab token")
        vocab.append(tok)

    return hparams, n_mel, n_fft, filters_bytes, vocab


def read_tensor_header(f: BinaryIO):
    hdr = f.read(12)
    if not hdr:
        return None
    if len(hdr) != 12:
        raise RuntimeError("Truncated tensor header")
    n_dims, name_len, ttype = struct.unpack("<3i", hdr)
    if ttype not in TYPE_META:
        raise RuntimeError(
            f"Unsupported tensor ttype={ttype}; merge requires unquantized F16/F32 inputs"
        )
    ne = struct.unpack(f"<{n_dims}i", f.read(4 * n_dims))
    name = f.read(name_len).decode("utf-8")
    _, np_dtype, bpe = TYPE_META[ttype]
    nelems = 1
    for d in ne:
        nelems *= d
    nbytes = nelems * bpe
    return n_dims, ttype, ne, name, np_dtype, nbytes


def read_tensor(f: BinaryIO):
    parsed = read_tensor_header(f)
    if parsed is None:
        return None
    n_dims, ttype, ne, name, np_dtype, nbytes = parsed
    raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise RuntimeError(f"Truncated tensor payload for {name}")
    arr = np.frombuffer(raw, dtype=np_dtype)
    return n_dims, ttype, ne, name, arr


def index_tensors(f: BinaryIO) -> dict[str, tuple[int, int, tuple[int, ...], int, int]]:
    idx: dict[str, tuple[int, int, tuple[int, ...], int, int]] = {}
    while True:
        parsed = read_tensor_header(f)
        if parsed is None:
            break
        n_dims, ttype, ne, name, _np_dtype, nbytes = parsed
        offset = f.tell()
        f.seek(nbytes, os.SEEK_CUR)
        idx[name] = (n_dims, ttype, ne, offset, nbytes)
    return idx


def parse_finetune_spec(spec: str) -> tuple[Path, float]:
    # Support PATH or PATH:WEIGHT (avoiding splitting Windows/Unix paths unnecessarily)
    if ":" in spec:
        head, tail = spec.rsplit(":", 1)
        try:
            w = float(tail)
            if head:
                return Path(head), w
        except ValueError:
            pass
    return Path(spec), 1.0


def slerp_vectors(b32: np.ndarray, f32: np.ndarray, alpha: float) -> tuple[np.ndarray, bool, float]:
    norm_b = float(np.linalg.norm(b32))
    norm_f = float(np.linalg.norm(f32))
    if norm_b > 1e-8 and norm_f > 1e-8:
        cos_sim = max(-1.0, min(1.0, float(np.dot(b32, f32)) / (norm_b * norm_f)))
    else:
        cos_sim = 1.0

    if norm_b > 1e-8 and norm_f > 1e-8 and cos_sim < 0.9995:
        omega = math.acos(cos_sim)
        sin_omega = math.sin(omega)
        if sin_omega > 1e-6:
            w0 = math.sin((1.0 - alpha) * omega) / sin_omega
            w1 = math.sin(alpha * omega) / sin_omega
            target_norm = (1.0 - alpha) * norm_b + alpha * norm_f
            return (w0 * (b32 / norm_b) + w1 * (f32 / norm_f)) * target_norm, True, cos_sim
    return (1.0 - alpha) * b32 + alpha * f32, False, cos_sim


def ties_disjoint_merge(deltas: list[np.ndarray]) -> np.ndarray:
    """Elect consensus sign by total mass across models and average aligned non-zero deltas."""
    if len(deltas) == 1:
        return deltas[0]
    total_mass = np.zeros_like(deltas[0], dtype=np.float32)
    for d in deltas:
        total_mass += d
    elected_sign = np.sign(total_mass)
    merged = np.zeros_like(deltas[0], dtype=np.float32)
    counts = np.zeros_like(deltas[0], dtype=np.float32)
    for d in deltas:
        mask = (np.sign(d) == elected_sign) & (d != 0.0)
        if np.any(mask):
            merged[mask] += d[mask]
            counts[mask] += 1.0
    nonzero = counts > 0.0
    merged[nonzero] /= counts[nonzero]
    return merged


def trim_topk_threshold(arr: np.ndarray, keep_fraction: float) -> np.ndarray:
    frac = max(0.0, min(1.0, keep_fraction))
    if frac >= 1.0:
        return arr
    if frac <= 0.0 or arr.size == 0:
        return np.zeros_like(arr)
    abs_a = np.abs(arr)
    k = max(1, int(math.ceil(frac * arr.size)))
    kth = float(np.partition(abs_a, arr.size - k)[arr.size - k])
    if kth <= 0.0:
        return arr
    return np.where(abs_a >= kth, arr, 0.0)


def apply_breadcrumbs_mask(arr: np.ndarray, density: float, gamma: float) -> np.ndarray:
    """Keep middle band [bottom (1 - density) .. top (1 - gamma)] by magnitude."""
    n = arr.size
    if n == 0:
        return arr
    abs_a = np.abs(arr)
    density_c = max(0.01, min(1.0, density))
    gamma_c = max(0.0, min(0.5, gamma))
    k_lo = max(1, min(n, int(math.ceil(density_c * n))))
    lo_thresh = float(np.partition(abs_a, n - k_lo)[n - k_lo])
    if gamma_c > 0.0:
        k_hi = max(1, min(n, int(math.floor((1.0 - gamma_c) * n))))
        hi_thresh = float(np.partition(abs_a, k_hi - 1)[k_hi - 1])
        mask = (abs_a >= lo_thresh) & (abs_a <= hi_thresh)
    else:
        mask = abs_a >= lo_thresh
    return np.where(mask, arr, 0.0)


def apply_magprune(
    delta: np.ndarray,
    ne: tuple[int, ...],
    n_dims: int,
    density: float,
    epsilon: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """DELLA MagPrune: rank |delta| row-wise and drop smallest deltas more often, rescaling 1/(1-p)."""
    n = delta.size
    if n == 0:
        return delta
    p_mean = max(0.0, min(0.99, 1.0 - density))
    if p_mean <= 0.0:
        return delta

    ncols = int(ne[0]) if n_dims >= 2 and ne[0] > 1 else n
    nrows = n // ncols
    mat = delta.reshape((nrows, ncols))
    # rank 0 = largest |delta|, rank ncols-1 = smallest |delta|
    ranks = np.argsort(np.argsort(-np.abs(mat), axis=-1), axis=-1).astype(np.float32)
    half_eps = epsilon * 0.5
    p_min = max(0.0, p_mean - half_eps)
    p_max = min(0.99, p_mean + half_eps)
    denom = float(max(ncols - 1, 1))
    probs = p_min + (p_max - p_min) * (ranks / denom)

    keep = rng.random(size=mat.shape, dtype=np.float32) >= probs
    out = np.where(keep, mat / (1.0 - probs), 0.0)
    return out.ravel()


def merge_tensor(
    method: str,
    b_arr: np.ndarray,
    ft_arrs: list[np.ndarray],
    ft_weights: list[float],
    alpha: float,
    n_dims: int,
    ne: tuple[int, ...],
    density: float,
    epsilon: float,
    gamma: float,
    bias_mode: str,
    rng: np.random.Generator,
    out_dtype,
) -> tuple[np.ndarray, bool, float]:
    b32 = b_arr.astype(np.float32, copy=False).ravel()
    f32s = [a.astype(np.float32, copy=False).ravel() for a in ft_arrs]

    norm_b = float(np.linalg.norm(b32))
    norm_f0 = float(np.linalg.norm(f32s[0]))
    if norm_b > 1e-8 and norm_f0 > 1e-8:
        cos_sim = max(-1.0, min(1.0, float(np.dot(b32, f32s[0])) / (norm_b * norm_f0)))
    else:
        cos_sim = 1.0

    # Keep 1D vectors (LayerNorm scales/biases) smooth so pruning never destabilizes norms
    if n_dims < 2:
        if bias_mode == "base":
            return b32.astype(out_dtype), False, cos_sim
        w_sum = sum(ft_weights) or 1.0
        weighted_ft = sum(w * f for w, f in zip(ft_weights, f32s)) / w_sum
        merged32 = (1.0 - alpha) * b32 + alpha * weighted_ft
        return merged32.astype(out_dtype), False, cos_sim

    if method == "slerp":
        merged32, used_slerp, _ = slerp_vectors(b32, f32s[0], alpha)
        return merged32.astype(out_dtype), used_slerp, cos_sim

    if method == "nuslerp":
        # Weighted NuSLERP in task-vector or weight space depending on multi-finetune count
        if len(f32s) == 1:
            merged32, used_slerp, _ = slerp_vectors(b32, f32s[0], alpha)
            return merged32.astype(out_dtype), used_slerp, cos_sim
        d0 = f32s[0] - b32
        d1 = f32s[1] - b32
        t = ft_weights[1] / max(ft_weights[0] + ft_weights[1], 1e-8)
        d_slerp, used_slerp, _ = slerp_vectors(d0, d1, t)
        merged32 = b32 + alpha * d_slerp
        return merged32.astype(out_dtype), used_slerp, cos_sim

    deltas = [f - b32 for f in f32s]

    if method == "linear":
        w_sum = sum(ft_weights) or 1.0
        delta_m = sum((w / w_sum) * d for w, d in zip(ft_weights, deltas))
        merged32 = b32 + alpha * delta_m
        return merged32.astype(out_dtype), False, cos_sim

    if method == "task_arithmetic":
        delta_m = sum(w * d for w, d in zip(ft_weights, deltas))
        merged32 = b32 + alpha * delta_m
        return merged32.astype(out_dtype), False, cos_sim

    if method == "ties":
        trimmed = [w * trim_topk_threshold(d, density) for w, d in zip(ft_weights, deltas)]
        delta_m = ties_disjoint_merge(trimmed)
        merged32 = b32 + alpha * delta_m
        return merged32.astype(out_dtype), False, cos_sim

    if method in ("dare_linear", "dare_ties"):
        dens = max(0.01, min(1.0, density))
        sparsified: list[np.ndarray] = []
        for w, d in zip(ft_weights, deltas):
            keep = rng.random(size=d.shape, dtype=np.float32) < dens
            sparsified.append(w * np.where(keep, d / dens, 0.0))
        if method == "dare_ties":
            delta_m = ties_disjoint_merge(sparsified)
        else:
            delta_m = sum(sparsified)
        merged32 = b32 + alpha * delta_m
        return merged32.astype(out_dtype), False, cos_sim

    if method in ("della", "della_linear"):
        pruned = [
            w * apply_magprune(d, ne, n_dims, density, epsilon, rng)
            for w, d in zip(ft_weights, deltas)
        ]
        if method == "della":
            delta_m = ties_disjoint_merge(pruned)
        else:
            delta_m = sum(pruned)
        merged32 = b32 + alpha * delta_m
        return merged32.astype(out_dtype), False, cos_sim

    if method == "breadcrumbs":
        masked = [
            w * apply_breadcrumbs_mask(d, density, gamma)
            for w, d in zip(ft_weights, deltas)
        ]
        delta_m = ties_disjoint_merge(masked)
        merged32 = b32 + alpha * delta_m
        return merged32.astype(out_dtype), False, cos_sim

    raise ValueError(f"Unsupported merge method: {method}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path, help="Base F16/F32 GGML model (.bin)")
    ap.add_argument(
        "--finetune",
        required=True,
        action="append",
        help="Fine-tuned F16/F32 GGML path (repeatable; optional PATH:WEIGHT syntax)",
    )
    ap.add_argument("--output", required=True, type=Path, help="Output merged F16 GGML path (.bin)")
    ap.add_argument("--method", choices=METHODS, default="slerp")
    ap.add_argument("--alpha", type=float, default=0.6, help="Overall merge scale / finetune weight")
    ap.add_argument("--encoder-alpha", type=float, default=None, help="Override alpha for encoder.*")
    ap.add_argument(
        "--encoder-schedule",
        choices=ENCODER_SCHEDULES,
        default="constant",
        help="Layer-wise alpha schedule across encoder layers (default: constant)",
    )
    ap.add_argument("--decoder-alpha", type=float, default=None, help="Override alpha for decoder.*")
    ap.add_argument("--density", type=float, default=0.6, help="Retention fraction for ties/dare/della/breadcrumbs")
    ap.add_argument("--epsilon", type=float, default=0.15, help="DELLA MagPrune drop-prob spread")
    ap.add_argument("--gamma", type=float, default=0.01, help="Breadcrumbs top-outlier trim fraction")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for DARE/DELLA")
    ap.add_argument("--bias-mode", choices=("linear", "base"), default="linear")
    args = ap.parse_args()

    ft_specs = [parse_finetune_spec(s) for s in args.finetune]
    if args.method == "slerp" and len(ft_specs) != 1:
        raise RuntimeError("--method slerp requires exactly 1 --finetune model against --base")
    if args.method == "nuslerp" and len(ft_specs) not in (1, 2):
        raise RuntimeError("--method nuslerp supports 1 or 2 --finetune models")

    enc_alpha = args.encoder_alpha if args.encoder_alpha is not None else args.alpha
    dec_alpha = args.decoder_alpha if args.decoder_alpha is not None else args.alpha
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")

    total = 0
    slerp_cnt = 0
    other_cnt = 0
    enc_cos: list[float] = []
    dec_cos: list[float] = []
    rng = np.random.default_rng(args.seed)

    ft_files = [p.open("rb") for p, _ in ft_specs]
    ft_weights = [w for _, w in ft_specs]
    try:
        with args.base.open("rb") as fb, tmp_out.open("wb") as fo:
            hb, n_mel_b, n_fft_b, flt_b, voc_b = read_header(fb)
            ft_indices = []
            for idx, ff in enumerate(ft_files):
                hf, n_mel_f, n_fft_f, flt_f, voc_f = read_header(ff)
                if hb[:10] != hf[:10]:
                    raise RuntimeError(f"Hparam mismatch in finetune #{idx}: {hb[:10]} vs {hf[:10]}")
                if (n_mel_b, n_fft_b) != (n_mel_f, n_fft_f) or flt_b != flt_f:
                    raise RuntimeError(f"Mel filter mismatch in finetune #{idx}")
                prefix = min(len(voc_b), len(voc_f))
                if prefix < 50257 or voc_b[:prefix] != voc_f[:prefix]:
                    raise RuntimeError(
                        f"Vocabulary prefix mismatch in finetune #{idx} (base={len(voc_b)}, ft={len(voc_f)})"
                    )
                ft_indices.append(index_tensors(ff))

            out_hparams = list(hb)
            out_hparams[10] = GGML_FTYPE_MOSTLY_F16
            fo.write(struct.pack("<I", GGML_FILE_MAGIC))
            fo.write(struct.pack("<11i", *out_hparams))
            fo.write(struct.pack("<2i", n_mel_b, n_fft_b))
            fo.write(flt_b)
            fo.write(struct.pack("<i", len(voc_b)))
            for tok in voc_b:
                fo.write(struct.pack("<I", len(tok)))
                fo.write(tok)

            while True:
                tb = read_tensor(fb)
                if tb is None:
                    break

                n_dims_b, ttype_b, ne_b, name_b, arr_b = tb
                ft_arrs: list[np.ndarray] = []
                for idx, (ff, ft_idx) in enumerate(zip(ft_files, ft_indices)):
                    if name_b not in ft_idx:
                        raise RuntimeError(f"Missing tensor {name_b} in finetune #{idx}")
                    n_dims_f, ttype_f, ne_f, ft_off, ft_bytes = ft_idx.pop(name_b)
                    if n_dims_b != n_dims_f or ne_b != ne_f:
                        raise RuntimeError(
                            f"Shape mismatch for {name_b} in finetune #{idx}: "
                            f"base=({n_dims_b}, {ne_b}) vs ft=({n_dims_f}, {ne_f})"
                        )
                    ff.seek(ft_off, os.SEEK_SET)
                    raw_f = ff.read(ft_bytes)
                    if len(raw_f) != ft_bytes:
                        raise RuntimeError(f"Truncated payload for {name_b} in finetune #{idx}")
                    _, ft_dtype, _ = TYPE_META[ttype_f]
                    ft_arrs.append(np.frombuffer(raw_f, dtype=ft_dtype))

                if name_b.startswith("encoder."):
                    a = encoder_layer_alpha(name_b, enc_alpha, hb[4], args.encoder_schedule)
                elif name_b.startswith("decoder."):
                    a = dec_alpha
                else:
                    a = args.alpha

                _, out_dtype, _ = TYPE_META[ttype_b]
                merged, used_slerp, cos_sim = merge_tensor(
                    args.method,
                    arr_b,
                    ft_arrs,
                    ft_weights,
                    a,
                    n_dims_b,
                    ne_b,
                    args.density,
                    args.epsilon,
                    args.gamma,
                    args.bias_mode,
                    rng,
                    out_dtype,
                )
                name_bytes = name_b.encode("utf-8")
                fo.write(struct.pack("<3i", n_dims_b, len(name_bytes), ttype_b))
                fo.write(struct.pack(f"<{n_dims_b}i", *ne_b))
                fo.write(name_bytes)
                fo.write(merged.tobytes())

                total += 1
                if used_slerp:
                    slerp_cnt += 1
                else:
                    other_cnt += 1
                if name_b.startswith("encoder."):
                    enc_cos.append(cos_sim)
                elif name_b.startswith("decoder."):
                    dec_cos.append(cos_sim)

            for idx, ft_idx in enumerate(ft_indices):
                if ft_idx:
                    extra = sorted(ft_idx)[:5]
                    raise RuntimeError(f"Finetune #{idx} has {len(ft_idx)} unmatched tensors: {extra}")
    finally:
        for ff in ft_files:
            ff.close()

    os.replace(tmp_out, args.output)
    enc_mean = sum(enc_cos) / max(len(enc_cos), 1)
    dec_mean = sum(dec_cos) / max(len(dec_cos), 1)
    out_mib = args.output.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Merged {total} tensors (method={args.method}, slerp={slerp_cnt}, other={other_cnt}, "
        f"enc_alpha={enc_alpha:.2f}, enc_schedule={args.encoder_schedule}, "
        f"dec_alpha={dec_alpha:.2f}, density={args.density:.2f}): "
        f"mean_cos(enc={enc_mean:.5f}, dec={dec_mean:.5f}) -> {out_mib:.1f} MiB ({args.output})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
