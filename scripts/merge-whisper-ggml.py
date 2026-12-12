#!/usr/bin/env python3
"""Merge two architecturally identical Whisper GGML FP16/FP32 models (SLERP or linear)."""

import argparse
import math
import os
import struct
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np

GGML_FILE_MAGIC = 0x67676D6C
GGML_FTYPE_MOSTLY_F16 = 1

TYPE_META = {
    0: ("F32", np.float32, 4),
    1: ("F16", np.float16, 2),
}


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


def merge_arrays(
    b_arr: np.ndarray,
    f_arr: np.ndarray,
    alpha: float,
    method: str,
    n_dims: int,
    out_dtype,
) -> tuple[np.ndarray, bool, float]:
    b32 = b_arr.astype(np.float32, copy=False).ravel()
    f32 = f_arr.astype(np.float32, copy=False).ravel()

    norm_b = float(np.linalg.norm(b32))
    norm_f = float(np.linalg.norm(f32))
    if norm_b > 1e-8 and norm_f > 1e-8:
        cos_sim = max(-1.0, min(1.0, float(np.dot(b32, f32)) / (norm_b * norm_f)))
    else:
        cos_sim = 1.0

    used_slerp = False
    if method == "slerp" and n_dims >= 2 and norm_b > 1e-8 and norm_f > 1e-8 and cos_sim < 0.9995:
        omega = math.acos(cos_sim)
        sin_omega = math.sin(omega)
        if sin_omega > 1e-6:
            w0 = math.sin((1.0 - alpha) * omega) / sin_omega
            w1 = math.sin(alpha * omega) / sin_omega
            target_norm = (1.0 - alpha) * norm_b + alpha * norm_f
            merged32 = (w0 * (b32 / norm_b) + w1 * (f32 / norm_f)) * target_norm
            used_slerp = True
        else:
            merged32 = (1.0 - alpha) * b32 + alpha * f32
    else:
        merged32 = (1.0 - alpha) * b32 + alpha * f32

    return merged32.astype(out_dtype), used_slerp, cos_sim


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path, help="Base F16/F32 GGML model (.bin)")
    ap.add_argument("--finetune", required=True, type=Path, help="Fine-tuned F16/F32 GGML model (.bin)")
    ap.add_argument("--output", required=True, type=Path, help="Output merged F16 GGML path (.bin)")
    ap.add_argument("--method", choices=("slerp", "linear"), default="slerp")
    ap.add_argument("--alpha", type=float, default=0.6, help="Weight of --finetune (0.0=base, 1.0=finetune)")
    ap.add_argument("--encoder-alpha", type=float, default=None, help="Override alpha for encoder.* tensors")
    ap.add_argument("--decoder-alpha", type=float, default=None, help="Override alpha for decoder.* tensors")
    args = ap.parse_args()

    enc_alpha = args.encoder_alpha if args.encoder_alpha is not None else args.alpha
    dec_alpha = args.decoder_alpha if args.decoder_alpha is not None else args.alpha
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")

    total = 0
    slerp_cnt = 0
    linear_cnt = 0
    enc_cos: list[float] = []
    dec_cos: list[float] = []

    with args.base.open("rb") as fb, args.finetune.open("rb") as ff, tmp_out.open("wb") as fo:
        hb, n_mel_b, n_fft_b, flt_b, voc_b = read_header(fb)
        hf, n_mel_f, n_fft_f, flt_f, voc_f = read_header(ff)

        if hb[:10] != hf[:10]:
            raise RuntimeError(f"Hparam mismatch: base={hb[:10]} vs finetune={hf[:10]}")
        if (n_mel_b, n_fft_b) != (n_mel_f, n_fft_f) or flt_b != flt_f:
            raise RuntimeError("Mel filter mismatch between base and finetune models")
        prefix = min(len(voc_b), len(voc_f))
        if prefix < 50257 or voc_b[:prefix] != voc_f[:prefix]:
            raise RuntimeError(
                f"Vocabulary prefix mismatch (base={len(voc_b)}, finetune={len(voc_f)})"
            )

        ft_index = index_tensors(ff)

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
            if name_b not in ft_index:
                raise RuntimeError(f"Missing tensor in finetune model: {name_b}")
            n_dims_f, ttype_f, ne_f, ft_off, ft_bytes = ft_index.pop(name_b)
            if n_dims_b != n_dims_f or ne_b != ne_f:
                raise RuntimeError(
                    f"Tensor shape mismatch for {name_b}: base=({n_dims_b}, {ne_b}) vs finetune=({n_dims_f}, {ne_f})"
                )
            ff.seek(ft_off, os.SEEK_SET)
            raw_f = ff.read(ft_bytes)
            if len(raw_f) != ft_bytes:
                raise RuntimeError(f"Truncated finetune payload for {name_b}")
            _, ft_dtype, _ = TYPE_META[ttype_f]
            arr_f = np.frombuffer(raw_f, dtype=ft_dtype)

            if name_b.startswith("encoder."):
                a = enc_alpha
            elif name_b.startswith("decoder."):
                a = dec_alpha
            else:
                a = args.alpha

            _, out_dtype, _ = TYPE_META[ttype_b]
            merged, used_slerp, cos_sim = merge_arrays(
                arr_b, arr_f, a, args.method, n_dims_b, out_dtype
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
                linear_cnt += 1
            if name_b.startswith("encoder."):
                enc_cos.append(cos_sim)
            elif name_b.startswith("decoder."):
                dec_cos.append(cos_sim)

        if ft_index:
            extra = sorted(ft_index)[:5]
            raise RuntimeError(f"Finetune model has {len(ft_index)} unmatched tensors, e.g. {extra}")

    os.replace(tmp_out, args.output)
    enc_mean = sum(enc_cos) / max(len(enc_cos), 1)
    dec_mean = sum(dec_cos) / max(len(dec_cos), 1)
    out_mib = args.output.stat().st_size / (1024.0 * 1024.0)
    print(
        f"Merged {total} tensors ({slerp_cnt} slerp, {linear_cnt} linear, method={args.method}, "
        f"enc_alpha={enc_alpha:.2f}, dec_alpha={dec_alpha:.2f}): "
        f"mean_cos(enc={enc_mean:.5f}, dec={dec_mean:.5f}) -> {out_mib:.1f} MiB ({args.output})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
