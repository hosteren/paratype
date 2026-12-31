#!/usr/bin/env python3
"""Head-to-head ASR benchmark across Parakeet/Ekko GGUF and Whisper/Edda GGML models."""

import argparse
import ctypes
import json
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path


class ParatypeResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("error", ctypes.c_char_p),
        ("transcribe_ms", ctypes.c_double),
        ("code", ctypes.c_int),
    ]


def read_rss_mib() -> float:
    try:
        raw = Path("/proc/self/statm").read_text().split()
        return (int(raw[1]) * 4096.0) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def load_wav_f32(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise RuntimeError(f"{path}: expected 16-bit PCM WAV, got {sw*8}-bit")
    samples = [s / 32768.0 for (s,) in struct.iter_unpack("<h", raw)]
    if ch > 1:
        mono = []
        for i in range(0, len(samples), ch):
            mono.append(sum(samples[i : i + ch]) / ch)
        samples = mono
    return samples, sr


def word_error_rate(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r)][len(h)] / len(r)


def resolve_lang(model_name: str, mode: str) -> bytes | None:
    if mode == "auto":
        return b"auto"
    if mode in ("da", "en"):
        return mode.encode("ascii")
    low = model_name.lower()
    if "edda-turbo" in low or "en-da" in low or "turbo" in low:
        return b"auto"
    if "edda" in low or "ekko" in low or "pianissimo-da" in low:
        return b"da"
    return None


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_models_dir = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "paratype/models"
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wavs", nargs="*", type=Path, help="16-bit PCM WAV files")
    ap.add_argument("--models-dir", type=Path, default=default_models_dir)
    ap.add_argument("--model", action="append", type=Path, default=[], help="Explicit model path (repeatable)")
    ap.add_argument("--lang", choices=("default", "auto", "da", "en"), default="default")
    ap.add_argument("--no-prompt", action="store_true", help="Skip Whisper +prompt hotwords pass")
    args = ap.parse_args()

    lib_path = repo_root / "core/build/libparatype_core.so"
    if not lib_path.exists():
        print(f"Missing {lib_path}; build core/build first.", file=sys.stderr)
        return 2

    wavs = list(args.wavs)
    if not wavs:
        default_wav = Path(tempfile.gettempdir()) / "paratype-last.wav"
        if default_wav.exists():
            wavs = [default_wav]
    if not wavs:
        print("Pass one or more 16-bit WAV paths (or record once with PARATYPE_DEBUG_WAV=1).", file=sys.stderr)
        return 1

    if args.model:
        models = [p for p in args.model if p.is_file()]
    else:
        models = sorted(
            p
            for p in args.models_dir.iterdir()
            if p.is_file()
            and p.suffix in {".gguf", ".bin"}
            and not p.name.startswith("Ternary-Bonsai")
        )
    if not models:
        print(f"No ASR models found under {args.models_dir}", file=sys.stderr)
        return 1

    lib = ctypes.CDLL(str(lib_path))
    lib.paratype_core_open.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.paratype_core_open.restype = ctypes.c_void_p
    lib.paratype_core_close.argtypes = [ctypes.c_void_p]
    lib.paratype_core_engine_backend.argtypes = [ctypes.c_void_p]
    lib.paratype_core_engine_backend.restype = ctypes.c_char_p
    lib.paratype_core_transcribe_pcm_nbest_prompt_json.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.paratype_core_transcribe_pcm_nbest_prompt_json.restype = ParatypeResult
    lib.paratype_core_free_result.argtypes = [ctypes.POINTER(ParatypeResult)]
    lib.paratype_core_free_string.argtypes = [ctypes.c_char_p]

    hotwords = b"Paratype, Larynx, Olsen-banden, Ove Sprog\xc3\xb8e, Linkin Park, MrBallen"

    for wav_path in wavs:
        samples, sr = load_wav_f32(wav_path)
        audio_ms = (len(samples) / sr) * 1000.0
        c_pcm = (ctypes.c_float * len(samples))(*samples)
        ref_txt = wav_path.with_suffix(".txt")
        ref = ref_txt.read_text(encoding="utf-8").strip() if ref_txt.exists() else None
        print(f"\n=== Clip: {wav_path} ({audio_ms/1000.0:.2f}s @ {sr} Hz) ===")
        if ref:
            print(f"Ref: {ref!r}")

        for m in models:
            rss_before = read_rss_mib()
            load_ms = ctypes.c_double()
            err = ctypes.c_char_p()
            eng = lib.paratype_core_open(str(m).encode(), ctypes.byref(load_ms), ctypes.byref(err))
            if not eng:
                msg = err.value.decode("utf-8", "replace") if err.value else "unknown error"
                if err.value:
                    lib.paratype_core_free_string(err)
                print(f"- {m.name:36s} LOAD FAILED: {msg}")
                continue

            backend = lib.paratype_core_engine_backend(eng).decode("utf-8", "replace")
            rss_after = read_rss_mib()
            lang = resolve_lang(m.name, args.lang)

            prompts = [("", b"")]
            if backend == "whisper" and not args.no_prompt:
                prompts.append(("+prompt", hotwords))

            for p_tag, p_bytes in prompts:
                res = lib.paratype_core_transcribe_pcm_nbest_prompt_json(
                    eng,
                    c_pcm,
                    len(samples),
                    sr,
                    6,
                    3,
                    lang,
                    p_bytes if p_bytes else None,
                )
                if res.code != 0:
                    emsg = res.error.decode("utf-8", "replace") if res.error else "err"
                    print(f"- {m.name:36s} {backend:8s} {p_tag:7s} FAIL: {emsg}")
                    lib.paratype_core_free_result(ctypes.byref(res))
                    continue
                payload = json.loads(res.text.decode("utf-8", "replace"))
                hyps = [h["text"].strip() for h in payload.get("hypotheses", []) if h.get("text")]
                top = hyps[0] if hyps else ""
                rtf = res.transcribe_ms / max(audio_ms, 1.0)
                wer_str = f" wer={word_error_rate(ref, top)*100:.1f}%" if ref else ""
                lang_tag = lang.decode("ascii") if lang else "auto"
                print(
                    f"- {m.name:36s} {backend:8s} [{lang_tag:4s}] {p_tag:7s} "
                    f"load={load_ms.value:6.1f}ms drss={max(0.0, rss_after-rss_before):5.0f}MiB "
                    f"stt={res.transcribe_ms:6.1f}ms rtf={rtf:.3f}x{wer_str} hyps={hyps!r}"
                )
                lib.paratype_core_free_result(ctypes.byref(res))

            lib.paratype_core_close(eng)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
