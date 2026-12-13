#!/usr/bin/env python3
"""Real-speech FLEURS DA+EN ASR and End-to-End (ASR + Flow LLM) benchmark harness."""

import argparse
import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import wave
from pathlib import Path


# Reuse normalization, prompt routing, guardrails, WER/CER from bench-flow-v2.py cleanly.
_FLOW_MOD_PATH = Path(__file__).resolve().parent / "bench-flow-v2.py"
_SPEC = importlib.util.spec_from_file_location("bench_flow_v2", _FLOW_MOD_PATH)
_BF = importlib.util.module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(_BF)


class ParatypeResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("error", ctypes.c_char_p),
        ("transcribe_ms", ctypes.c_double),
        ("code", ctypes.c_int),
    ]


class FlowTurn(ctypes.Structure):
    _fields_ = [("user", ctypes.c_char_p), ("assistant", ctypes.c_char_p)]


def download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")
    subprocess.run(["curl", "-fL", "-C", "-", url, "-o", str(tmp)], check=True)
    tmp.replace(dest)


def ensure_fleurs_split(corpus_dir: Path, fleurs_lang: str, n_clips: int) -> list[dict]:
    lang_dir = corpus_dir / fleurs_lang
    manifest = lang_dir / f"manifest_{n_clips}.json"
    if manifest.exists():
        return json.loads(manifest.read_text(encoding="utf-8"))

    tsv_path = lang_dir / "dev.tsv"
    tar_path = lang_dir / "dev.tar.gz"
    base_url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{fleurs_lang}"
    download_if_missing(f"{base_url}/dev.tsv", tsv_path)
    download_if_missing(f"{base_url}/audio/dev.tar.gz", tar_path)

    selected: list[dict] = []
    seen_sids: set[str] = set()
    for line in tsv_path.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) < 3:
            continue
        sid, fname, raw_gold = cols[0].strip(), cols[1].strip(), cols[2].strip()
        if not fname.endswith(".wav") or sid in seen_sids or not raw_gold:
            continue
        seen_sids.add(sid)
        selected.append({"sid": sid, "file": fname, "gold": raw_gold, "lang": fleurs_lang[:2]})
        if len(selected) >= n_clips:
            break

    wav_dir = lang_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    need = {item["file"] for item in selected if not (wav_dir / item["file"]).exists()}
    if need:
        print(f"Extracting {len(need)} wav files from {tar_path.name}...")
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                base = Path(member.name).name
                if base in need and member.isfile():
                    src = tf.extractfile(member)
                    if src is not None:
                        (wav_dir / base).write_bytes(src.read())
                        need.discard(base)
                if not need:
                    break

    for item in selected:
        item["wav_path"] = str(wav_dir / item["file"])
    manifest.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")
    return selected


def load_wav_f32(path: str) -> tuple[list[float], int, float]:
    import struct
    raw = Path(path).read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Invalid WAV file: {path}")
    off = 12
    fmt_tag, ch, sr, bits = 1, 1, 16000, 16
    pcm_bytes = b""
    while off + 8 <= len(raw):
        cid = raw[off : off + 4]
        csz = struct.unpack_from("<I", raw, off + 4)[0]
        body = raw[off + 8 : off + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", body, 0)
        elif cid == b"data":
            pcm_bytes = body
            break
        off += 8 + csz + (csz & 1)
    if not pcm_bytes:
        raise ValueError(f"Missing data chunk in {path}")
    if fmt_tag == 3 and bits == 32:
        n = len(pcm_bytes) // 4
        vals = struct.unpack(f"<{n}f", pcm_bytes[: n * 4])
    elif fmt_tag == 1 and bits == 16:
        n = len(pcm_bytes) // 2
        vals = tuple(v / 32768.0 for v in struct.unpack(f"<{n}h", pcm_bytes[: n * 2]))
    else:
        raise ValueError(f"Unsupported WAV format fmt={fmt_tag} bits={bits} in {path}")
    if ch == 1:
        samples = list(vals)
    else:
        samples = [sum(vals[i : i + ch]) / float(ch) for i in range(0, len(vals), ch)]
    return samples, sr, len(samples) / float(sr)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr", required=True, help="Path to ASR model (.bin or .gguf)")
    parser.add_argument("--flow", help="Optional path to Flow GGUF model (omit for ASR-only)")
    parser.add_argument("--lang", default="auto", help="ASR language override ('auto', 'da', 'en')")
    parser.add_argument("--n-per-lang", type=int, default=20)
    parser.add_argument("--corpus-dir", default=str(Path.home() / ".cache/paratype/bench-corpus"))
    parser.add_argument("--beam-size", type=int, default=None)
    parser.add_argument("--temp-inc", type=float, default=None)
    parser.add_argument("--nbest", type=int, default=1, help="ASR N-best hypotheses fed to Flow (1 or 3)")
    parser.add_argument("--dynamic-cap", action="store_true")
    parser.add_argument("--fast-path-max-words", type=int, default=0)
    parser.add_argument("--only-lang", choices=["da", "en", "both"], default="both")
    parser.add_argument("--json-out", help="Write JSON summary")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.beam_size is not None:
        os.environ["PARATYPE_WHISPER_BEAM_SIZE"] = str(args.beam_size)
    if args.temp_inc is not None:
        os.environ["PARATYPE_WHISPER_TEMP_INC"] = str(args.temp_inc)

    repo_root = Path(__file__).resolve().parent.parent
    lib_path = repo_root / "core/build/libparatype_core.so"
    if not lib_path.exists():
        print(f"Missing {lib_path}", file=sys.stderr)
        return 2

    corpus_dir = Path(args.corpus_dir)
    clips: list[dict] = []
    if args.only_lang in ("da", "both"):
        clips.extend(ensure_fleurs_split(corpus_dir, "da_dk", args.n_per_lang))
    if args.only_lang in ("en", "both"):
        clips.extend(ensure_fleurs_split(corpus_dir, "en_us", args.n_per_lang))

    lib = ctypes.CDLL(str(lib_path))
    lib.paratype_core_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_char_p)]
    lib.paratype_core_open.restype = ctypes.c_void_p
    lib.paratype_core_close.argtypes = [ctypes.c_void_p]
    lib.paratype_core_engine_backend.argtypes = [ctypes.c_void_p]
    lib.paratype_core_engine_backend.restype = ctypes.c_char_p
    lib.paratype_core_free_result.argtypes = [ctypes.POINTER(ParatypeResult)]
    lib.paratype_core_transcribe_pcm_prompt.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p
    ]
    lib.paratype_core_transcribe_pcm_prompt.restype = ParatypeResult
    lib.paratype_core_transcribe_pcm_nbest_prompt_json.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p
    ]
    lib.paratype_core_transcribe_pcm_nbest_prompt_json.restype = ParatypeResult

    if args.flow:
        lib.bonsai_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
        lib.bonsai_load.restype = ctypes.c_void_p
        lib.bonsai_free.argtypes = [ctypes.c_void_p]
        lib.bonsai_free_string.argtypes = [ctypes.c_void_p]
        lib.bonsai_warmup.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(FlowTurn),
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.bonsai_warmup.restype = ctypes.c_int
        lib.bonsai_generate_chat_fewshot.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(FlowTurn), ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int, ctypes.c_float, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_char_p),
        ]
        lib.bonsai_generate_chat_fewshot.restype = ctypes.c_void_p

    vram0 = _BF.query_gpu_vram_mib()
    asr_load_ms = ctypes.c_double()
    err = ctypes.c_char_p()
    eng = lib.paratype_core_open(args.asr.encode(), ctypes.byref(asr_load_ms), ctypes.byref(err))
    if not eng:
        print(f"Failed to open ASR {args.asr}: {err.value}", file=sys.stderr)
        return 1
    backend_name = lib.paratype_core_engine_backend(eng).decode()

    flow_ctx = None
    flow_load_ms = 0.0
    if args.flow:
        tf0 = time.monotonic()
        flow_ctx = lib.bonsai_load(args.flow.encode(), ctypes.byref(err))
        flow_load_ms = (time.monotonic() - tf0) * 1000.0
        if not flow_ctx:
            print(f"Failed to open Flow {args.flow}: {err.value}", file=sys.stderr)
            lib.paratype_core_close(eng)
            return 1
        for hyps_warm in ([], ["Øh altså"]):
            sp, ex = _BF.prompt_pack("clean", ["en", "da"], hyps_warm)
            arr = (FlowTurn * len(ex))()
            for i, (u, a) in enumerate(ex):
                arr[i].user = u.encode()
                arr[i].assistant = a.encode()
            lib.bonsai_warmup(flow_ctx, sp.encode(), arr, len(ex), ctypes.byref(err))

    # Warm ASR on first clip once to exclude shader/buffer JIT cold outlier from steady-state telemetry.
    if clips:
        ws, wsr, _ = load_wav_f32(clips[0]["wav_path"])
        wbuf = (ctypes.c_float * len(ws))(*ws)
        lang_arg = None if args.lang == "auto" else args.lang.encode()
        wres = lib.paratype_core_transcribe_pcm_prompt(eng, wbuf, len(ws), wsr, lang_arg, None)
        lib.paratype_core_free_result(ctypes.byref(wres))

    vram_peak = _BF.query_gpu_vram_mib()

    stats = {
        k: {
            "clips": 0, "audio_s": 0.0,
            "raw_wer_err": 0, "raw_wer_ref": 0, "raw_cer_err": 0, "raw_cer_ref": 0,
            "post_wer_err": 0, "post_wer_ref": 0, "post_cer_err": 0, "post_cer_ref": 0,
            "asr_ms": [], "flow_ms": [], "e2e_ms": [], "rejects": 0,
        }
        for k in ("da", "en", "all")
    }

    lang_c = None if args.lang == "auto" else args.lang.encode()
    beam_for_nbest = args.beam_size if args.beam_size is not None else 5

    for idx, clip in enumerate(clips, 1):
        pcm, sr, dur = load_wav_f32(clip["wav_path"])
        cbuf = (ctypes.c_float * len(pcm))(*pcm)

        if args.nbest > 1 and flow_ctx is not None:
            res = lib.paratype_core_transcribe_pcm_nbest_prompt_json(
                eng, cbuf, len(pcm), sr, max(beam_for_nbest, args.nbest), args.nbest, lang_c, None
            )
            payload = res.text.decode("utf-8", "replace") if res.text else "{}"
            asr_ms = res.transcribe_ms
            lib.paratype_core_free_result(ctypes.byref(res))
            try:
                parsed = json.loads(payload)
                hyps = [h["text"].strip() for h in parsed.get("hypotheses", []) if h.get("text", "").strip()]
            except Exception:
                hyps = []
            raw_text = hyps[0] if hyps else ""
        else:
            res = lib.paratype_core_transcribe_pcm_prompt(eng, cbuf, len(pcm), sr, lang_c, None)
            raw_text = (res.text.decode("utf-8", "replace") if res.text else "").strip()
            asr_ms = res.transcribe_ms
            lib.paratype_core_free_result(ctypes.byref(res))
            hyps = [raw_text] if raw_text else []

        final_text = raw_text
        flow_ms = 0.0
        g_reason = "off"
        if flow_ctx is not None and hyps:
            raw_w = raw_text.split()
            fillers = {"um", "uh", "er", "ah", "eh", "øh", "øhm", "altså", "liksom", "like", "yeah"}
            if (
                args.fast_path_max_words > 0
                and len(hyps) <= 1
                and len(raw_w) <= args.fast_path_max_words
                and not any(w.strip(".,!?").lower() in fillers for w in raw_w)
            ):
                g_reason = "fast_path"
            else:
                sp, ex = _BF.prompt_pack("clean", ["en", "da"], hyps)
                if len(hyps) <= 1:
                    up = f"<asr>{hyps[0]}</asr>"
                else:
                    up = "<asr>\n" + "\n".join(f"{i+1}) {h}" for i, h in enumerate(hyps)) + "\n</asr>"
                max_tok = min(256, max(24, len(raw_w) * 3 + 24)) if args.dynamic_cap else 192
                arr = (FlowTurn * len(ex))()
                for i, (u, a) in enumerate(ex):
                    arr[i].user = u.encode()
                    arr[i].assistant = a.encode()
                pre = ctypes.c_double(); dec = ctypes.c_double(); ntok = ctypes.c_int(); cerr = ctypes.c_char_p()
                ptr = lib.bonsai_generate_chat_fewshot(
                    flow_ctx, sp.encode(), arr, len(ex), up.encode(),
                    max_tok, 0.0, ctypes.byref(pre), ctypes.byref(dec), ctypes.byref(ntok), ctypes.byref(cerr),
                )
                raw_llm = ctypes.string_at(ptr).decode("utf-8", "replace").strip() if ptr else ""
                if ptr:
                    lib.bonsai_free_string(ptr)
                flow_ms = pre.value + dec.value
                final_text, g_reason = _BF.guardrail_verify(hyps, raw_llm)
                if g_reason != "accept":
                    stats[clip["lang"]]["rejects"] += 1
                    stats["all"]["rejects"] += 1

        gold = clip["gold"]
        rw = _BF.norm_words(gold)
        hw_raw = _BF.norm_words(raw_text)
        hw_post = _BF.norm_words(final_text)

        rw_err = _BF.levenshtein_dp(rw, hw_raw)
        pw_err = _BF.levenshtein_dp(rw, hw_post)
        rc_err = _BF.levenshtein_dp(list(gold), list(raw_text))
        pc_err = _BF.levenshtein_dp(list(gold), list(final_text))

        for key in (clip["lang"], "all"):
            s = stats[key]
            s["clips"] += 1
            s["audio_s"] += dur
            s["raw_wer_err"] += rw_err
            s["raw_wer_ref"] += max(1, len(rw))
            s["raw_cer_err"] += rc_err
            s["raw_cer_ref"] += max(1, len(gold))
            s["post_wer_err"] += pw_err
            s["post_wer_ref"] += max(1, len(rw))
            s["post_cer_err"] += pc_err
            s["post_cer_ref"] += max(1, len(gold))
            s["asr_ms"].append(asr_ms)
            s["flow_ms"].append(flow_ms)
            s["e2e_ms"].append(asr_ms + flow_ms)

        if not args.quiet:
            print(
                f"[{idx:02d}/{len(clips)} {clip['lang']}] dur={dur:.1f}s asr={asr_ms:.0f}ms "
                f"flow={flow_ms:.0f}ms({g_reason}) raw_wer={100*rw_err/max(1,len(rw)):.0f}% "
                f"post_wer={100*pw_err/max(1,len(rw)):.0f}%"
            )

    vp = _BF.query_gpu_vram_mib()
    if vp is not None:
        vram_peak = max(vram_peak or 0, vp)
    vram_delta = (vram_peak - vram0) if (vram0 is not None and vram_peak is not None) else None

    if flow_ctx:
        lib.bonsai_free(flow_ctx)
    lib.paratype_core_close(eng)

    def summarize(k: str) -> dict:
        s = stats[k]
        if s["clips"] == 0:
            return {}
        raw_wer = 100.0 * s["raw_wer_err"] / max(1, s["raw_wer_ref"])
        post_wer = 100.0 * s["post_wer_err"] / max(1, s["post_wer_ref"])
        raw_cer = 100.0 * s["raw_cer_err"] / max(1, s["raw_cer_ref"])
        post_cer = 100.0 * s["post_cer_err"] / max(1, s["post_cer_ref"])
        tot_asr_s = sum(s["asr_ms"]) / 1000.0
        return {
            "clips": s["clips"],
            "raw_wer_pct": round(raw_wer, 2),
            "post_wer_pct": round(post_wer, 2),
            "delta_wer_pct": round(post_wer - raw_wer, 2),
            "raw_cer_pct": round(raw_cer, 2),
            "post_cer_pct": round(post_cer, 2),
            "delta_cer_pct": round(post_cer - raw_cer, 2),
            "asr_p50_ms": round(_BF.pct_percentile(s["asr_ms"], 50), 1),
            "asr_p95_ms": round(_BF.pct_percentile(s["asr_ms"], 95), 1),
            "rtf": round(tot_asr_s / max(0.01, s["audio_s"]), 4),
            "flow_p50_ms": round(_BF.pct_percentile(s["flow_ms"], 50), 1),
            "e2e_p50_ms": round(_BF.pct_percentile(s["e2e_ms"], 50), 1),
            "e2e_p95_ms": round(_BF.pct_percentile(s["e2e_ms"], 95), 1),
            "rejects": s["rejects"],
        }

    out_obj = {
        "asr": Path(args.asr).name,
        "backend": backend_name,
        "lang_override": args.lang,
        "beam_size": args.beam_size,
        "temp_inc": args.temp_inc,
        "nbest": args.nbest,
        "flow": Path(args.flow).name if args.flow else None,
        "dynamic_cap": args.dynamic_cap,
        "fast_path_max_words": args.fast_path_max_words,
        "asr_load_ms": round(asr_load_ms.value, 1),
        "flow_load_ms": round(flow_load_ms, 1),
        "vram_delta_mib": vram_delta,
        "da": summarize("da"),
        "en": summarize("en"),
        "all": summarize("all"),
    }
    a = out_obj["all"]
    d = out_obj.get("da") or {}
    e = out_obj.get("en") or {}
    print(
        f"E2E Summary ({out_obj['asr']} beam={args.beam_size} ti={args.temp_inc} "
        f"flow={out_obj['flow']} nbest={args.nbest}): "
        f"ALL raw_wer={a.get('raw_wer_pct')}% post_wer={a.get('post_wer_pct')}% (Δ={a.get('delta_wer_pct')}%), "
        f"DA={d.get('raw_wer_pct')}%->{d.get('post_wer_pct')}%, "
        f"EN={e.get('raw_wer_pct')}%->{e.get('post_wer_pct')}%, "
        f"CER={a.get('raw_cer_pct')}%->{a.get('post_cer_pct')}%, "
        f"asr_p50={a.get('asr_p50_ms')}ms (p95={a.get('asr_p95_ms')}ms rtf={a.get('rtf')}x), "
        f"e2e_p50={a.get('e2e_p50_ms')}ms (p95={a.get('e2e_p95_ms')}ms), vram+={vram_delta}MiB, rejects={a.get('rejects')}"
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out_obj, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
