#!/usr/bin/env python3
"""Benchmark TinyASR on Paratype clip lists (a benchmark tool only; the app does not change).

Reads a JSONL clip list (one {"wav": path, "text": reference, "lang": "da"|"en"} object
per line; blank lines are ignored and relative wav paths resolve against the list's
directory), transcribes every clip through the TinyASR C API and prints exactly one JSON
object on stdout with WER, repetition-loop counts, language-detection accuracy and speed
statistics. --hyps PATH additionally writes one JSON line per clip; transcripts go nowhere
else (never to stdout or stderr).

The shared library is expected at <root>/src-repo/target/release/libtinyasr.so and the
models at <root>/models/ (<pack>.tzf, silero_vad.onnx, tinylid.bin, all uncompressed),
where <root> is --root (default: $XDG_CACHE_HOME or ~/.cache, plus /paratype/tinyasr).
Build the library in a checkout of the TinyASR repo with:

    cargo rustc --release --features c-api --crate-type cdylib

To use another English pack, pass --en-pack NAME (for Danish, --da-pack NAME); the other
settings are --mode file|stream, --beam, --threads, --lang given|detect, --jobs, --limit.

TinyASR is by Telegram Messenger / dkaraush, Apache-2.0 licence:
https://github.com/dkaraush/tinyasr
Word scoring and repetition-loop detection are imported from
scripts/eval_personal_clips.py (Paratype, MIT).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import math
import multiprocessing
import os
import struct
import subprocess
import sys
import time
from array import array
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_personal_clips import collapse_loop, word_errors

LANGS = ("da", "en")
SAMPLE_RATE = 16000
STREAM_CHUNK = 1600  # 100 ms of 16 kHz audio per stream-mode push
ERR_LEN = 512
HYPS_FIELDS = (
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
)

_ClockFn = ctypes.CFUNCTYPE(ctypes.c_double)


def _zero_clock() -> float:
    return 0.0


# Stream mode passes this clock instead of NULL: with NULL the library uses the wall
# clock and the transcribed text depends on machine load. A constant 0.0 clock means the
# results describe a device that always keeps up. Kept at module level so the callback
# stays alive for every session.
_CLOCK = _ClockFn(_zero_clock)


# --- audio --------------------------------------------------------------------


def load_audio(path: str | Path) -> array:
    """Read a WAV file as mono 16 kHz float samples (array.array('f'))."""
    wav_path = Path(path)
    try:
        data = wav_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"{wav_path}: cannot read file: {exc}") from exc
    samples, rate = _parse_wav(data, wav_path)
    if rate != SAMPLE_RATE:
        samples = _ffmpeg_to_f32(wav_path)
    if len(samples) == 0:
        raise ValueError(f"{wav_path}: empty audio (0 samples)")
    return samples


def _parse_wav(data: bytes, path: Path) -> tuple[array, int]:
    """Parse RIFF/WAVE directly (Python's wave module rejects float WAVs)."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")
    fmt: tuple[int, int, int, int] | None = None
    pcm: bytes | None = None
    pos = 12
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        size = struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if chunk_id == b"fmt ":
            if size < 16 or body + 16 > len(data):
                raise ValueError(f"{path}: truncated fmt chunk")
            audio_format, channels, rate, _byte_rate, _align, bits = struct.unpack_from(
                "<HHIIHH", data, body
            )
            if audio_format == 0xFFFE:  # WAVE_FORMAT_EXTENSIBLE: go by the subformat
                if size < 40 or body + 40 > len(data):
                    raise ValueError(f"{path}: truncated WAVE_FORMAT_EXTENSIBLE fmt chunk")
                audio_format = struct.unpack_from("<H", data, body + 24)[0]
            fmt = (audio_format, channels, rate, bits)
        elif chunk_id == b"data":
            if body + size > len(data):  # a cut-off file would only look like bad recognition
                raise ValueError(f"{path}: truncated data chunk")
            pcm = data[body : body + size]
        pos = body + size + (size & 1)  # unknown chunks are skipped; odd sizes are padded
        if fmt is not None and pcm is not None:
            break
    if fmt is None:
        raise ValueError(f"{path}: no fmt chunk")
    if pcm is None:
        raise ValueError(f"{path}: no data chunk")
    audio_format, channels, rate, bits = fmt
    if channels < 1 or rate <= 0:
        raise ValueError(f"{path}: invalid fmt chunk (channels={channels}, rate={rate})")
    if audio_format == 1 and bits == 16:
        raw = array("h")
        raw.frombytes(pcm[: len(pcm) // 2 * 2])
        if sys.byteorder == "big":
            raw.byteswap()
        samples = array("f", (value / 32768.0 for value in raw))
    elif audio_format == 3 and bits == 32:
        samples = array("f")
        samples.frombytes(pcm[: len(pcm) // 4 * 4])
        if sys.byteorder == "big":
            samples.byteswap()
    else:
        raise ValueError(
            f"{path}: unsupported WAV format {audio_format} with {bits} bits "
            "(need 16-bit PCM or 32-bit float)"
        )
    if channels > 1:
        mono = array("f")
        usable = len(samples) - len(samples) % channels
        for i in range(0, usable, channels):
            mono.append(sum(samples[i : i + channels]) / channels)
        samples = mono
    return samples, rate


def _ffmpeg_to_f32(path: Path) -> array:
    """Resample to mono 16 kHz float32 through ffmpeg (argument list, no shell)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True)
    except OSError as exc:
        raise ValueError(f"{path}: cannot run ffmpeg for resampling: {exc}") from exc
    if proc.returncode != 0:
        lines = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        detail = lines[-1] if lines else f"exit status {proc.returncode}"
        raise ValueError(f"{path}: ffmpeg failed: {detail}")
    raw = proc.stdout
    samples = array("f")
    samples.frombytes(raw[: len(raw) // 4 * 4])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


# --- words, events, percentiles -------------------------------------------------


def join_words(words: list[dict]) -> str:
    """Join word dicts into text; a word with "join": true gets no space before it."""
    parts: list[str] = []
    for index, word in enumerate(words):
        if index and not word.get("join"):
            parts.append(" ")
        parts.append(word.get("text", ""))
    return "".join(parts)


def apply_events(committed: list[dict], events: list[dict]) -> list[dict]:
    """Apply stream events: commit appends, replace swaps all committed words.

    partial and eou events do not change the final text. Returns a new list.
    """
    out = list(committed)
    for event in events:
        kind = event.get("type")
        if kind == "commit":
            out.extend(event.get("words", []))
        elif kind == "replace":
            out = list(event.get("words", []))
    return out


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100); 0.0 for an empty sequence."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered) / 100.0))
    rank = min(rank, len(ordered))
    return float(ordered[rank - 1])


# --- clip list ------------------------------------------------------------------


def load_clips(path: str | Path) -> list[dict]:
    """Load a JSONL clip list; raises ValueError naming the line on malformed lines."""
    list_path = Path(path)
    raw_text = list_path.read_text(encoding="utf-8-sig")
    base = list_path.resolve().parent
    clips: list[dict] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{list_path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{list_path}:{line_no}: expected a JSON object per line")  # noqa: TRY004
        wav = obj.get("wav")
        if not isinstance(wav, str) or not wav:
            raise ValueError(f"{list_path}:{line_no}: missing or invalid \"wav\"")
        text = obj.get("text")
        if not isinstance(text, str):
            raise ValueError(f"{list_path}:{line_no}: missing or invalid \"text\"")  # noqa: TRY004
        lang = obj.get("lang")
        if lang is not None and lang not in LANGS:
            raise ValueError(
                f"{list_path}:{line_no}: invalid lang {lang!r} (expected \"da\" or \"en\")"
            )
        wav_path = Path(wav)
        if not wav_path.is_absolute():
            wav_path = base / wav_path
        clips.append(
            {
                "wav": os.path.normpath(str(wav_path)),
                "text": text,
                "lang": lang,
                "line": line_no,
            }
        )
    return clips


# --- C API ----------------------------------------------------------------------


def _load_library(lib_path: str) -> ctypes.CDLL:
    """Load libtinyasr.so; set argtypes and restype for every function used."""
    lib = ctypes.CDLL(lib_path)
    lib.tinyasr_load_file.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_load_file.restype = ctypes.c_void_p
    lib.tinyasr_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_free.restype = None
    lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_set_threads.restype = None
    lib.tinyasr_file_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_file_new.restype = ctypes.c_void_p
    lib.tinyasr_file_push.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.tinyasr_file_push.restype = None
    lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_finish.restype = None
    lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_next.restype = ctypes.c_char_p
    lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_free.restype = None
    lib.tinyasr_session_new.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        _ClockFn,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tinyasr_session_new.restype = ctypes.c_void_p
    lib.tinyasr_session_push.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.tinyasr_session_push.restype = ctypes.c_char_p
    lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
    lib.tinyasr_session_finish.restype = ctypes.c_char_p
    lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_session_free.restype = None
    lib.tinylid_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.tinylid_load.restype = ctypes.c_void_p
    lib.tinylid_free.argtypes = [ctypes.c_void_p]
    lib.tinylid_free.restype = None
    lib.tinylid_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinylid_set_threads.restype = None
    lib.tinylid_set_vad.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.tinylid_set_vad.restype = ctypes.c_int32
    lib.tinylid_detect.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.tinylid_detect.restype = ctypes.c_int32
    return lib


def _peak_rss_mib() -> float:
    """VmHWM of this process from /proc/self/status, in MiB (0.0 when unavailable)."""
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return 0.0
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            try:
                return int(parts[1]) / 1024.0
            except (IndexError, ValueError):
                return 0.0
    return 0.0


def _parse_json_array(raw: bytes, what: str) -> list:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"bad JSON from {what}: {exc}") from exc
    if not isinstance(value, list):
        raise ValueError(f"bad JSON from {what}: expected an array")  # noqa: TRY004
    return value


def _file_words(lib: ctypes.CDLL, model: int, lang: str, samples: array, beam: int) -> list[dict]:
    """File mode: push the whole clip once, finish, drain file_next until NULL."""
    err = ctypes.create_string_buffer(ERR_LEN)
    handle = lib.tinyasr_file_new(model, lang.encode("utf-8"), beam, err, ERR_LEN)
    if not handle:
        reason = err.value.decode("utf-8", "replace")
        raise ValueError(f"tinyasr_file_new failed: {reason or 'unknown reason'}")
    try:
        count = len(samples)
        pcm = (ctypes.c_float * count).from_buffer(samples)
        lib.tinyasr_file_push(handle, pcm, count)
        lib.tinyasr_file_finish(handle)
        words: list[dict] = []
        while True:
            raw = lib.tinyasr_file_next(handle)
            if raw is None:
                break
            words.extend(_parse_json_array(raw, "tinyasr_file_next"))
        return words
    finally:
        lib.tinyasr_file_free(handle)


def _stream_words(lib: ctypes.CDLL, model: int, lang: str, samples: array, beam: int) -> list[dict]:
    """Stream mode: push 100 ms pieces as fast as possible, then finish."""
    err = ctypes.create_string_buffer(ERR_LEN)
    handle = lib.tinyasr_session_new(model, lang.encode("utf-8"), _CLOCK, beam, 0, err, ERR_LEN)
    if not handle:
        reason = err.value.decode("utf-8", "replace")
        raise ValueError(f"tinyasr_session_new failed: {reason or 'unknown reason'}")
    try:
        committed: list[dict] = []
        for offset in range(0, len(samples), STREAM_CHUNK):
            piece = samples[offset : offset + STREAM_CHUNK]
            count = len(piece)
            pcm = (ctypes.c_float * count).from_buffer(piece)
            raw = lib.tinyasr_session_push(handle, pcm, count)
            if raw is not None:
                committed = apply_events(committed, _parse_json_array(raw, "tinyasr_session_push"))
        raw = lib.tinyasr_session_finish(handle)
        if raw is not None:
            committed = apply_events(committed, _parse_json_array(raw, "tinyasr_session_finish"))
        return committed
    finally:
        lib.tinyasr_session_free(handle)


def _transcribe_clip(lib: ctypes.CDLL, models: dict, lid, clip: dict, task: dict, row: dict) -> None:
    samples = load_audio(clip["wav"])
    count = len(samples)
    row["audio_s"] = count / SAMPLE_RATE

    used_lang = clip["lang"]
    if task["lang_mode"] == "detect":
        pcm = (ctypes.c_float * count).from_buffer(samples)
        lang_out = ctypes.create_string_buffer(32)
        prob = ctypes.c_float()
        started = time.perf_counter()
        rc = lib.tinylid_detect(lid, pcm, count, b"da,en", lang_out, 32, ctypes.byref(prob))
        row["detect_ms"] = (time.perf_counter() - started) * 1000.0
        if rc == 1:
            code = lang_out.value.decode("utf-8", "replace")
            row["detected"] = code
            row["detect_p"] = prob.value
            used_lang = code
        elif rc == 0:
            row["detected"] = ""
            row["no_speech"] = True
            used_lang = "en"
        else:
            raise ValueError(f"tinylid_detect failed (returned {rc})")
    row["used_lang"] = used_lang
    model = models.get(used_lang)
    if model is None:
        raise ValueError(f"no pack loaded for language {used_lang!r}")

    started = time.perf_counter()
    if task["mode"] == "file":
        words = _file_words(lib, model, used_lang, samples, task["beam"])
    else:
        words = _stream_words(lib, model, used_lang, samples, task["beam"])
    row["stt_ms"] = (time.perf_counter() - started) * 1000.0

    heard = join_words(words)
    collapsed = collapse_loop(heard)
    if collapsed is not None:
        row["loop"] = True
        heard = collapsed
    row["heard"] = heard
    errors, ref_words = word_errors(clip["text"], heard)
    row["errors"] = errors
    row["words"] = ref_words


def _process_clip(lib: ctypes.CDLL, models: dict, lid, clip: dict, task: dict) -> dict:
    row = {
        "wav": clip["wav"],
        "lang": clip["lang"],
        "used_lang": None,
        "detect_p": None,
        "text": clip["text"],
        "heard": None,
        "errors": 0,
        "words": 0,
        "loop": False,
        "audio_s": 0.0,
        "stt_ms": None,
        "detect_ms": None,
        "error": None,
        "no_speech": False,
        "detected": None,
    }
    try:
        _transcribe_clip(lib, models, lid, clip, task, row)
    except Exception as exc:  # noqa: BLE001  # any problem with one clip fails that clip only
        row["error"] = str(exc) or repr(exc)
    return row


def _run_chunk(task: dict) -> dict:
    """Worker entry point (spawn context): load models, transcribe the chunk's clips.

    Returns {"rows": [[index, row], ...], "load_ms": float, "peak_rss_mib": float}, or
    {"load_error": reason} when the library or a model fails to load (as data, so the
    parent can print the library's reason and exit 2).
    """
    lib = None
    models: dict[str, int] = {}
    lid = None
    try:
        try:
            lib = _load_library(task["lib_path"])
            started = time.perf_counter()
            for lang, pack_path in task["packs"].items():
                err = ctypes.create_string_buffer(ERR_LEN)
                handle = lib.tinyasr_load_file(
                    pack_path.encode("utf-8"), task["vad_path"].encode("utf-8"), err, ERR_LEN
                )
                if not handle:
                    reason = err.value.decode("utf-8", "replace")
                    return {"load_error": reason or f"tinyasr_load_file failed for {pack_path}"}
                models[lang] = handle
                lib.tinyasr_set_threads(handle, task["threads"])
            if task["lang_mode"] == "detect":
                lid_bytes = Path(task["lid_path"]).read_bytes()
                lid = lib.tinylid_load(lid_bytes, len(lid_bytes))
                if not lid:
                    return {"load_error": f"tinylid_load failed for {task['lid_path']}"}
                vad_bytes = Path(task["vad_path"]).read_bytes()
                if lib.tinylid_set_vad(lid, vad_bytes, len(vad_bytes)) != 0:
                    return {"load_error": f"tinylid_set_vad failed for {task['vad_path']}"}
                lib.tinylid_set_threads(lid, task["threads"])
            load_ms = (time.perf_counter() - started) * 1000.0
        except Exception as exc:  # noqa: BLE001  # load failure is returned as data, not raised
            return {"load_error": str(exc) or repr(exc)}
        rows = [[index, _process_clip(lib, models, lid, clip, task)] for index, clip in task["clips"]]
        return {"rows": rows, "load_ms": load_ms, "peak_rss_mib": _peak_rss_mib()}
    finally:
        if lib is not None:
            if lid:
                lib.tinylid_free(lid)
            for handle in models.values():
                lib.tinyasr_free(handle)


# --- summary --------------------------------------------------------------------


def summarise(rows: list[dict], settings: dict) -> dict:
    """Build the stdout JSON object from per-clip rows and the run settings."""
    ok = [row for row in rows if row.get("error") is None]

    def wer_group(selected: list[dict]) -> dict:
        errors = sum(row.get("errors", 0) for row in selected)
        words = sum(row.get("words", 0) for row in selected)
        if not selected:
            return {"errors": 0, "words": 0, "wer": None}
        return {"errors": errors, "words": words, "wer": 100.0 * errors / max(words, 1)}

    wer = {
        "all": wer_group(ok),
        "da": wer_group([row for row in ok if row.get("lang") == "da"]),
        "en": wer_group([row for row in ok if row.get("lang") == "en"]),
    }

    if settings.get("lang_mode") == "detect":
        detect_accuracy = {}
        for lang in LANGS:
            considered = [
                row
                for row in rows
                if row.get("lang") == lang and row.get("detected") is not None
            ]
            right = sum(1 for row in considered if row.get("detected") == lang)
            detect_accuracy[lang] = {"right": right, "clips": len(considered)}
    else:
        detect_accuracy = None

    def timing(key: str) -> dict:
        values = [row[key] for row in ok if row.get(key) is not None]
        return {
            "total": float(sum(values)),
            "median": percentile(values, 50),
            "p95": percentile(values, 95),
        }

    return {
        "model": "tinyasr",
        "packs": settings["packs"],
        "mode": settings["mode"],
        "beam": settings["beam"],
        "threads": settings["threads"],
        "jobs": settings["jobs"],
        "lang_mode": settings["lang_mode"],
        "clips": len(rows),
        "failed": len(rows) - len(ok),
        "loops": sum(1 for row in ok if row.get("loop")),
        "no_speech": sum(1 for row in rows if row.get("no_speech")),
        "wer": wer,
        "detect_accuracy": detect_accuracy,
        "audio_s": float(sum(row.get("audio_s", 0.0) for row in ok)),
        "load_ms": settings["load_ms"],
        "stt_ms": timing("stt_ms"),
        "detect_ms": timing("detect_ms") if settings.get("lang_mode") == "detect" else None,
        "peak_rss_mib": settings["peak_rss_mib"],
    }


# --- CLI ------------------------------------------------------------------------


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"error: {message}\n")


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected an integer >= 1, got {text!r}")
    return value


def default_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "paratype" / "tinyasr"


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "clips",
        type=Path,
        metavar="CLIPS.jsonl",
        help='JSONL clip list: {"wav", "text", "lang"} per line',
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root(),
        metavar="DIR",
        help="TinyASR root with src-repo/ and models/ (default: %(default)s)",
    )
    parser.add_argument(
        "--da-pack",
        default="nl-sv-no-da-is-af",
        metavar="NAME",
        help="Danish model pack under <root>/models (default: %(default)s)",
    )
    parser.add_argument(
        "--en-pack",
        default="en-ru-uk",
        metavar="NAME",
        help="English model pack under <root>/models (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=("file", "stream"),
        default="file",
        help="transcription mode (default: %(default)s)",
    )
    parser.add_argument(
        "--beam", type=_positive_int, default=4, metavar="N", help="beam width (default: %(default)s)"
    )
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=1,
        metavar="N",
        help="threads per model (default: %(default)s)",
    )
    parser.add_argument(
        "--lang",
        choices=("given", "detect"),
        default="given",
        help="use each clip's lang, or detect it with tinylid (default: %(default)s)",
    )
    parser.add_argument(
        "--jobs",
        type=_positive_int,
        default=1,
        metavar="N",
        help="worker processes, each loading its own models (default: %(default)s)",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        metavar="N",
        help="process only the first N clips",
    )
    parser.add_argument(
        "--hyps",
        type=Path,
        default=None,
        metavar="PATH",
        help="write one JSON hypothesis line per clip, in input order",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        clips = load_clips(args.clips)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not clips:
        print(f"error: {args.clips}: clip list is empty", file=sys.stderr)
        return 2
    if args.limit is not None:
        clips = clips[: args.limit]
    if args.lang == "given":
        for clip in clips:
            if clip["lang"] is None:
                print(
                    f"error: {args.clips}:{clip['line']}: missing lang "
                    "(required with --lang given)",
                    file=sys.stderr,
                )
                return 2

    lib_path = args.root / "src-repo" / "target" / "release" / "libtinyasr.so"
    models_dir = args.root / "models"
    vad_path = models_dir / "silero_vad.onnx"
    lid_path = models_dir / "tinylid.bin"
    pack_paths = {
        "da": models_dir / f"{args.da_pack}.tzf",
        "en": models_dir / f"{args.en_pack}.tzf",
    }
    if args.lang == "detect":
        needed = list(LANGS)
    else:
        needed = sorted({clip["lang"] for clip in clips})

    missing = [str(path) for path in [lib_path, vad_path] if not path.is_file()]
    missing += [str(pack_paths[lang]) for lang in needed if not pack_paths[lang].is_file()]
    if args.lang == "detect" and not lid_path.is_file():
        missing.append(str(lid_path))
    if missing:
        print(f"error: missing file(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    common = {
        "lib_path": str(lib_path),
        "vad_path": str(vad_path),
        "lid_path": str(lid_path),
        "packs": {lang: str(pack_paths[lang]) for lang in needed},
        "mode": args.mode,
        "beam": args.beam,
        "threads": args.threads,
        "lang_mode": args.lang,
    }
    workers = min(args.jobs, len(clips))
    base, extra = divmod(len(clips), workers)
    tasks = []
    start = 0
    for i in range(workers):
        size = base + (1 if i < extra else 0)
        chunk = [[start + j, clips[start + j]] for j in range(size)]
        tasks.append({"clips": chunk, **common})
        start += size

    rows: list[dict | None] = [None] * len(clips)
    load_ms = 0.0
    peak_rss_mib = 0.0
    context = multiprocessing.get_context("spawn")
    executor = concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs, mp_context=context)
    try:
        futures = [executor.submit(_run_chunk, task) for task in tasks]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if "load_error" in result:
                print(f"error: {result['load_error']}", file=sys.stderr)
                executor.shutdown(wait=False, cancel_futures=True)
                return 2
            for index, row in result["rows"]:
                rows[index] = row
            load_ms = max(load_ms, result["load_ms"])
            peak_rss_mib = max(peak_rss_mib, result["peak_rss_mib"])
    except BrokenProcessPool as exc:
        print(
            f"error: worker process crashed (the library aborts on a panic): {exc}",
            file=sys.stderr,
        )
        executor.shutdown(wait=False, cancel_futures=True)
        return 1
    except Exception as exc:  # noqa: BLE001  # any worker-side failure ends the run with one line
        print(f"error: worker failed: {exc}", file=sys.stderr)
        executor.shutdown(wait=False, cancel_futures=True)
        return 1
    executor.shutdown(wait=True)

    merged: list[dict] = []
    for row in rows:
        if row is None:
            print("error: a worker returned no result for a clip", file=sys.stderr)
            return 1
        merged.append(row)

    settings = {
        "packs": {"da": args.da_pack, "en": args.en_pack},
        "mode": args.mode,
        "beam": args.beam,
        "threads": args.threads,
        "jobs": args.jobs,
        "lang_mode": args.lang,
        "load_ms": load_ms,
        "peak_rss_mib": peak_rss_mib,
    }

    if args.hyps is not None:
        try:
            args.hyps.parent.mkdir(parents=True, exist_ok=True)
            with args.hyps.open("w", encoding="utf-8") as handle:
                for row in merged:
                    line = {key: row[key] for key in HYPS_FIELDS}
                    handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"error: cannot write {args.hyps}: {exc}", file=sys.stderr)
            return 2

    payload = summarise(merged, settings)
    print(json.dumps(payload))
    return 1 if payload["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
