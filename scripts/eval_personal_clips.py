#!/usr/bin/env python3
"""Evaluate Paratype ASR models on a local non-FLEURS personal-clip manifest.

Pure Python stdlib (no third-party dependencies). Reads a `.tsv` or `.jsonl`
manifest with `audio_path`, `lang` (`da`|`en`|`mix`), and `reference_text`,
then benchmarks the target models via `paratype score` (preferred) or a
`whisper.cpp` CLI binary (`whisper-cli`).

To change the evaluated models without editing code, pass repeated
`--model ALIAS=PATH` flags or `--model-config path/to/models.json`. To change
the defaults, edit `default_models()` below.

Credit / alignment:
- Scoring and word normalization mirror `crates/paratype-app/src/score.rs`
  and `factory/run.py` in Paratype (MIT).
- Repetition-loop detection mirrors `collapse_loop` in
  `crates/paratype-inject/src/guardrails.rs` (MIT).
- Inspired by: OpenAI Whisper large-v3-turbo (MIT), ggml-org/whisper.cpp (MIT),
  Edda v0.2 (Apache-2.0), and thorhojhus/whisper-large-v3-turbo-danish (MIT).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_LANGS = ("da", "en", "mix")
REPORT_GROUPS = ("da", "en", "mix", "all")
REQUIRED_FIELDS = ("audio_path", "lang", "reference_text")
DEFAULT_BUILD_HINT = "cargo build --release"
DEFAULT_SETUP_HINT = "scripts/setup-models.sh --whisper-turbo --edda-q5"
MAX_LOOP_NGRAM = 8


class ManifestError(ValueError):
    """Raised when a personal-clip manifest is missing or malformed."""


@dataclass(frozen=True)
class Clip:
    audio_path: Path
    lang: str
    reference_text: str
    line_no: int


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    path: Path


@dataclass
class GroupMetrics:
    clips: int = 0
    failed: int = 0
    ref_words: int = 0
    errors: int = 0
    loops: int = 0
    audio_seconds: float = 0.0
    wall_seconds: float = 0.0

    @property
    def wer_percent(self) -> float | None:
        if self.ref_words == 0:
            return 0.0 if self.errors == 0 else None
        return 100.0 * self.errors / self.ref_words

    @property
    def loop_rate_percent(self) -> float:
        ok = self.clips - self.failed
        if ok <= 0:
            return 0.0
        return 100.0 * self.loops / ok

    @property
    def rtf(self) -> float | None:
        """Processing wall time divided by audio duration (lower is faster)."""
        if self.audio_seconds <= 0.0 or self.wall_seconds < 0.0:
            return None
        return self.wall_seconds / self.audio_seconds

    @property
    def speed_x(self) -> float | None:
        """Realtime speedup factor: audio duration / wall time (higher is faster)."""
        if self.wall_seconds <= 0.0 or self.audio_seconds <= 0.0:
            return None
        return self.audio_seconds / self.wall_seconds


@dataclass
class ModelResult:
    alias: str
    model_path: str
    backend: str
    groups: dict[str, GroupMetrics]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        groups_out: dict[str, Any] = {}
        for key in REPORT_GROUPS:
            if key not in self.groups:
                continue
            m = self.groups[key]
            d = asdict(m)
            d["wer_percent"] = m.wer_percent
            d["loop_rate_percent"] = m.loop_rate_percent
            d["rtf"] = m.rtf
            d["speed_x"] = m.speed_x
            groups_out[key] = d
        return {
            "alias": self.alias,
            "model_path": self.model_path,
            "backend": self.backend,
            "error": self.error,
            "groups": groups_out,
        }


# --- text normalization, WER & loop detection --------------------------------


def normalize_words(text: str) -> list[str]:
    """Lowercase and split on non-alphanumeric chars, preserving apostrophes.

    Matches `words()` in `crates/paratype-app/src/score.rs` (including Danish
    letters such as æ/ø/å and excluding underscore `_`, unlike regex `\\w`).
    """
    out: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch == "'":
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf.clear()
    if buf:
        out.append("".join(buf))
    return out


def word_edit_counts(reference: str, hypothesis: str) -> tuple[int, int, int, int]:
    """Return `(substitutions, deletions, insertions, ref_word_count)`."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    n, m = len(ref), len(hyp)

    if n == 0:
        return (0, 0, m, 0)
    if m == 0:
        return (0, n, 0, n)

    # Dynamic programming table storing (cost, subs, dels, ins).
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        r_tok = ref[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp[j - 1]
            sub_cost = 0 if r_tok == h_tok else 1
            c_sub, s_sub, d_sub, i_sub = dp[i - 1][j - 1]
            cand_sub = (c_sub + sub_cost, s_sub + sub_cost, d_sub, i_sub)

            c_del, s_del, d_del, i_del = dp[i - 1][j]
            cand_del = (c_del + 1, s_del, d_del + 1, i_del)

            c_ins, s_ins, d_ins, i_ins = dp[i][j - 1]
            cand_ins = (c_ins + 1, s_ins, d_ins, i_ins + 1)

            dp[i][j] = min(cand_sub, cand_del, cand_ins, key=lambda t: t[0])

    _cost, subs, dels, ins = dp[n][m]
    return (subs, dels, ins, n)


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return `(total_word_errors, ref_word_count)`."""
    subs, dels, ins, ref_len = word_edit_counts(reference, hypothesis)
    return (subs + dels + ins, ref_len)


def compute_wer(reference: str, hypothesis: str) -> float | None:
    """Return fractional WER (`errors / len(ref)`), or `None` for empty ref with insertions."""
    errors, ref_len = word_errors(reference, hypothesis)
    if ref_len == 0:
        return 0.0 if errors == 0 else None
    return errors / ref_len


def _strip_edge_non_alnum(token: str) -> str:
    left = 0
    right = len(token)
    while left < right and not token[left].isalnum():
        left += 1
    while right > left and not token[right - 1].isalnum():
        right -= 1
    return token[left:right].lower()


def collapse_loop(text: str) -> str | None:
    """Detect repeated word/phrase loops and return text cut after the first copy.

    Exact port of `collapse_loop` in `crates/paratype-inject/src/guardrails.rs`:
    1-word repeats trigger at 8 consecutive copies; 2..8-word phrases trigger
    at 5 consecutive copies. Returns `None` when no loop is detected.
    """
    words = text.split()
    if not words:
        return None
    keys = [_strip_edge_non_alnum(w) for w in words]
    total = len(words)
    for start in range(total):
        for span in range(1, MAX_LOOP_NGRAM + 1):
            copies = 8 if span == 1 else 5
            end = start + span * copies
            if end <= total and all(keys[i] == keys[i - span] for i in range(start + span, end)):
                return " ".join(words[: start + span])
    return None


def is_repetition_loop(text: str) -> bool:
    return collapse_loop(text) is not None


# --- audio duration ----------------------------------------------------------


def read_wav_duration_seconds(path: Path) -> float:
    """Return duration of a WAV file (PCM or 32-bit IEEE float) in seconds."""
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            frames = w.getnframes()
            if rate <= 0:
                raise ValueError(f"{path}: invalid sample rate {rate}")
            return frames / float(rate)
    except wave.Error:
        return _read_riff_float_wav_duration(path)


def _read_riff_float_wav_duration(path: Path) -> float:
    with path.open("rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"{path}: not a valid RIFF/WAVE file")
        byte_rate = 0
        data_size = None
        while True:
            chunk_hdr = f.read(8)
            if len(chunk_hdr) < 8:
                break
            chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
            if chunk_id == b"fmt ":
                fmt_data = f.read(chunk_size)
                if len(fmt_data) < 16:
                    raise ValueError(f"{path}: truncated fmt chunk")
                _audio_fmt, _channels, _rate, byte_rate = struct.unpack("<HHII", fmt_data[:12])
            elif chunk_id == b"data":
                data_size = chunk_size
                break
            else:
                f.seek(chunk_size, os.SEEK_CUR)
            if chunk_size % 2 == 1:
                f.seek(1, os.SEEK_CUR)
        if byte_rate <= 0 or data_size is None:
            raise ValueError(f"{path}: could not determine WAV duration")
        return data_size / float(byte_rate)


# --- manifest parsing & sample generation ------------------------------------


def _resolve_audio_path(raw_path: str, manifest_dir: Path) -> Path:
    expanded = Path(os.path.expanduser(raw_path.strip()))
    if expanded.is_absolute():
        return expanded
    return (manifest_dir / expanded).resolve()


def _validate_lang(raw_lang: str, manifest_path: Path, line_no: int) -> str:
    lang = raw_lang.strip().lower()
    if lang not in VALID_LANGS:
        allowed = ", ".join(VALID_LANGS)
        raise ManifestError(
            f"{manifest_path}:{line_no}: invalid lang {raw_lang!r} (expected one of: {allowed})"
        )
    return lang


def load_manifest(manifest_path: Path) -> list[Clip]:
    """Load and validate a `.tsv` or `.jsonl` personal-clip manifest."""
    if not manifest_path.is_file():
        raise ManifestError(f"manifest not found: {manifest_path}")

    suffix = manifest_path.suffix.lower()
    manifest_dir = manifest_path.resolve().parent
    raw_text = manifest_path.read_text(encoding="utf-8-sig")

    if suffix == ".tsv":
        clips = _parse_tsv_manifest(raw_text, manifest_path, manifest_dir)
    elif suffix == ".jsonl":
        clips = _parse_jsonl_manifest(raw_text, manifest_path, manifest_dir)
    else:
        raise ManifestError(
            f"{manifest_path}: unsupported manifest extension {suffix!r} (expected .tsv or .jsonl)"
        )

    if not clips:
        raise ManifestError(f"{manifest_path}: manifest contains no clips")
    return clips


def _parse_tsv_manifest(raw_text: str, manifest_path: Path, manifest_dir: Path) -> list[Clip]:
    non_comment_lines: list[tuple[int, str]] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        non_comment_lines.append((line_no, line))

    if not non_comment_lines:
        raise ManifestError(f"{manifest_path}: empty TSV manifest")

    header_line_no, header_line = non_comment_lines[0]
    header_reader = csv.reader([header_line], delimiter="\t")
    header = [col.strip() for col in next(header_reader)]
    missing = [field for field in REQUIRED_FIELDS if field not in header]
    if missing:
        raise ManifestError(
            f"{manifest_path}:{header_line_no}: missing required TSV columns: {', '.join(missing)} "
            f"(found: {', '.join(header)})"
        )

    clips: list[Clip] = []
    for line_no, line in non_comment_lines[1:]:
        row_values = next(csv.reader([line], delimiter="\t"))
        if len(row_values) != len(header):
            raise ManifestError(
                f"{manifest_path}:{line_no}: expected {len(header)} TSV columns, got {len(row_values)}"
            )
        row = dict(zip(header, row_values))
        audio_raw = row["audio_path"].strip()
        if not audio_raw:
            raise ManifestError(f"{manifest_path}:{line_no}: empty audio_path")
        lang = _validate_lang(row["lang"], manifest_path, line_no)
        ref = row["reference_text"].strip()
        clips.append(
            Clip(
                audio_path=_resolve_audio_path(audio_raw, manifest_dir),
                lang=lang,
                reference_text=ref,
                line_no=line_no,
            )
        )
    return clips


def _parse_jsonl_manifest(raw_text: str, manifest_path: Path, manifest_dir: Path) -> list[Clip]:
    clips: list[Clip] = []
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"{manifest_path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise ManifestError(f"{manifest_path}:{line_no}: expected JSON object per line")
        missing = [field for field in REQUIRED_FIELDS if field not in obj]
        if missing:
            raise ManifestError(
                f"{manifest_path}:{line_no}: missing required JSONL fields: {', '.join(missing)}"
            )
        for field in REQUIRED_FIELDS:
            if not isinstance(obj[field], str):
                raise ManifestError(
                    f"{manifest_path}:{line_no}: field {field!r} must be a string"
                )
        audio_raw = obj["audio_path"].strip()
        if not audio_raw:
            raise ManifestError(f"{manifest_path}:{line_no}: empty audio_path")
        lang = _validate_lang(obj["lang"], manifest_path, line_no)
        ref = obj["reference_text"].strip()
        clips.append(
            Clip(
                audio_path=_resolve_audio_path(audio_raw, manifest_dir),
                lang=lang,
                reference_text=ref,
                line_no=line_no,
            )
        )
    return clips


def write_sample_manifest(dest: Path, *, force: bool = False) -> None:
    """Write a clearly labeled template manifest (`.tsv` or `.jsonl`)."""
    if dest.exists() and not force:
        raise ManifestError(f"refusing to overwrite existing file: {dest} (pass --force)")

    examples = [
        {
            "audio_path": "clips/EXAMPLE_da_01.wav",
            "lang": "da",
            "reference_text": "Hej, jeg tester dansk diktering med navne, tal som 42 og tegnsætning.",
        },
        {
            "audio_path": "clips/EXAMPLE_en_01.wav",
            "lang": "en",
            "reference_text": "Open the release checklist and verify the API latency before deploy.",
        },
        {
            "audio_path": "clips/EXAMPLE_mix_01.wav",
            "lang": "mix",
            "reference_text": "Vi kører vores benchmark på devbox i nightly CI og tjekker WER.",
        },
        {
            "audio_path": "clips/EXAMPLE_da_silence_01.wav",
            "lang": "da",
            "reference_text": "",
        },
    ]

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".jsonl":
        content = "\n".join(json.dumps(row, ensure_ascii=False) for row in examples) + "\n"
    elif dest.suffix.lower() == ".tsv":
        lines = [
            "# EXAMPLE personal-clip manifest template (replace paths & reference_text with your recordings).",
            "# Valid lang values: da, en, mix. Empty reference_text tests silence/noise hallucinations.",
            "audio_path\tlang\treference_text",
        ]
        for row in examples:
            lines.append(f"{row['audio_path']}\t{row['lang']}\t{row['reference_text']}")
        content = "\n".join(lines) + "\n"
    else:
        raise ManifestError(
            f"{dest}: unsupported sample manifest extension {dest.suffix!r} (use .tsv or .jsonl)"
        )
    dest.write_text(content, encoding="utf-8")


# --- model & binary resolution -----------------------------------------------


def default_cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    return Path(xdg) if xdg else Path.home() / ".cache"


def default_models(models_dir: Path, factory_models_dir: Path) -> list[ModelSpec]:
    """Return the 4 Wave 14/18 comparison models. Edit here to change defaults."""
    return [
        ModelSpec("r3-base-lin30-q5_0", factory_models_dir / "da-en-turbo-r4-three-way-q5_0.bin"),
        ModelSpec("r3-base-lin30-q4_k", factory_models_dir / "da-en-turbo-r4-three-way-q4_k.bin"),
        ModelSpec("large-v3-turbo", models_dir / "ggml-large-v3-turbo-q5_0.bin"),
        ModelSpec("edda-v0.2", models_dir / "ggml-edda-v0.2-q5_0.bin"),
    ]


def parse_model_override(spec: str) -> ModelSpec:
    if "=" not in spec:
        raise ManifestError(f"invalid --model value {spec!r}: expected ALIAS=PATH")
    alias, raw_path = spec.split("=", 1)
    alias = alias.strip()
    raw_path = raw_path.strip()
    if not alias or not raw_path:
        raise ManifestError(f"invalid --model value {spec!r}: expected non-empty ALIAS and PATH")
    return ModelSpec(alias, Path(os.path.expanduser(raw_path)))


def load_model_config(config_path: Path) -> list[ModelSpec]:
    if not config_path.is_file():
        raise ManifestError(f"model config not found: {config_path}")
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{config_path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise ManifestError(f"{config_path}: expected non-empty JSON object mapping alias -> path")
    config_dir = config_path.resolve().parent
    specs: list[ModelSpec] = []
    for alias, raw_path in data.items():
        if not isinstance(alias, str) or not isinstance(raw_path, str) or not alias.strip() or not raw_path.strip():
            raise ManifestError(f"{config_path}: entries must map non-empty string alias to path string")
        p = Path(os.path.expanduser(raw_path.strip()))
        if not p.is_absolute():
            p = (config_dir / p).resolve()
        specs.append(ModelSpec(alias.strip(), p))
    return specs


def resolve_backend_binary(
    repo_root: Path,
    paratype_bin: Path | None,
    whisper_bin: Path | None,
) -> tuple[str, Path | None]:
    """Select `(backend, binary_path)` where backend is `paratype-score` or `whisper`."""
    if paratype_bin is not None and whisper_bin is not None:
        raise ManifestError("pass only one of --paratype-bin or --whisper-bin")
    if paratype_bin is not None:
        return ("paratype-score", Path(os.path.expanduser(str(paratype_bin))))
    if whisper_bin is not None:
        return ("whisper", Path(os.path.expanduser(str(whisper_bin))))

    for candidate in (
        repo_root / "target/release/paratype",
        repo_root / "target/debug/paratype",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return ("paratype-score", candidate)

    found_paratype = shutil.which("paratype")
    if found_paratype:
        return ("paratype-score", Path(found_paratype))

    for name in ("whisper-cli", "whisper-main"):
        found_whisper = shutil.which(name)
        if found_whisper:
            return ("whisper", Path(found_whisper))

    return ("paratype-score", None)


def _paratype_env(repo_root: Path, blank_config_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(blank_config_dir)
    core_build = repo_root / "core/build"
    if core_build.is_dir():
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{core_build}:{existing}" if existing else str(core_build)
    return env


def _build_paratype_score_cmd(binary: Path, manifest_jsonl: Path, model_path: Path) -> list[str]:
    return [str(binary), "score", str(manifest_jsonl), "--model", str(model_path)]


def _build_whisper_cmd(binary: Path, model_path: Path, audio_path: Path, lang: str) -> list[str]:
    return [str(binary), "-m", str(model_path), "-f", str(audio_path), "-l", lang, "-nt"]


# --- evaluation & aggregation ------------------------------------------------


def _group_clips(clips: list[Clip]) -> dict[str, list[Clip]]:
    grouped: dict[str, list[Clip]] = {}
    for lang in VALID_LANGS:
        subset = [c for c in clips if c.lang == lang]
        if subset:
            grouped[lang] = subset
    return grouped


def _sum_audio_seconds(clips: list[Clip]) -> float:
    total = 0.0
    for clip in clips:
        if clip.audio_path.is_file():
            try:
                total += read_wav_duration_seconds(clip.audio_path)
            except (OSError, ValueError):
                continue
    return total


def _aggregate_all(groups: dict[str, GroupMetrics]) -> GroupMetrics:
    total = GroupMetrics()
    for lang in VALID_LANGS:
        m = groups.get(lang)
        if m is None:
            continue
        total.clips += m.clips
        total.failed += m.failed
        total.ref_words += m.ref_words
        total.errors += m.errors
        total.loops += m.loops
        total.audio_seconds += m.audio_seconds
        total.wall_seconds += m.wall_seconds
    return total


def evaluate_model_paratype_score(
    repo_root: Path,
    binary: Path,
    model: ModelSpec,
    clips: list[Clip],
) -> ModelResult:
    groups: dict[str, GroupMetrics] = {}
    grouped = _group_clips(clips)
    run_error: str | None = None

    with tempfile.TemporaryDirectory(prefix="paratype-eval-") as tmp:
        tmp_dir = Path(tmp)
        env = _paratype_env(repo_root, tmp_dir / "config")
        for lang, subset in grouped.items():
            sub_manifest = tmp_dir / f"clips-{lang}.jsonl"
            lines = [
                json.dumps(
                    {"wav": str(c.audio_path), "text": c.reference_text, "lang": c.lang},
                    ensure_ascii=False,
                )
                for c in subset
            ]
            sub_manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

            audio_s = _sum_audio_seconds(subset)
            cmd = _build_paratype_score_cmd(binary, sub_manifest, model.path)
            t0 = time.monotonic()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            wall_s = time.monotonic() - t0

            if proc.returncode != 0 and not proc.stdout.strip():
                err_tail = (proc.stderr or "").strip()[-500:]
                run_error = f"paratype score exited {proc.returncode} on {lang}: {err_tail}"
                groups[lang] = GroupMetrics(
                    clips=len(subset),
                    failed=len(subset),
                    audio_seconds=audio_s,
                    wall_seconds=wall_s,
                )
                continue

            try:
                payload = json.loads(proc.stdout)
            except json.JSONDecodeError as exc:
                run_error = f"invalid JSON from paratype score on {lang}: {exc}"
                groups[lang] = GroupMetrics(
                    clips=len(subset),
                    failed=len(subset),
                    audio_seconds=audio_s,
                    wall_seconds=wall_s,
                )
                continue

            wer_map = payload.get("wer", {})
            entry = wer_map.get(lang) or wer_map.get("all") or {}
            groups[lang] = GroupMetrics(
                clips=int(payload.get("clips", len(subset))),
                failed=int(payload.get("failed", 0)),
                ref_words=int(entry.get("words", 0)),
                errors=int(entry.get("errors", 0)),
                loops=int(payload.get("loops", 0)),
                audio_seconds=audio_s,
                wall_seconds=wall_s,
            )

    groups["all"] = _aggregate_all(groups)
    return ModelResult(
        alias=model.alias,
        model_path=str(model.path),
        backend="paratype-score",
        groups=groups,
        error=run_error,
    )


def evaluate_model_whisper(
    binary: Path,
    model: ModelSpec,
    clips: list[Clip],
    *,
    lang_mode: str = "auto",
) -> ModelResult:
    groups: dict[str, GroupMetrics] = {lang: GroupMetrics() for lang in _group_clips(clips)}
    for clip in clips:
        m = groups[clip.lang]
        m.clips += 1
        try:
            audio_s = read_wav_duration_seconds(clip.audio_path)
        except (OSError, ValueError):
            audio_s = 0.0
        m.audio_seconds += audio_s

        w_lang = clip.lang if (lang_mode == "hint" and clip.lang in ("da", "en")) else "auto"
        cmd = _build_whisper_cmd(binary, model.path, clip.audio_path, w_lang)
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        m.wall_seconds += time.monotonic() - t0

        if proc.returncode != 0:
            m.failed += 1
            continue

        hyp = proc.stdout.strip()
        collapsed = collapse_loop(hyp)
        if collapsed is not None:
            m.loops += 1
            hyp = collapsed

        errs, ref_len = word_errors(clip.reference_text, hyp)
        m.errors += errs
        m.ref_words += ref_len

    groups["all"] = _aggregate_all(groups)
    return ModelResult(
        alias=model.alias,
        model_path=str(model.path),
        backend="whisper",
        groups=groups,
    )


# --- rendering ---------------------------------------------------------------


def _fmt_wer(m: GroupMetrics) -> str:
    if m.wer_percent is None:
        return f"n/a (+{m.errors} ins)"
    return f"{m.wer_percent:.2f}%"


def _fmt_rtf(m: GroupMetrics) -> str:
    return f"{m.rtf:.3f}" if m.rtf is not None else "n/a"


def _fmt_speed(m: GroupMetrics) -> str:
    return f"{m.speed_x:.2f}x" if m.speed_x is not None else "n/a"


def render_markdown_table(results: list[ModelResult]) -> str:
    lines = [
        "| Model | Split | Clips | Failed | Words | Errors | WER (%) | Loops | Loop Rate | Audio (s) | Wall (s) | RTF | Speed (xRT) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for res in results:
        if res.error and not res.groups:
            lines.append(
                f"| `{res.alias}` | all | 0 | 0 | 0 | 0 | ERROR | 0 | 0.0% | 0.00 | 0.00 | n/a | n/a |"
            )
            continue
        for split in REPORT_GROUPS:
            if split not in res.groups:
                continue
            m = res.groups[split]
            model_cell = f"**`{res.alias}`**" if split == "all" else f"`{res.alias}`"
            lines.append(
                f"| {model_cell} | {split} | {m.clips} | {m.failed} | {m.ref_words} | "
                f"{m.errors} | {_fmt_wer(m)} | {m.loops} | {m.loop_rate_percent:.1f}% | "
                f"{m.audio_seconds:.2f} | {m.wall_seconds:.2f} | {_fmt_rtf(m)} | {_fmt_speed(m)} |"
            )
    lines.append("")
    lines.append(
        "_RTF = `wall_seconds / audio_seconds` (lower is faster); "
        "Speed (xRT) = `audio_seconds / wall_seconds` (higher is faster)._"
    )
    return "\n".join(lines) + "\n"


def _render_dry_run(
    manifest_path: Path,
    clips: list[Clip],
    backend: str,
    binary: Path | None,
    models: list[ModelSpec],
    *,
    lang_mode: str,
) -> tuple[str, bool]:
    grouped = _group_clips(clips)
    counts = ", ".join(f"{lang}={len(grouped.get(lang, []))}" for lang in VALID_LANGS)
    missing_audio = [c for c in clips if not c.audio_path.is_file()]
    missing_models = [m for m in models if not m.path.is_file()]
    binary_ok = binary is not None and binary.is_file() and os.access(binary, os.X_OK)

    lines = [
        f"Dry run: {manifest_path}",
        f"Clips: {len(clips)} valid ({counts}); missing audio: {len(missing_audio)}",
        f"Backend: {backend}",
        f"Binary: {binary if binary else 'NOT FOUND'} [{'OK' if binary_ok else 'MISSING'}]",
        "Models:",
    ]
    for m in models:
        status = "OK" if m.path.is_file() else "MISSING"
        lines.append(f"  - {m.alias}: {m.path} [{status}]")

    if missing_audio:
        lines.append("Missing audio files:")
        for c in missing_audio[:10]:
            lines.append(f"  - line {c.line_no} ({c.lang}): {c.audio_path}")
        if len(missing_audio) > 10:
            lines.append(f"  - ... and {len(missing_audio) - 10} more")

    lines.append("Planned commands:")
    bin_display = str(binary) if binary else ("paratype" if backend == "paratype-score" else "whisper-cli")
    for m in models:
        if backend == "paratype-score":
            for lang in grouped:
                cmd = _build_paratype_score_cmd(
                    Path(bin_display), Path(f"<tmp>/clips-{lang}.jsonl"), m.path
                )
                lines.append("  " + " ".join(cmd))
        else:
            for c in clips:
                w_lang = c.lang if (lang_mode == "hint" and c.lang in ("da", "en")) else "auto"
                cmd = _build_whisper_cmd(Path(bin_display), m.path, c.audio_path, w_lang)
                lines.append("  " + " ".join(cmd))

    all_ok = binary_ok and not missing_audio and not missing_models
    if not all_ok:
        lines.append("Actionable hints:")
        if not binary_ok:
            lines.append(f"  - Build paratype: `{DEFAULT_BUILD_HINT}` or pass --paratype-bin / --whisper-bin")
        if missing_models:
            lines.append(
                f"  - Fetch parent models via `{DEFAULT_SETUP_HINT}` and/or override paths with --model ALIAS=PATH"
            )
        if missing_audio:
            lines.append("  - Record or place the referenced WAV files at the paths listed above.")
    return ("\n".join(lines) + "\n", all_ok)


# --- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    cache_root = default_cache_root()
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("manifest", nargs="?", type=Path, help="Local .tsv or .jsonl clip manifest")
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="ALIAS=PATH",
        help="Override the 4-model default set with explicit alias=path entries (repeatable)",
    )
    ap.add_argument(
        "--model-config",
        type=Path,
        help="JSON file mapping model alias to local .bin/.gguf path",
    )
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=cache_root / "paratype/models",
        help="Directory for base/parent models (default: $XDG_CACHE_HOME/paratype/models)",
    )
    ap.add_argument(
        "--factory-models-dir",
        type=Path,
        default=cache_root / "paratype/factory/models",
        help="Directory for merged factory models (default: $XDG_CACHE_HOME/paratype/factory/models)",
    )
    ap.add_argument("--paratype-bin", type=Path, help="Path to `paratype` binary (uses `score` subcommand)")
    ap.add_argument("--whisper-bin", type=Path, help="Path to `whisper-cli` binary")
    ap.add_argument(
        "--whisper-lang",
        choices=("auto", "hint"),
        default="auto",
        help="Language flag for whisper backend: auto (default) or hint (da/en from manifest, mix=auto)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, check binary/model/audio paths, and print planned commands only",
    )
    ap.add_argument(
        "--write-sample-manifest",
        type=Path,
        metavar="PATH",
        help="Write an example .tsv or .jsonl manifest template and exit",
    )
    ap.add_argument("--force", action="store_true", help="Allow overwriting with --write-sample-manifest")
    ap.add_argument("--json-out", type=Path, help="Optional path to save machine-readable JSON results")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent

    if args.write_sample_manifest is not None:
        try:
            write_sample_manifest(args.write_sample_manifest, force=args.force)
        except ManifestError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Wrote sample manifest template: {args.write_sample_manifest}")
        return 0

    if args.manifest is None:
        ap.error("manifest path is required (or pass --write-sample-manifest PATH)")

    try:
        clips = load_manifest(args.manifest)
        if args.model and args.model_config:
            raise ManifestError("pass only one of --model or --model-config")
        if args.model_config:
            models = load_model_config(args.model_config)
        elif args.model:
            models = [parse_model_override(spec) for spec in args.model]
        else:
            models = default_models(args.models_dir, args.factory_models_dir)
        backend, binary = resolve_backend_binary(repo_root, args.paratype_bin, args.whisper_bin)
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        report, all_ok = _render_dry_run(
            args.manifest, clips, backend, binary, models, lang_mode=args.whisper_lang
        )
        print(report, end="")
        return 0 if all_ok else 1

    # Full run preflight: fail gracefully with actionable errors.
    problems: list[str] = []
    if binary is None or not binary.is_file() or not os.access(binary, os.X_OK):
        problems.append(
            f"evaluation binary not found ({binary or 'auto-detect failed'}); "
            f"build with `{DEFAULT_BUILD_HINT}` or pass --paratype-bin / --whisper-bin"
        )
    missing_audio = [c for c in clips if not c.audio_path.is_file()]
    if missing_audio:
        sample = ", ".join(str(c.audio_path) for c in missing_audio[:3])
        more = f" (+{len(missing_audio) - 3} more)" if len(missing_audio) > 3 else ""
        problems.append(f"{len(missing_audio)} audio file(s) missing: {sample}{more}")
    missing_models = [m for m in models if not m.path.is_file()]
    if missing_models:
        names = ", ".join(f"{m.alias} ({m.path})" for m in missing_models)
        problems.append(
            f"{len(missing_models)} model file(s) missing: {names}. "
            f"Run `{DEFAULT_SETUP_HINT}` or override with --model ALIAS=PATH."
        )
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1

    assert binary is not None
    results: list[ModelResult] = []
    had_failure = False
    for model in models:
        if backend == "paratype-score":
            res = evaluate_model_paratype_score(repo_root, binary, model, clips)
        else:
            res = evaluate_model_whisper(binary, model, clips, lang_mode=args.whisper_lang)
        if res.error:
            print(f"error: [{model.alias}] {res.error}", file=sys.stderr)
            had_failure = True
        if res.groups.get("all", GroupMetrics()).failed > 0:
            had_failure = True
        results.append(res)

    print(render_markdown_table(results), end="")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "manifest": str(args.manifest),
            "backend": backend,
            "binary": str(binary),
            "results": [r.to_dict() for r in results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 1 if had_failure else 0


if __name__ == "__main__":
    raise SystemExit(main())
