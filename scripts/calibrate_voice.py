#!/usr/bin/env python3
"""Personal voice calibration, benchmarking, and hybrid audio-judge suite for Paratype.

Pure Python stdlib (zero third-party pip dependencies). All private audio,
manifests, judge caches, and reports live strictly under
`~/.local/share/paratype/calibration/` (mode 0700 dirs, 0600 files).

Subcommands:
  record       Guided 25-clip calibration recorder (15 dev + 10 holdout) via ffmpeg
  ingest       Import existing WAVs (+ JSON notes) from ~/.local/share/paratype/recordings/
  draft-refs   Opt-in Gemini multimodal audio draft of verbatim & intended transcripts
  review       Interactive terminal review/edit loop for reference transcripts
  bench        Run full local ASR x Cleanup LLM x cooperation-variant benchmark matrix
  judge        Hybrid deterministic + blind shuffled Gemini audio judge (or --offline-only)
  tune         Fit vocab, confusion rules, thresholds, and few-shot prompts on dev; gate holdout
  apply        Explicit opt-in (--yes) to back up and apply tuned settings to ~/.config/paratype/
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import math
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import wave
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# --- paths & constants -------------------------------------------------------

DEFAULT_CALIB_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "paratype/calibration"
DEFAULT_RECORDINGS_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "paratype/recordings"
DEFAULT_MODELS_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "paratype/models"
DEFAULT_FACTORY_MODELS_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "paratype/factory/models"
DEFAULT_CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "paratype"

GEMINI_INTERACTIONS_HOST = "generativelanguage.googleapis.com"
GEMINI_INTERACTIONS_PATH = "/v1/interactions"
GEMINI_INTERACTIONS_URL = f"https://{GEMINI_INTERACTIONS_HOST}{GEMINI_INTERACTIONS_PATH}"
DEFAULT_JUDGE_MODEL = "gemini-helium"
DEPRECATED_MODEL_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")

CATEGORIES = ("da", "en", "mix", "messy", "code")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "got", "had", "has", "have", "he",
    "her", "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "just", "me", "my", "no", "not", "now", "of", "on", "or", "our", "out", "she",
    "should", "so", "some", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "to", "too", "up", "us", "very", "was", "we", "well",
    "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your", "af", "de", "den", "der", "det", "dig", "din", "du", "en", "et",
    "fra", "har", "hun", "hvad", "hvor", "jeg", "kan", "med", "men", "mig", "min",
    "må", "nu", "og", "om", "os", "på", "sig", "sin", "skal", "som", "til", "ud",
    "vi", "vil", "være", "um", "uh", "er", "ah", "eh", "øh", "øhm", "altså", "jamen",
}

CORRECTION_CUES = (
    "no wait", "wait no", "sorry i mean", "i mean", "scratch that", "forget the",
    "actually", "nej vent", "eller nej", "eller vent", "undskyld", "jeg mener", "glem",
)

# 25 stratified prompts: 5 per category (3 dev + 2 holdout = 15 dev + 10 holdout).
CALIBRATION_PROMPTS: list[dict[str, Any]] = [
    # --- Danish (da) ---
    {"id": "da_01", "split": "dev", "category": "da", "lang": "da",
     "prompt": "Kan du sende fakturaen til regnskab inden fredag klokken fem?",
     "entities": ["fakturaen", "fredag"]},
    {"id": "da_02", "split": "dev", "category": "da", "lang": "da",
     "prompt": "Vi mødes på kontoret i Aarhus næste tirsdag klokken ti.",
     "entities": ["Aarhus", "tirsdag"]},
    {"id": "da_03", "split": "dev", "category": "da", "lang": "da",
     "prompt": "Husk at opdatere dokumentationen, når de nye tests er grønne.",
     "entities": ["dokumentationen", "tests"]},
    {"id": "da_04", "split": "holdout", "category": "da", "lang": "da",
     "prompt": "Gider du tjekke om backuppen kørte uden fejl i nat?",
     "entities": ["backuppen"]},
    {"id": "da_05", "split": "holdout", "category": "da", "lang": "da",
     "prompt": "Lad os vente med at udgive versionen, til sikkerhedstesten er færdig.",
     "entities": ["sikkerhedstesten"]},
    # --- English (en) ---
    {"id": "en_01", "split": "dev", "category": "en", "lang": "en",
     "prompt": "Please schedule the architecture review for Thursday at two thirty pm.",
     "entities": ["Thursday"]},
    {"id": "en_02", "split": "dev", "category": "en", "lang": "en",
     "prompt": "Do not merge that pull request until the benchmark report looks clean.",
     "entities": ["pull request", "benchmark"]},
    {"id": "en_03", "split": "dev", "category": "en", "lang": "en",
     "prompt": "Could you summarize the main trade-offs between latency and accuracy?",
     "entities": ["latency", "accuracy"]},
    {"id": "en_04", "split": "holdout", "category": "en", "lang": "en",
     "prompt": "We should keep the fallback path enabled so nothing fails silently.",
     "entities": ["fallback"]},
    {"id": "en_05", "split": "holdout", "category": "en", "lang": "en",
     "prompt": "Verify the SHA-256 checksum before moving the downloaded file into place.",
     "entities": ["SHA-256", "checksum"]},
    # --- Code-switched DA+EN (mix) ---
    {"id": "mix_01", "split": "dev", "category": "mix", "lang": "mix",
     "prompt": "Vi skal deploye den nye pipeline til production før vores standup.",
     "entities": ["deploye", "pipeline", "production", "standup"]},
    {"id": "mix_02", "split": "dev", "category": "mix", "lang": "mix",
     "prompt": "Kan du lave et code review af min branch i Paratype i eftermiddag?",
     "entities": ["code review", "branch", "Paratype"]},
    {"id": "mix_03", "split": "dev", "category": "mix", "lang": "mix",
     "prompt": "Memory usage faldt meget efter vi slog FP16 KV cache til på Vulkan.",
     "entities": ["FP16", "KV cache", "Vulkan"]},
    {"id": "mix_04", "split": "holdout", "category": "mix", "lang": "mix",
     "prompt": "Jeg pusher hotfixen når unit tests og clippy passer uden warnings.",
     "entities": ["hotfixen", "unit tests", "clippy", "warnings"]},
    {"id": "mix_05", "split": "holdout", "category": "mix", "lang": "mix",
     "prompt": "Lad os køre en benchmark af latency og word error rate på mine egne clips.",
     "entities": ["benchmark", "latency", "word error rate"]},
    # --- Messy self-corrections (messy) ---
    {"id": "messy_01", "split": "dev", "category": "messy", "lang": "en",
     "prompt": "Um so let us meet on Monday, no wait, Tuesday at three pm.",
     "intended_hint": "Let us meet on Tuesday at three pm.",
     "taken_back": "monday", "kept": "tuesday", "entities": ["Tuesday"]},
    {"id": "messy_02", "split": "dev", "category": "messy", "lang": "da",
     "prompt": "Øh altså vi skal bruge fire, nej vent, seks gigabyte hukommelse til modellen.",
     "intended_hint": "Vi skal bruge seks gigabyte hukommelse til modellen.",
     "taken_back": "fire", "kept": "seks", "entities": ["seks"]},
    {"id": "messy_03", "split": "dev", "category": "messy", "lang": "en",
     "prompt": "Uh book a room for eight people and order coffee, actually forget the coffee.",
     "intended_hint": "Book a room for eight people.",
     "taken_back": "coffee", "kept": "eight", "entities": ["eight"]},
    {"id": "messy_04", "split": "holdout", "category": "messy", "lang": "da",
     "prompt": "Øh send mailen til Henrik, undskyld jeg mener Sofie, inden klokken tolv.",
     "intended_hint": "Send mailen til Sofie inden klokken tolv.",
     "taken_back": "henrik", "kept": "sofie", "entities": ["Sofie"]},
    {"id": "messy_05", "split": "holdout", "category": "messy", "lang": "en",
     "prompt": "So basically I think we should ship the Rust patch on Wednesday, wait no, Friday morning.",
     "intended_hint": "I think we should ship the Rust patch on Friday morning.",
     "taken_back": "wednesday", "kept": "friday", "entities": ["Rust", "Friday"]},
    # --- Code / CLI / identifiers (code) ---
    {"id": "code_01", "split": "dev", "category": "code", "lang": "en",
     "prompt": "Run cargo test dash dash workspace dash dash all targets.",
     "intended_hint": "cargo test --workspace --all-targets",
     "entities": ["cargo", "--workspace"]},
    {"id": "code_02", "split": "dev", "category": "code", "lang": "en",
     "prompt": "Open crates slash paratype dash app slash src slash pipeline dot rs.",
     "intended_hint": "Open crates/paratype-app/src/pipeline.rs.",
     "entities": ["pipeline.rs"]},
    {"id": "code_03", "split": "dev", "category": "code", "lang": "en",
     "prompt": "Use the flag dash dash confidence dash hints when calling paratype clean.",
     "intended_hint": "Use the flag --confidence-hints when calling paratype clean.",
     "entities": ["--confidence-hints", "paratype"]},
    {"id": "code_04", "split": "holdout", "category": "code", "lang": "en",
     "prompt": "Build core with cmake dash S core dash B core slash build.",
     "intended_hint": "Build core with cmake -S core -B core/build.",
     "entities": ["cmake", "core/build"]},
    {"id": "code_05", "split": "holdout", "category": "code", "lang": "en",
     "prompt": "Check prompts slash default dot toml for the clean dash da section.",
     "intended_hint": "Check prompts/default.toml for the clean-da section.",
     "entities": ["prompts/default.toml", "clean-da"]},
]


# --- private file helpers ----------------------------------------------------

def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def write_private_text(path: Path, text: str) -> None:
    ensure_private_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_private_json(path: Path, obj: Any) -> None:
    write_private_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    write_private_text(path, body)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# --- audio helpers -----------------------------------------------------------

def wav_stats(path: Path) -> tuple[float, float]:
    """Return `(duration_secs, peak_rms)` for 16-bit PCM or 32-bit float WAV."""
    try:
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            frames = w.getnframes()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(frames)
            dur = frames / float(rate) if rate > 0 else 0.0
            if sw == 2 and frames > 0:
                samples = struct.unpack(f"<{frames * ch}h", raw)
                win = max(1, (rate // 20) * ch)
                peak_rms = 0.0
                for i in range(0, len(samples), win):
                    seg = samples[i : i + win]
                    rms = math.sqrt(sum((s / 32768.0) ** 2 for s in seg) / len(seg))
                    peak_rms = max(peak_rms, rms)
                return dur, peak_rms
            return dur, 0.0
    except wave.Error:
        return 0.0, 0.0


def find_paratype_bin(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for cand in (
        str(Path.home() / ".local/bin/paratype"),
        str(Path(__file__).resolve().parent.parent / "target/release/paratype"),
        shutil.which("paratype") or "",
    ):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit("paratype binary not found; pass --paratype or run scripts/install.sh")


# --- text normalization & deterministic metrics ------------------------------

def normalize_words(text: str) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch in ("'", "-"):
            buf.append(ch)
        elif buf:
            out.append("".join(buf))
            buf.clear()
    if buf:
        out.append("".join(buf))
    return out


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return (len(hyp), 0)
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            cost = prev + (0 if r == h else 1)
            prev = row[j]
            row[j] = min(cost, row[j] + 1, row[j - 1] + 1)
    return row[-1], len(ref)


def wer_percent(errors: int, ref_words: int) -> float:
    return 100.0 * errors / max(1, ref_words)


def entity_hit_rate(entities: list[str], text: str) -> tuple[int, int]:
    if not entities:
        return (0, 0)
    low = text.lower()
    hits = sum(1 for e in entities if e.lower() in low)
    return (hits, len(entities))


def take_back_solved(case: dict[str, Any], text: str) -> bool | None:
    tb = case.get("taken_back")
    kept = case.get("kept")
    if not tb or not kept:
        return None
    low_words = normalize_words(text)
    return (tb.lower() not in low_words) and (kept.lower() in low_words)


def is_loop(text: str) -> bool:
    words = [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split()]
    n = len(words)
    for start in range(n):
        for span in range(1, 9):
            copies = 8 if span == 1 else 5
            end = start + span * copies
            if end <= n and all(words[i] == words[i - span] for i in range(start + span, end)):
                return True
    return False


def confidence_calibration(words_out: list[dict[str, Any]], reference: str) -> dict[str, float | int]:
    """Compare average word confidence on words present in reference vs missing/wrong."""
    ref_set = set(normalize_words(reference))
    right: list[float] = []
    wrong: list[float] = []
    for item in words_out:
        w_toks = normalize_words(str(item.get("w", "")))
        if not w_toks:
            continue
        conf = float(item.get("conf", 1.0))
        if w_toks[0] in ref_set:
            right.append(conf)
        else:
            wrong.append(conf)
    return {
        "right_n": len(right),
        "right_avg": round(statistics.mean(right), 4) if right else 0.0,
        "wrong_n": len(wrong),
        "wrong_avg": round(statistics.mean(wrong), 4) if wrong else 0.0,
    }


def extract_confusion_pairs(rows: list[dict[str, Any]], min_count: int = 2) -> list[tuple[str, str]]:
    """Mine recurring single-word substitutions `heard -> intended` from dev rows."""
    pairs: Counter[tuple[str, str]] = Counter()
    for row in rows:
        heard = normalize_words(str(row.get("heard", "")))
        ref = normalize_words(str(row.get("intended_ref") or row.get("verbatim_ref") or ""))
        if not heard or not ref:
            continue
        # Only align when lengths are close so insertions/deletions don't poison rules
        if abs(len(heard) - len(ref)) > 2:
            continue
        for h, r in zip(heard, ref):
            if h == r:
                continue
            if len(h) < 3 or len(r) < 3:
                continue
            if h in STOPWORDS or r in STOPWORDS:
                continue
            pairs[(h, r)] += 1
    return [pair for pair, cnt in pairs.most_common(20) if cnt >= min_count]


def detect_text_lang(text: str) -> str:
    """Detect Danish (`da`), English (`en`), or mixed (`mix`) from verified text."""
    da_words = {
        "jeg", "ikke", "det", "på", "også", "skal", "hvad", "hvor", "eller", "øh",
        "altså", "nej", "vent", "tak", "kan", "vil", "har", "til", "med", "vi",
        "du", "er", "en", "et", "af", "som",
    }
    en_words = {
        "the", "and", "that", "this", "with", "for", "have", "you", "not", "are",
        "but", "from", "they", "would", "should", "about", "just", "what", "when",
        "there", "can", "will",
    }
    toks = [t.strip(".,!?;:\"'()").lower() for t in text.split()]
    da_hits = sum(1 for t in toks if t in da_words) + (3 if any(c in text.lower() for c in "æøå") else 0)
    en_hits = sum(1 for t in toks if t in en_words)
    if da_hits >= 2 and en_hits >= 2:
        return "mix"
    return "da" if da_hits > en_hits else "en"


def infer_asr_lang(model_path: Path) -> str:
    """Pass `da` for Danish-only models and `auto` for multilingual models."""
    low = model_path.name.lower()
    if "pianissimo" in low or ("edda" in low and "turbo" not in low) or "ekko" in low:
        return "da"
    return "auto"


def asr_architecture(model_path: str | Path) -> str:
    low = Path(model_path).name.lower()
    if "parakeet" in low or "pianissimo" in low or "ekko" in low:
        return "parakeet"
    return "whisper"


def select_cross_arch_secondary(
    ranked_asr: list[tuple[str, dict[str, Any]]],
) -> str | None:
    """Pick the best dev ASR from the opposite architecture (Parakeet vs Whisper),
    falling back to the #2 overall model if only one architecture is present."""
    if len(ranked_asr) < 2:
        return None
    primary_arch = asr_architecture(ranked_asr[0][1]["path"])
    for alias, info in ranked_asr[1:]:
        if asr_architecture(info["path"]) != primary_arch:
            return alias
    return ranked_asr[1][0]


def deterministic_split(clip_id: str, holdout_ratio: float = 0.4) -> str:
    h = int(hashlib.sha256(clip_id.encode("utf-8")).hexdigest()[:8], 16)
    return "holdout" if (h / 0xFFFFFFFF) < holdout_ratio else "dev"


def stratify_prompts() -> list[dict[str, Any]]:
    return [dict(p) for p in CALIBRATION_PROMPTS]


def holdout_gate_verdict(
    baseline_wer: float,
    tuned_wer: float,
    baseline_entity: float,
    tuned_entity: float,
    max_entity_drop: float = 1.0,
) -> dict[str, Any]:
    improved_wer = tuned_wer <= baseline_wer
    entity_ok = (baseline_entity - tuned_entity) <= max_entity_drop
    passed = improved_wer and entity_ok
    reasons = []
    if not improved_wer:
        reasons.append(f"holdout WER regressed ({baseline_wer:.2f}% -> {tuned_wer:.2f}%)")
    if not entity_ok:
        reasons.append(f"holdout entity recall dropped ({baseline_entity:.1f}% -> {tuned_entity:.1f}%)")
    return {
        "passed": passed,
        "baseline_wer": round(baseline_wer, 2),
        "tuned_wer": round(tuned_wer, 2),
        "baseline_entity": round(baseline_entity, 1),
        "tuned_entity": round(tuned_entity, 1),
        "reasons": reasons,
    }


# --- Gemini Interactions API client (current v1, store=False) ----------------

def validate_gemini_model(model: str) -> str:
    name = model.strip()
    if any(name.startswith(p) for p in DEPRECATED_MODEL_PREFIXES):
        raise ValueError(
            f"Model {name!r} is deprecated. Use {DEFAULT_JUDGE_MODEL!r} (or gemini-4-neon)."
        )
    return name


def build_draft_ref_payload(model: str, wav_b64: str) -> dict[str, Any]:
    model = validate_gemini_model(model)
    return {
        "model": model,
        "store": False,
        "input": [
            {
                "type": "text",
                "text": (
                    "Listen carefully to this speech clip (it may contain Danish, English, "
                    "Danish+English code-switching, self-corrections, or spoken CLI/code tokens). "
                    "Return JSON with: verbatim_ref (exact spoken words including fillers and "
                    "self-corrections), intended_ref (what the speaker meant to type after "
                    "removing fillers and applying self-corrections), and lang (da, en, or mix)."
                ),
            },
            {
                "type": "audio",
                "data": wav_b64,
                "mime_type": "audio/wav",
            },
        ],
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": {
                "type": "object",
                "properties": {
                    "verbatim_ref": {"type": "string"},
                    "intended_ref": {"type": "string"},
                    "lang": {"type": "string", "enum": ["da", "en", "mix"]},
                },
                "required": ["verbatim_ref", "intended_ref", "lang"],
            },
        },
    }


def shuffle_blind_candidates(
    candidates: dict[str, str], seed: str
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Shuffle candidate systems into blind labels (A, B, C, ...) deterministically."""
    rng = random.Random(seed)
    items = list(candidates.items())
    rng.shuffle(items)
    labeled: list[tuple[str, str]] = []
    label_to_system: dict[str, str] = {}
    for idx, (system_name, text) in enumerate(items):
        label = chr(ord("A") + idx)
        labeled.append((label, text))
        label_to_system[label] = system_name
    return labeled, label_to_system


def build_judge_payload(
    model: str,
    wav_b64: str,
    labeled_candidates: list[tuple[str, str]],
    category: str,
    reference_text: str = "",
) -> dict[str, Any]:
    model = validate_gemini_model(model)
    lines = [
        "You are an impartial audio judge evaluating dictation transcripts for a Danish/English developer.",
        f"Category: {category}. Listen directly to the audio clip first.",
    ]
    if reference_text:
        lines.append(f"Speaker-verified intended reference: {reference_text}")
    lines.append("Score each anonymized candidate (0-5 per criterion, higher is better):")
    lines.append("- meaning_fidelity: captures what the speaker meant to type")
    lines.append("- self_correction_accuracy: keeps final correction, drops withdrawn text")
    lines.append("- entity_and_code_accuracy: names, numbers, paths, CLI flags exact")
    lines.append("- language_and_codeswitch: preserves Danish/English accurately without translating")
    lines.append("- no_hallucination: never adds invented words or answers questions")
    lines.append("Candidates:")
    for label, text in labeled_candidates:
        lines.append(f"[{label}]: {text}")
    labels = [label for label, _ in labeled_candidates]
    return {
        "model": model,
        "store": False,
        "input": [
            {"type": "text", "text": "\n".join(lines)},
            {"type": "audio", "data": wav_b64, "mime_type": "audio/wav"},
        ],
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": {
                "type": "object",
                "properties": {
                    "winner": {"type": "string", "enum": labels},
                    "rationale": {"type": "string"},
                    "scores": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "label": {"type": "string", "enum": labels},
                                "meaning_fidelity": {"type": "number"},
                                "self_correction_accuracy": {"type": "number"},
                                "entity_and_code_accuracy": {"type": "number"},
                                "language_and_codeswitch": {"type": "number"},
                                "no_hallucination": {"type": "number"},
                                "overall": {"type": "number"},
                            },
                            "required": [
                                "label",
                                "meaning_fidelity",
                                "self_correction_accuracy",
                                "entity_and_code_accuracy",
                                "language_and_codeswitch",
                                "no_hallucination",
                                "overall",
                            ],
                        },
                    },
                },
                "required": ["winner", "rationale", "scores"],
            },
        },
    }


def _extract_interaction_text(resp: dict[str, Any]) -> str:
    if isinstance(resp.get("output_text"), str) and resp["output_text"]:
        return resp["output_text"]
    outputs = resp.get("outputs")
    if isinstance(outputs, list) and outputs:
        for item in reversed(outputs):
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                return item["text"]
    steps = resp.get("steps")
    if isinstance(steps, list):
        for step in reversed(steps):
            if isinstance(step, dict) and step.get("type") == "model_output":
                content = step.get("content")
                if isinstance(content, list):
                    parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                    joined = "".join(parts).strip()
                    if joined:
                        return joined
    raise ValueError(f"Could not extract output text from Gemini response keys: {sorted(resp.keys())}")


def call_gemini_interactions(payload: dict[str, Any], api_key: str, timeout: int = 90) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPSConnection(GEMINI_INTERACTIONS_HOST, timeout=timeout)
    try:
        conn.request(
            "POST",
            GEMINI_INTERACTIONS_PATH,
            body=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
        )
        resp = conn.getresponse()
        raw_bytes = resp.read()
        if resp.status >= 400:
            detail = raw_bytes.decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Gemini API HTTP {resp.status}: {detail}")
        raw = json.loads(raw_bytes.decode("utf-8"))
    finally:
        conn.close()
    text = _extract_interaction_text(raw)
    return json.loads(text)


DEFAULT_AGY_MODEL = "gemini-helium-medium"


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def parse_agy_json_output(stdout: str) -> dict[str, Any]:
    """Parse `agy --output-format json --json-schema ...` stdout envelope."""
    idx = stdout.find("{")
    if idx < 0:
        raise ValueError(f"No JSON object found in agy output: {stdout[:200]!r}")
    env = json.loads(stdout[idx:])
    if isinstance(env.get("structured_output"), dict):
        return env["structured_output"]
    resp = env.get("response")
    if isinstance(resp, str) and resp.strip():
        cleaned = _strip_code_fences(resp)
        j = cleaned.find("{")
        if j >= 0:
            return json.loads(cleaned[j:])
    raise ValueError(f"agy envelope missing structured_output/response: {sorted(env.keys())}")


def parse_vibe_json_output(stdout: str) -> dict[str, Any]:
    """Parse `vibe --output json` message list and extract final assistant JSON object."""
    idx = stdout.find("[")
    if idx < 0:
        raise ValueError(f"No JSON array found in vibe output: {stdout[:200]!r}")
    messages = json.loads(stdout[idx:])
    if not isinstance(messages, list):
        raise TypeError("Expected JSON array from vibe --output json")
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        parts: list[str] = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
        elif isinstance(content, str):
            parts.append(content)
        joined = _strip_code_fences("".join(parts))
        if not joined:
            continue
        j = joined.find("{")
        if j >= 0:
            return json.loads(joined[j:])
    raise ValueError("No assistant JSON payload found in vibe output")


def parse_candidates_arg(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [c.strip() for c in raw.split(",") if c.strip()]


def select_stratified_unverified(candidates: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Select `n` unverified clips stratified across short/medium/long durations,
    preferring newest clips within each stratum and skipping <0.8s clips."""
    usable = [c for c in candidates if float(c.get("duration_secs", 0.0)) >= 0.8]
    if n <= 0 or not usable:
        return []
    short = sorted([c for c in usable if c["duration_secs"] < 4.0], key=lambda x: x["id"], reverse=True)
    med = sorted([c for c in usable if 4.0 <= c["duration_secs"] < 12.0], key=lambda x: x["id"], reverse=True)
    long_c = sorted([c for c in usable if c["duration_secs"] >= 12.0], key=lambda x: x["id"], reverse=True)
    buckets = [short, med, long_c]
    picked: list[dict[str, Any]] = []
    idx = [0, 0, 0]
    while len(picked) < n:
        progressed = False
        for bi, b in enumerate(buckets):
            if idx[bi] < len(b) and len(picked) < n:
                picked.append(b[idx[bi]])
                idx[bi] += 1
                progressed = True
        if not progressed:
            break
    return picked


def resolve_backend(requested: str, for_audio: bool) -> str:
    req = requested.strip().lower()
    if req == "vibe" and for_audio:
        raise ValueError("vibe is a text-only CLI and cannot transcribe raw WAV audio; use --backend agy or gemini.")
    if req != "auto":
        return req
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return "gemini"
    if shutil.which("agy"):
        return "agy"
    if not for_audio and shutil.which("vibe"):
        return "vibe"
    return "offline"


def build_batch_draft_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "verbatim_ref": {"type": "string"},
                        "intended_ref": {"type": "string"},
                        "lang": {"type": "string", "enum": ["da", "en", "mix"]},
                    },
                    "required": ["id", "verbatim_ref", "intended_ref", "lang"],
                },
            }
        },
        "required": ["results"],
    }


def build_batch_judge_schema(labels: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "winner": {"type": "string", "enum": labels},
                        "rationale": {"type": "string"},
                        "scores": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string", "enum": labels},
                                    "meaning_fidelity": {"type": "number"},
                                    "self_correction_accuracy": {"type": "number"},
                                    "entity_and_code_accuracy": {"type": "number"},
                                    "language_and_codeswitch": {"type": "number"},
                                    "no_hallucination": {"type": "number"},
                                    "overall": {"type": "number"},
                                },
                                "required": [
                                    "label",
                                    "meaning_fidelity",
                                    "self_correction_accuracy",
                                    "entity_and_code_accuracy",
                                    "language_and_codeswitch",
                                    "no_hallucination",
                                    "overall",
                                ],
                            },
                        },
                    },
                    "required": ["id", "winner", "rationale", "scores"],
                },
            }
        },
        "required": ["results"],
    }


def call_agy_structured(
    prompt: str, schema: dict[str, Any], model: str, wav_paths: list[Path], timeout: int = 300
) -> dict[str, Any]:
    add_dirs: list[str] = []
    seen_dirs: set[str] = set()
    for wp in wav_paths:
        parent = str(wp.resolve().parent)
        if parent not in seen_dirs:
            seen_dirs.add(parent)
            add_dirs.extend(["--add-dir", parent])
    cmd = [
        "agy",
        "--model", model,
        "--disable-slash-commands",
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        *add_dirs,
        "--print", prompt,
    ]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise RuntimeError(f"agy exited {done.returncode}: {(done.stderr or done.stdout)[-400:]}")
    return parse_agy_json_output(done.stdout)


def call_vibe_structured(
    prompt: str, model: str | None, max_price: float, timeout: int = 180
) -> dict[str, Any]:
    cmd = [
        "vibe",
        "-p", prompt,
        "--output", "json",
        "--max-turns", "1",
        "--max-price", str(max_price),
        "--disabled-tools", "bash",
        "--disabled-tools", "write_file",
        "--disabled-tools", "search_replace",
    ]
    if model:
        cmd.extend(["--model", model])
    done = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise RuntimeError(f"vibe exited {done.returncode}: {(done.stderr or done.stdout)[-400:]}")
    return parse_vibe_json_output(done.stdout)


# --- model discovery ---------------------------------------------------------

def discover_asr_models(explicit: list[str] | None = None) -> list[tuple[str, Path]]:
    if explicit:
        out = []
        for item in explicit:
            if "=" in item:
                alias, p = item.split("=", 1)
                out.append((alias, Path(p).expanduser()))
            else:
                path = Path(item).expanduser()
                out.append((path.stem, path))
        return out

    found: list[tuple[str, Path]] = []
    seen: set[str] = set()
    speech_markers = ("parakeet", "pianissimo", "ekko", "ggml-")
    for base in (DEFAULT_MODELS_DIR, DEFAULT_MODELS_DIR / "speech"):
        if not base.is_dir():
            continue
        for p in sorted(base.iterdir()):
            if not p.is_file():
                continue
            low = p.name.lower()
            if not low.endswith((".gguf", ".bin")):
                continue
            if not any(m in low for m in speech_markers):
                continue
            if p.name not in seen:
                seen.add(p.name)
                found.append((p.stem, p))
    # Include Wave 14 factory winners if present
    for fname in ("da-en-turbo-r4-three-way-q5_0.bin", "da-en-turbo-r4-three-way-q4_k.bin"):
        fp = DEFAULT_FACTORY_MODELS_DIR / fname
        if fp.is_file() and fname not in seen:
            seen.add(fname)
            found.append((fp.stem, fp))
    return found


def discover_flow_models(explicit: list[str] | None = None) -> list[tuple[str, Path]]:
    if explicit:
        out = []
        for item in explicit:
            if "=" in item:
                alias, p = item.split("=", 1)
                out.append((alias, Path(p).expanduser()))
            else:
                path = Path(item).expanduser()
                out.append((path.stem, path))
        return out

    speech_markers = ("parakeet", "pianissimo", "ekko", "whisper", "edda", "mmproj", "dflash", "ggml-")
    found: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for base in (DEFAULT_MODELS_DIR, DEFAULT_MODELS_DIR / "cleanup", DEFAULT_MODELS_DIR / "flow"):
        if not base.is_dir():
            continue
        for p in sorted(base.iterdir()):
            if not p.is_file() or not p.name.lower().endswith(".gguf"):
                continue
            if any(m in p.name.lower() for m in speech_markers):
                continue
            if p.name not in seen:
                seen.add(p.name)
                found.append((p.stem, p))
    return found


def query_gpu_mem_mib(pid: int) -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=3,
        ).stdout
        vals = [int(l.split(",")[1].strip()) for l in out.splitlines() if l.startswith(f"{pid},")]
        return max(vals, default=0)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


# --- subcommands -------------------------------------------------------------

def cmd_record(args: argparse.Namespace) -> int:
    if not shutil.which("ffmpeg"):
        print("ffmpeg is required for recording.", file=sys.stderr)
        return 1
    calib = ensure_private_dir(Path(args.dir))
    clips_dir = ensure_private_dir(calib / "clips")
    manifest_path = calib / "manifest.jsonl"
    existing = {r["id"]: r for r in read_manifest(manifest_path)}

    prompts = stratify_prompts()
    for i in range(args.freeform):
        prompts.append({
            "id": f"free_{i+1:02d}",
            "split": "holdout" if i % 2 else "dev",
            "category": "mix",
            "lang": "mix",
            "prompt": "(Freeform: speak naturally in your own words — Danish, English, or mixed!)",
            "entities": [],
        })

    print(f"Calibration dir: {calib}")
    print(f"Total prompts: {len(prompts)} ({sum(1 for p in prompts if p['split']=='dev')} dev, "
          f"{sum(1 for p in prompts if p['split']=='holdout')} holdout)")
    print("Controls: [Enter] record / [Enter] stop | r=redo | p=play | s=skip | q=quit\n")

    for p in prompts:
        cid = p["id"]
        if cid in existing and not args.redo_all:
            continue
        wav_path = clips_dir / f"{cid}.wav"
        print(f"--- [{cid}] ({p['split']} / {p['category']}) ---")
        print(f"Read naturally:\n  {p['prompt']}")
        while True:
            cmd = input("[Enter]=record, s=skip, q=quit > ").strip().lower()
            if cmd == "q":
                write_manifest(manifest_path, list(existing.values()))
                print("Saved progress.")
                return 0
            if cmd == "s":
                break
            backend_args = (
                ["-f", "pulse", "-i", args.device or "default"]
                if not args.alsa
                else ["-f", "alsa", "-i", args.device or "default"]
            )
            ff_cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                *backend_args,
                "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                str(wav_path),
            ]
            proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
            input("  ● Recording… press [Enter] to stop > ")
            if proc.stdin:
                try:
                    proc.stdin.write(b"q\n")
                    proc.stdin.flush()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
            if not wav_path.is_file() or wav_path.stat().st_size < 1000:
                print("  Recording empty/failed; try again (or pass --alsa).")
                continue
            os.chmod(wav_path, 0o600)
            dur, peak_rms = wav_stats(wav_path)
            print(f"  Recorded {dur:.2f}s (peak_rms={peak_rms:.4f})")
            while True:
                after = input("  [Enter]=keep, r=redo, p=play, s=skip > ").strip().lower()
                if after == "p":
                    player = shutil.which("ffplay") or shutil.which("paplay") or shutil.which("aplay")
                    if player:
                        play_cmd = [player, "-nodisp", "-autoexit", "-loglevel", "error", str(wav_path)] if player.endswith("ffplay") else [player, str(wav_path)]
                        subprocess.run(play_cmd, check=False)
                    else:
                        print("  No audio player found (ffplay/paplay/aplay).")
                elif after in ("", "k"):
                    existing[cid] = {
                        "id": cid,
                        "wav": str(wav_path),
                        "sha256": sha256_file(wav_path),
                        "split": p["split"],
                        "category": p["category"],
                        "lang": p["lang"],
                        "prompt": p["prompt"],
                        "verbatim_ref": p["prompt"] if not cid.startswith("free_") else "",
                        "intended_ref": p.get("intended_hint") or (p["prompt"] if not cid.startswith("free_") else ""),
                        "taken_back": p.get("taken_back"),
                        "kept": p.get("kept"),
                        "entities": p.get("entities", []),
                        "duration_secs": round(dur, 3),
                        "peak_rms": round(peak_rms, 5),
                        "verified": False,
                    }
                    write_manifest(manifest_path, list(existing.values()))
                    break
                elif after in ("r", "s"):
                    break
            if after in ("", "k", "s"):
                break

    write_manifest(manifest_path, list(existing.values()))
    print(f"\nSaved {len(existing)} clips to {manifest_path}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    src = Path(args.source).expanduser()
    if not src.is_dir():
        print(f"No recordings directory: {src}", file=sys.stderr)
        return 1
    calib = ensure_private_dir(Path(args.dir))
    manifest_path = calib / "manifest.jsonl"
    rows = read_manifest(manifest_path)
    seen_sha = {r.get("sha256") for r in rows if r.get("sha256")}
    added = 0
    if args.sample_unverified and args.sample_unverified > 0:
        unverified_pool = []
        for wav in sorted(src.glob("*.wav")):
            if wav.stat().st_size < 4000:
                continue
            digest = sha256_file(wav)
            if digest in seen_sha:
                continue
            note_path = wav.with_suffix(".json")
            note = json.loads(note_path.read_text(encoding="utf-8")) if note_path.is_file() else {}
            if str(note.get("said", "")).strip():
                continue
            dur, peak_rms = wav_stats(wav)
            unverified_pool.append({
                "id": f"rec_{wav.stem}",
                "wav": str(wav.resolve()),
                "sha256": digest,
                "duration_secs": round(dur, 3),
                "peak_rms": round(float(note.get("peak_rms") or peak_rms), 5),
                "heard": str(note.get("heard", "")).strip(),
                "typed": str(note.get("typed", "")).strip(),
            })
        chosen = select_stratified_unverified(unverified_pool, args.sample_unverified)
        for item in chosen:
            lang = detect_text_lang(item["typed"] or item["heard"])
            rows.append({
                "id": item["id"],
                "wav": item["wav"],
                "sha256": item["sha256"],
                "split": deterministic_split(item["id"]),
                "category": lang,
                "lang": lang,
                "prompt": "",
                "verbatim_ref": "",
                "intended_ref": "",
                "heard_original": item["heard"],
                "entities": [],
                "duration_secs": item["duration_secs"],
                "peak_rms": item["peak_rms"],
                "verified": False,
            })
            seen_sha.add(item["sha256"])
            added += 1
        write_manifest(manifest_path, rows)
        print(f"Sampled {added} unverified clips (total {len(rows)}) into {manifest_path}")
        return 0

    for wav in sorted(src.glob("*.wav")):
        digest = sha256_file(wav)
        if digest in seen_sha:
            continue
        note_path = wav.with_suffix(".json")
        note = json.loads(note_path.read_text(encoding="utf-8")) if note_path.is_file() else {}
        cid = f"rec_{wav.stem}"
        dur, peak_rms = wav_stats(wav)
        said = str(note.get("said", "")).strip()
        if args.verified_only and not said:
            continue
        heard = str(note.get("heard", "")).strip()
        typed = str(note.get("typed", "")).strip()
        lang = detect_text_lang(said or typed or heard)
        rows.append({
            "id": cid,
            "wav": str(wav.resolve()),
            "sha256": digest,
            "split": deterministic_split(cid),
            "category": lang,
            "lang": lang,
            "prompt": "",
            "verbatim_ref": said,
            "intended_ref": said or typed,
            "heard_original": heard,
            "entities": [],
            "duration_secs": round(dur, 3),
            "peak_rms": round(float(note.get("peak_rms") or peak_rms), 5),
            "verified": bool(said),
        })
        seen_sha.add(digest)
        added += 1
    write_manifest(manifest_path, rows)
    print(f"Ingested {added} new clips (total {len(rows)}) into {manifest_path}")
    return 0


def cmd_draft_refs(args: argparse.Namespace) -> int:
    try:
        backend = resolve_backend(args.backend, for_audio=True)
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 2
    if backend == "offline":
        print("No audio-drafting backend available (set GEMINI_API_KEY or install `agy`).", file=sys.stderr)
        return 1
    calib = Path(args.dir)
    manifest_path = calib / "manifest.jsonl"
    rows = read_manifest(manifest_path)
    todo = [
        r for r in rows
        if (not r.get("verified") or args.overwrite)
        and (args.overwrite or not str(r.get("verbatim_ref", "")).strip())
        and Path(r["wav"]).is_file()
    ]
    if not todo:
        print("Nothing to draft.")
        return 0

    updated = 0
    if backend == "agy":
        model = args.model or DEFAULT_AGY_MODEL
        batch_size = max(1, args.batch_size)
        schema = build_batch_draft_schema()
        by_id = {r["id"]: r for r in rows}
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            wavs = [Path(r["wav"]) for r in batch]
            lines = [
                "Use read_file in parallel to listen directly to ALL of the following WAV speech clips.",
                "For each clip (they may contain Danish, English, Danish+English code-switching, self-corrections, or spoken code/CLI tokens), return:",
                "- id: exact clip id shown below",
                "- verbatim_ref: exact spoken words including fillers and self-corrections",
                "- intended_ref: what the speaker meant to type after removing fillers and applying self-corrections",
                "- lang: da, en, or mix",
                "Clips:",
            ]
            for r in batch:
                lines.append(f"- id={r['id']} path={r['wav']}")
            print(f"Drafting batch {start + 1}-{start + len(batch)}/{len(todo)} via agy ({model})…", flush=True)
            data = call_agy_structured("\n".join(lines), schema, model, wavs)
            for item in data.get("results", []):
                cid = str(item.get("id", ""))
                if cid not in by_id:
                    continue
                target = by_id[cid]
                target["verbatim_ref"] = str(item.get("verbatim_ref", "")).strip()
                target["intended_ref"] = str(item.get("intended_ref", "")).strip()
                lang = str(item.get("lang", target.get("lang", "mix"))).strip().lower()
                if lang in ("da", "en", "mix"):
                    target["lang"] = lang
                    target["category"] = lang
                target["drafted_by"] = f"agy:{model}"
                updated += 1
            write_manifest(manifest_path, rows)
        print(f"Drafted {updated} references via agy ({model}).")
        return 0

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("GEMINI_API_KEY is not set.", file=sys.stderr)
        return 1
    model = validate_gemini_model(args.model or DEFAULT_JUDGE_MODEL)
    for row in todo:
        wav = Path(row["wav"])
        wav_b64 = base64.b64encode(wav.read_bytes()).decode("ascii")
        payload = build_draft_ref_payload(model, wav_b64)
        print(f"Drafting reference for {row['id']} via {model}…")
        draft = call_gemini_interactions(payload, api_key)
        row["verbatim_ref"] = str(draft.get("verbatim_ref", "")).strip()
        row["intended_ref"] = str(draft.get("intended_ref", "")).strip()
        lang = str(draft.get("lang", row.get("lang", "mix"))).strip().lower()
        if lang in ("da", "en", "mix"):
            row["lang"] = lang
            row["category"] = lang
        row["drafted_by"] = model
        updated += 1
        write_manifest(manifest_path, rows)
    print(f"Drafted {updated} references. Verify them with `review`.")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    calib = Path(args.dir)
    manifest_path = calib / "manifest.jsonl"
    rows = read_manifest(manifest_path)
    if not rows:
        print("No clips in manifest yet.", file=sys.stderr)
        return 1
    for row in rows:
        if row.get("verified") and not args.all:
            continue
        print(f"\n[{row['id']}] ({row.get('split')}/{row.get('category')}) {row['wav']}")
        print(f"  Prompt:   {row.get('prompt', '')}")
        print(f"  Verbatim: {row.get('verbatim_ref', '')}")
        print(f"  Intended: {row.get('intended_ref', '')}")
        v = input("  Edit verbatim (Enter keeps, 's' skips, 'q' quits): ")
        if v.strip().lower() == "q":
            break
        if v.strip().lower() == "s":
            continue
        if v.strip():
            row["verbatim_ref"] = v.strip()
        i_val = input("  Edit intended (Enter keeps): ")
        if i_val.strip():
            row["intended_ref"] = i_val.strip()
        row["verified"] = True
        write_manifest(manifest_path, rows)
    print(f"Saved {manifest_path}")
    return 0


def _score_asr_outputs(rows: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    v_err = v_ref = i_err = i_ref = ent_hit = ent_tot = loops = 0
    latencies: list[float] = []
    tot_dur = 0.0
    right_confs: list[float] = []
    wrong_confs: list[float] = []
    per_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for row in rows:
        out = by_id.get(row["id"])
        if not out:
            continue
        text = str(out.get("text", ""))
        vref = str(row.get("verbatim_ref") or row.get("prompt") or "")
        iref = str(row.get("intended_ref") or vref)
        if vref:
            e, n = word_errors(vref, text)
            v_err += e
            v_ref += n
        if iref:
            e, n = word_errors(iref, text)
            i_err += e
            i_ref += n
            c = per_cat[row.get("category", "all")]
            c[0] += e
            c[1] += n
        eh, et = entity_hit_rate(row.get("entities", []), text)
        ent_hit += eh
        ent_tot += et
        if is_loop(text):
            loops += 1
        latencies.append(float(out.get("ms", 0.0)))
        tot_dur += float(row.get("duration_secs", 0.0))
        if out.get("words") and vref:
            cal = confidence_calibration(out["words"], vref)
            if cal["right_n"]:
                right_confs.append(float(cal["right_avg"]))
            if cal["wrong_n"]:
                wrong_confs.append(float(cal["wrong_avg"]))

    lat_sorted = sorted(latencies) or [0.0]
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))]
    wall_s = sum(latencies) / 1000.0
    return {
        "clips": len(latencies),
        "verbatim_wer": round(wer_percent(v_err, v_ref), 2),
        "intended_wer": round(wer_percent(i_err, i_ref), 2),
        "entity_pct": round(100.0 * ent_hit / ent_tot, 1) if ent_tot else 100.0,
        "loops": loops,
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "rtf": round(wall_s / tot_dur, 4) if tot_dur > 0 else 0.0,
        "conf_right": round(statistics.mean(right_confs), 3) if right_confs else None,
        "conf_wrong": round(statistics.mean(wrong_confs), 3) if wrong_confs else None,
        "by_category_wer": {k: round(wer_percent(v[0], v[1]), 2) for k, v in sorted(per_cat.items())},
    }


def _score_cleanup_outputs(
    rows: list[dict[str, Any]], by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    i_err = i_ref = ent_hit = ent_tot = tb_ok = tb_tot = rejects = skipped = 0
    latencies: list[float] = []
    per_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        out = by_id.get(row["id"])
        if not out:
            continue
        text = str(out.get("text", ""))
        iref = str(row.get("intended_ref") or row.get("verbatim_ref") or row.get("prompt") or "")
        if iref:
            e, n = word_errors(iref, text)
            i_err += e
            i_ref += n
            c = per_cat[row.get("category", "all")]
            c[0] += e
            c[1] += n
        eh, et = entity_hit_rate(row.get("entities", []), text)
        ent_hit += eh
        ent_tot += et
        tb = take_back_solved(row, text)
        if tb is not None:
            tb_tot += 1
            if tb:
                tb_ok += 1
        check = str(out.get("check", "ok"))
        if check not in ("ok", "accept", "accepted", "adaptive_skip", ""):
            rejects += 1
        if out.get("adaptive_skip"):
            skipped += 1
        latencies.append(float(out.get("ms", 0.0)))
    lat_sorted = sorted(latencies) or [0.0]
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))]
    return {
        "clips": len(latencies),
        "intended_wer": round(wer_percent(i_err, i_ref), 2),
        "entity_pct": round(100.0 * ent_hit / ent_tot, 1) if ent_tot else 100.0,
        "take_back_pct": round(100.0 * tb_ok / tb_tot, 1) if tb_tot else None,
        "rejects": rejects,
        "adaptive_skips": skipped,
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "by_category_wer": {k: round(wer_percent(v[0], v[1]), 2) for k, v in sorted(per_cat.items())},
    }


def _run_asr_model(paratype: str, model_path: Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    wavs = [row["wav"] for row in rows if Path(row["wav"]).is_file()]
    if not wavs:
        return {}
    lang = infer_asr_lang(model_path)
    cmd = [paratype, "transcribe", *wavs, "--model", str(model_path), "--lang", lang, "--words", "--json"]
    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{model_path.name} failed ({done.returncode}): {done.stderr[-300:]}")
    parsed = json.loads(done.stdout)
    by_wav = {str(Path(item["file"]).resolve()): item for item in parsed if "file" in item}
    return {
        row["id"]: by_wav[str(Path(row["wav"]).resolve())]
        for row in rows
        if str(Path(row["wav"]).resolve()) in by_wav
    }


def _run_cleanup_variant(
    paratype: str,
    model_path: Path,
    cases_file: Path,
    extra_flags: list[str],
    prompts_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], int]:
    cmd = [paratype, "clean", str(cases_file), "--model", str(model_path), *extra_flags]
    if prompts_path and prompts_path.is_file():
        cmd.extend(["--prompts", str(prompts_path)])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    by_id: dict[str, dict[str, Any]] = {}
    peak_mib = 0
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        by_id[item["id"]] = item
        peak_mib = max(peak_mib, query_gpu_mem_mib(proc.pid))
    stderr = proc.stderr.read() if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"{model_path.name} failed ({proc.returncode}): {stderr[-300:]}")
    return by_id, peak_mib


def cmd_bench(args: argparse.Namespace) -> int:
    calib = ensure_private_dir(Path(args.dir))
    rows = [
        r for r in read_manifest(calib / "manifest.jsonl")
        if str(r.get("intended_ref") or r.get("verbatim_ref") or "").strip()
    ]
    if not rows:
        print("No clips with reference text found. Run `record`, `ingest`, or `review` first.", file=sys.stderr)
        return 1
    paratype = find_paratype_bin(args.paratype)
    asr_models = discover_asr_models(args.asr)
    flow_models = discover_flow_models(args.flow)
    print(f"Benchmarking {len(asr_models)} ASR models and {len(flow_models)} Flow LLMs on {len(rows)} clips…")

    asr_results: dict[str, Any] = {}
    asr_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    for alias, path in asr_models:
        print(f"  [ASR] {alias} (lang={infer_asr_lang(path)})…", flush=True)
        try:
            outs = _run_asr_model(paratype, path, rows)
            asr_outputs[alias] = outs
            asr_results[alias] = {
                "path": str(path),
                "lang": infer_asr_lang(path),
                "arch": asr_architecture(path),
                "all": _score_asr_outputs(rows, outs),
                "dev": _score_asr_outputs([r for r in rows if r.get("split") == "dev"], outs),
                "holdout": _score_asr_outputs([r for r in rows if r.get("split") == "holdout"], outs),
            }
        except Exception as exc:  # noqa: BLE001
            print(f"    error: {exc}", file=sys.stderr)
            asr_results[alias] = {"path": str(path), "error": str(exc)}

    # Rank ASR models by dev intended WER (never holdout!)
    ranked_asr = sorted(
        [(k, v) for k, v in asr_results.items() if "dev" in v],
        key=lambda kv: kv[1]["dev"]["intended_wer"],
    )
    primary_asr = ranked_asr[0][0] if ranked_asr else None
    secondary_asr = select_cross_arch_secondary(ranked_asr)

    flow_results: dict[str, Any] = {}
    candidate_texts: dict[str, dict[str, str]] = {r["id"]: {} for r in rows}
    if primary_asr:
        for r in rows:
            if r["id"] in asr_outputs[primary_asr]:
                candidate_texts[r["id"]][f"raw:{primary_asr}"] = asr_outputs[primary_asr][r["id"]].get("text", "")

        variants: list[tuple[str, list[str], bool, Path | None]] = [
            ("standard", [], False, None),
            ("confidence_hints", ["--confidence-hints"], False, None),
            ("adaptive_gating", ["--adaptive-gating"], False, None),
            ("verify_diff", ["--verify", "diff"], False, None),
        ]
        if secondary_asr:
            variants.append(("dual_asr_consensus", ["--confidence-hints"], True, None))
        tuned_prompts = calib / "tuned/tuned_prompts.toml"
        if tuned_prompts.is_file():
            variants.append(("calibrated", ["--confidence-hints", "--adaptive-gating"], bool(secondary_asr), tuned_prompts))

        for flow_alias, flow_path in flow_models:
            for vname, flags, use_dual, prompts_file in variants:
                key = f"{flow_alias}__{vname}"
                print(f"  [Flow] {key}…", flush=True)
                cases = []
                for r in rows:
                    p_out = asr_outputs[primary_asr].get(r["id"])
                    if not p_out:
                        continue
                    hyps = [str(p_out.get("text", "")).strip()]
                    if use_dual and secondary_asr:
                        s_out = asr_outputs[secondary_asr].get(r["id"])
                        s_txt = str(s_out.get("text", "")).strip() if s_out else ""
                        if s_txt and s_txt.lower() != hyps[0].lower():
                            hyps.append(s_txt)
                    uncertain = [
                        str(w.get("w", "")).strip(".,!?;:\"'")
                        for w in p_out.get("words", [])
                        if float(w.get("conf", 1.0)) < 0.65
                    ][:8]
                    mode = "code" if r.get("category") == "code" else "clean"
                    langs = [r["lang"]] if r.get("lang") in ("da", "en") else ["da", "en"]
                    cases.append({
                        "id": r["id"],
                        "mode": mode,
                        "languages": langs,
                        "heard": hyps,
                        "uncertain": uncertain,
                        "avg_conf": p_out.get("avg_conf"),
                        "min_conf": p_out.get("min_conf"),
                    })
                with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
                    tmp_path = Path(tmp.name)
                    for c in cases:
                        tmp.write(json.dumps(c, ensure_ascii=False) + "\n")
                try:
                    outs, vram_mib = _run_cleanup_variant(paratype, flow_path, tmp_path, flags, prompts_file)
                    flow_results[key] = {
                        "flow": flow_alias,
                        "variant": vname,
                        "primary_asr": primary_asr,
                        "secondary_asr": secondary_asr if use_dual else None,
                        "vram_mib": vram_mib,
                        "all": _score_cleanup_outputs(rows, outs),
                        "dev": _score_cleanup_outputs([r for r in rows if r.get("split") == "dev"], outs),
                        "holdout": _score_cleanup_outputs([r for r in rows if r.get("split") == "holdout"], outs),
                    }
                    for cid, o in outs.items():
                        candidate_texts[cid][key] = str(o.get("text", ""))
                except Exception as exc:  # noqa: BLE001
                    print(f"    error: {exc}", file=sys.stderr)
                    flow_results[key] = {"flow": flow_alias, "variant": vname, "error": str(exc)}
                finally:
                    tmp_path.unlink(missing_ok=True)

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "primary_asr": primary_asr,
        "secondary_asr": secondary_asr,
        "asr": asr_results,
        "flow": flow_results,
        "asr_outputs": {k: {cid: {"text": v.get("text", ""), "avg_conf": v.get("avg_conf"), "min_conf": v.get("min_conf"), "words": v.get("words", [])} for cid, v in outs.items()} for k, outs in asr_outputs.items()},
        "candidate_texts": candidate_texts,
    }
    out_path = calib / "bench_results.json"
    write_private_json(out_path, payload)
    print(f"\nWrote {out_path}")
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    calib = Path(args.dir)
    bench_path = calib / "bench_results.json"
    if not bench_path.is_file():
        print("No bench_results.json found. Run `bench` first.", file=sys.stderr)
        return 1
    rows = read_manifest(calib / "manifest.jsonl")
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    cand_map: dict[str, dict[str, str]] = bench.get("candidate_texts", {})

    explicit_cands = parse_candidates_arg(args.candidates)
    if explicit_cands:
        selected = explicit_cands
    else:
        flow_ranked = sorted(
            [(k, v) for k, v in bench.get("flow", {}).items() if "dev" in v],
            key=lambda kv: kv[1]["dev"]["intended_wer"],
        )
        selected = []
        if bench.get("primary_asr"):
            selected.append(f"raw:{bench['primary_asr']}")
        selected.extend(k for k, _ in flow_ranked[: args.max_candidates])

    if args.offline_only:
        backend = "offline"
    else:
        backend = resolve_backend(args.backend, for_audio=False)

    if backend == "offline":
        print("No judge backend available — showing offline deterministic scorecard.")
        print("\n=== Selected Candidates (Dev / Holdout Intended WER) ===")
        for name in selected:
            stats = bench.get("flow", {}).get(name) or {}
            if stats and "dev" in stats:
                d, h = stats["dev"], stats["holdout"]
                print(f"  {name:<46} dev={d['intended_wer']:5.2f}%  holdout={h['intended_wer']:5.2f}%  p50={d['p50_ms']}ms")
            else:
                print(f"  {name}")
        return 0

    if backend == "agy":
        model = args.judge_model or DEFAULT_AGY_MODEL
    elif backend == "gemini":
        model = validate_gemini_model(args.judge_model or DEFAULT_JUDGE_MODEL)
    else:
        model = args.judge_model or "default"

    cache_dir = ensure_private_dir(calib / "judge_cache")
    wins: Counter[str] = Counter()
    score_sums: dict[str, list[float]] = defaultdict(list)
    crit_names = (
        "meaning_fidelity",
        "self_correction_accuracy",
        "entity_and_code_accuracy",
        "language_and_codeswitch",
        "no_hallucination",
    )
    crit_sums: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    # Prepare cache keys and blind shuffles
    pending: list[tuple[dict[str, Any], str, Path, list[tuple[str, str]], dict[str, str]]] = []
    cached_verdicts: list[dict[str, Any]] = []
    for row in rows:
        cid = row["id"]
        cands = {name: cand_map.get(cid, {}).get(name, "") for name in selected if name in cand_map.get(cid, {})}
        if len(cands) < 2:
            continue
        cache_key = hashlib.sha256(
            json.dumps({"backend": backend, "model": model, "cid": cid, "cands": cands}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        cache_file = cache_dir / f"{backend}-{cid}-{cache_key}.json"
        if cache_file.is_file():
            cached_verdicts.append(json.loads(cache_file.read_text(encoding="utf-8")))
        else:
            labeled, mapping = shuffle_blind_candidates(cands, seed=cache_key)
            pending.append((row, cache_key, cache_file, labeled, mapping))

    def _record_verdict(verdict: dict[str, Any]) -> None:
        if verdict.get("winner"):
            wins[verdict["winner"]] += 1
        for sys_name, sc in verdict.get("scores", {}).items():
            score_sums[sys_name].append(float(sc.get("overall", 0.0)))
            for cn in crit_names:
                if cn in sc:
                    crit_sums[sys_name][cn].append(float(sc[cn]))

    for v in cached_verdicts:
        _record_verdict(v)

    if pending and backend == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        for row, cache_key, cache_file, labeled, mapping in pending:
            wav = Path(row["wav"])
            if not wav.is_file():
                continue
            wav_b64 = base64.b64encode(wav.read_bytes()).decode("ascii")
            payload = build_judge_payload(
                model, wav_b64, labeled, str(row.get("category", "daily")), str(row.get("intended_ref", ""))
            )
            print(f"Judging {row['id']} ({len(labeled)} blind candidates) via gemini ({model})…", flush=True)
            raw_v = call_gemini_interactions(payload, api_key)
            verdict = {
                "id": row["id"],
                "backend": backend,
                "model": model,
                "winner": mapping.get(raw_v.get("winner", ""), ""),
                "rationale": raw_v.get("rationale", ""),
                "scores": {mapping[s["label"]]: s for s in raw_v.get("scores", []) if s.get("label") in mapping},
            }
            write_private_json(cache_file, verdict)
            _record_verdict(verdict)

    elif pending and backend in ("agy", "vibe"):
        batch_size = max(1, args.batch_size or (6 if backend == "agy" else 8))
        all_labels = [chr(ord("A") + i) for i in range(len(selected))]
        schema = build_batch_judge_schema(all_labels)
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            wavs = [Path(row["wav"]) for row, _, _, _, _ in batch if Path(row["wav"]).is_file()]
            if backend == "agy":
                lines = [
                    "You are an impartial audio judge evaluating dictation transcripts for a Danish/English developer.",
                    "First, call read_file in parallel on ALL WAV audio files listed below to listen directly to each clip.",
                    "For each clip, score EVERY anonymized candidate (0-5 per criterion, higher is better):",
                    "- meaning_fidelity: captures what the speaker meant to type",
                    "- self_correction_accuracy: keeps final correction, drops withdrawn text",
                    "- entity_and_code_accuracy: names, numbers, paths, CLI flags exact",
                    "- language_and_codeswitch: preserves Danish/English accurately without translating",
                    "- no_hallucination: never adds invented words or answers questions",
                    "- overall: holistic score 0-5 for pasting straight into an app",
                    "Return JSON with `results`, one object per clip id.",
                ]
            else:
                lines = [
                    "You are an impartial text judge evaluating dictation cleanup outputs for a Danish/English developer.",
                    "Compare each anonymized candidate against the reference transcript below (score 0-5 per criterion, higher is better):",
                    "- meaning_fidelity: preserves intended meaning (reward removing fillers/take-backs cleanly)",
                    "- self_correction_accuracy: keeps final correction, drops withdrawn text",
                    "- entity_and_code_accuracy: names, numbers, paths, CLI flags exact",
                    "- language_and_codeswitch: preserves Danish/English accurately without translating",
                    "- no_hallucination: never invents facts or answers questions",
                    "- overall: holistic score 0-5 for pasting straight into an app",
                    (
                        "Reply with ONLY valid JSON matching: "
                        '{"results":[{"id":"...","winner":"A","rationale":"...","scores":[{"label":"A","meaning_fidelity":5,"self_correction_accuracy":5,"entity_and_code_accuracy":5,"language_and_codeswitch":5,"no_hallucination":5,"overall":5}]}]}'
                    ),
                ]
            by_cid = {}
            for row, _ck, cache_file, labeled, mapping in batch:
                cid = row["id"]
                by_cid[cid] = (cache_file, mapping)
                ref_txt = str(row.get("intended_ref") or row.get("verbatim_ref") or "")
                lines.append(f"\n### CLIP id={cid} lang={row.get('category', 'mix')}")
                if backend == "agy":
                    lines.append(f"audio: {row['wav']}")
                if ref_txt:
                    lines.append(f"reference: {ref_txt}")
                for label, text in labeled:
                    lines.append(f"[{label}]: {text}")
            prompt = "\n".join(lines)
            print(f"Judging batch {start + 1}-{start + len(batch)}/{len(pending)} via {backend} ({model})…", flush=True)
            raw_batch = (
                call_agy_structured(prompt, schema, model, wavs)
                if backend == "agy"
                else call_vibe_structured(prompt, args.judge_model or None, args.max_price)
            )
            for item in raw_batch.get("results", []):
                cid = str(item.get("id", ""))
                if cid not in by_cid:
                    continue
                cache_file, mapping = by_cid[cid]
                verdict = {
                    "id": cid,
                    "backend": backend,
                    "model": model,
                    "winner": mapping.get(item.get("winner", ""), ""),
                    "rationale": item.get("rationale", ""),
                    "scores": {mapping[s["label"]]: s for s in item.get("scores", []) if s.get("label") in mapping},
                }
                write_private_json(cache_file, verdict)
                _record_verdict(verdict)

    summary = {
        "backend": backend,
        "judge_model": model,
        "clips_judged": sum(wins.values()),
        "wins": dict(wins.most_common()),
        "avg_overall": {k: round(statistics.mean(v), 3) for k, v in sorted(score_sums.items())},
        "avg_criteria": {
            sys_name: {cn: round(statistics.mean(vals), 3) for cn, vals in cmap.items()}
            for sys_name, cmap in sorted(crit_sums.items())
        },
    }
    write_private_json(calib / f"judge_results_{backend}.json", summary)
    write_private_json(calib / "judge_results.json", summary)
    print(f"\nWrote {calib / f'judge_results_{backend}.json'} ({summary['clips_judged']} clips)")
    for name, avg in sorted(summary["avg_overall"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {name:<46} avg={avg:.2f}/5  wins={wins.get(name, 0)}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    calib = Path(args.dir)
    rows = read_manifest(calib / "manifest.jsonl")
    bench = json.loads((calib / "bench_results.json").read_text(encoding="utf-8"))
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    holdout_rows = [r for r in rows if r.get("split") == "holdout"]
    primary_asr = bench.get("primary_asr")
    if not primary_asr:
        print("No primary ASR result in bench_results.json.", file=sys.stderr)
        return 1

    dev_enriched = []
    for r in dev_rows:
        out = bench.get("asr_outputs", {}).get(primary_asr, {}).get(r["id"], {})
        dev_enriched.append({**r, "heard": out.get("text", ""), "avg_conf": out.get("avg_conf"), "min_conf": out.get("min_conf")})

    # 1. Mine recurring confusion pairs strictly on dev
    confusions = extract_confusion_pairs(dev_enriched, min_count=1 if len(dev_enriched) < 20 else 2)
    replacements = [f"{h} => {r}" for h, r in confusions[:15]]
    vocab_terms = sorted({e for r in dev_rows for e in r.get("entities", []) if len(e) >= 2})[:40]

    # 2. Recommend noise gate from dev clip RMS
    rms_vals = sorted(float(r.get("peak_rms", 0.0)) for r in dev_rows if float(r.get("peak_rms", 0.0)) > 0)
    min_peak_rms = round(max(0.002, min(0.02, rms_vals[0] * 0.4)), 4) if rms_vals else 0.004

    # 3. Calibrate adaptive_min_conf on dev (pick lowest threshold where high-conf WER <= 5%)
    best_adaptive = 0.90
    for cand_t in (0.95, 0.92, 0.90, 0.87, 0.85, 0.82):
        sub = [d for d in dev_enriched if d.get("avg_conf") is not None and float(d["avg_conf"]) >= cand_t]
        if len(sub) >= 2:
            errs = sum(word_errors(str(d.get("intended_ref") or d.get("verbatim_ref") or ""), str(d["heard"]))[0] for d in sub)
            refs = sum(word_errors(str(d.get("intended_ref") or d.get("verbatim_ref") or ""), str(d["heard"]))[1] for d in sub)
            if wer_percent(errs, refs) <= 5.0:
                best_adaptive = cand_t

    tuned_dir = ensure_private_dir(calib / "tuned")
    flow_ranked = sorted(
        [(k, v) for k, v in bench.get("flow", {}).items() if "dev" in v],
        key=lambda kv: kv[1]["dev"]["intended_wer"],
    )
    winner_key = flow_ranked[0][0] if flow_ranked else ""
    winner = flow_ranked[0][1] if flow_ranked else {}

    overlay = "\n".join([
        "# Generated strictly from the dev split by scripts/calibrate_voice.py tune",
        f"min_peak_rms = {min_peak_rms}",
        "",
        "[flow]",
        f'vocabulary = {json.dumps(vocab_terms, ensure_ascii=False)}',
        f'replacements = {json.dumps(replacements, ensure_ascii=False)}',
        "confidence_hints = true",
        "low_conf_threshold = 0.65",
        "adaptive_gating = true",
        f"adaptive_min_conf = {best_adaptive}",
        f'secondary_asr_model = {json.dumps(bench.get("asr", {}).get(bench.get("secondary_asr") or "", {}).get("path", ""))}',
        "",
    ])
    write_private_text(tuned_dir / "tuned_overlay.toml", overlay)

    # Holdout gate report comparing raw primary ASR vs winning cleanup pipeline
    raw_h = bench["asr"][primary_asr]["holdout"]
    win_h = winner.get("holdout", raw_h)
    gate = holdout_gate_verdict(
        baseline_wer=float(raw_h["intended_wer"]),
        tuned_wer=float(win_h["intended_wer"]),
        baseline_entity=float(raw_h["entity_pct"]),
        tuned_entity=float(win_h["entity_pct"]),
    )

    lines = [
        "# Personal Voice Calibration Report",
        "",
        f"- **Generated:** {datetime.now(UTC).isoformat()}",
        f"- **Clips:** {len(rows)} ({len(dev_rows)} dev / {len(holdout_rows)} holdout)",
        f"- **Primary ASR (dev winner):** `{primary_asr}`",
        f"- **Secondary ASR (consensus):** `{bench.get('secondary_asr') or 'none'}`",
        f"- **Winning Flow Pipeline (dev):** `{winner_key or 'none'}`",
        f"- **Holdout Gate:** **{'PASS' if gate['passed'] else 'FAIL'}**",
        "",
        "## Holdout Comparison (untouched split)",
        "",
        "| System | Intended WER | Entity Recall |",
        "|---|---:|---:|",
        f"| Raw `{primary_asr}` | {raw_h['intended_wer']:.2f}% | {raw_h['entity_pct']:.1f}% |",
        f"| `{winner_key or 'none'}` | {win_h['intended_wer']:.2f}% | {win_h['entity_pct']:.1f}% |",
        "",
    ]
    if gate["reasons"]:
        lines.append("Gate notes: " + "; ".join(gate["reasons"]))
        lines.append("")
    lines.append("## ASR Models (Dev vs Holdout)")
    lines.append("")
    lines.append("| Model | Dev WER | Holdout WER | Entity | Loops | p50 ms | RTF |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name, info in bench.get("asr", {}).items():
        if "dev" not in info:
            lines.append(f"| `{name}` | error | - | - | - | - | - |")
            continue
        d, h = info["dev"], info["holdout"]
        lines.append(f"| `{name}` | {d['intended_wer']:.2f}% | {h['intended_wer']:.2f}% | {h['entity_pct']:.1f}% | {h['loops']} | {d['p50_ms']:.0f} | {d['rtf']:.3f} |")
    lines.append("")
    lines.append("## Tuned Parameters (from dev only)")
    lines.append(f"- `min_peak_rms = {min_peak_rms}`")
    lines.append(f"- `adaptive_min_conf = {best_adaptive}`")
    lines.append(f"- Mined replacement rules: {len(replacements)}")
    lines.append(f"- Vocabulary terms: {len(vocab_terms)}")
    write_private_text(calib / "report.md", "\n".join(lines) + "\n")
    print(f"Wrote {calib / 'report.md'} and {tuned_dir / 'tuned_overlay.toml'}")
    print(f"Holdout gate: {'PASS' if gate['passed'] else 'FAIL'}")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    if not args.yes:
        print("Refusing to modify ~/.config/paratype/ without --yes.", file=sys.stderr)
        return 2
    overlay_path = Path(args.dir) / "tuned/tuned_overlay.toml"
    if not overlay_path.is_file():
        print(f"Missing {overlay_path}. Run `tune` first.", file=sys.stderr)
        return 1
    cfg_path = DEFAULT_CONFIG_DIR / "config.toml"
    ensure_private_dir(DEFAULT_CONFIG_DIR)
    if cfg_path.is_file():
        shutil.copy2(cfg_path, cfg_path.with_suffix(".toml.bak"))
    print(f"Tuned settings ready at {overlay_path}")
    print("Review and merge the desired keys into ~/.config/paratype/config.toml (backup created), then restart Paratype.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paratype personal voice calibration and hybrid judge")
    p.add_argument("--dir", default=str(DEFAULT_CALIB_DIR), help="Private calibration workspace dir")
    sub = p.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Guided 25-clip calibration recorder")
    rec.add_argument("--device", default="", help="PulseAudio/ALSA input device")
    rec.add_argument("--alsa", action="store_true", help="Use ALSA instead of PulseAudio")
    rec.add_argument("--freeform", type=int, default=0, help="Extra freeform clips")
    rec.add_argument("--redo-all", action="store_true")
    rec.set_defaults(func=cmd_record)

    ing = sub.add_parser("ingest", help="Import existing WAVs from paratype recordings dir")
    ing.add_argument("--source", default=str(DEFAULT_RECORDINGS_DIR))
    ing.add_argument("--verified-only", action="store_true", help="Import only clips with non-empty `said` text")
    ing.add_argument("--sample-unverified", type=int, default=0, help="Stratified sample of N unverified clips")
    ing.set_defaults(func=cmd_ingest)

    dr = sub.add_parser("draft-refs", help="Opt-in audio draft of references (gemini or agy)")
    dr.add_argument("--backend", choices=["auto", "gemini", "agy", "vibe"], default="auto")
    dr.add_argument("--model", default="")
    dr.add_argument("--batch-size", type=int, default=6)
    dr.add_argument("--overwrite", action="store_true")
    dr.set_defaults(func=cmd_draft_refs)

    rev = sub.add_parser("review", help="Interactive terminal review of reference transcripts")
    rev.add_argument("--all", action="store_true")
    rev.set_defaults(func=cmd_review)

    bn = sub.add_parser("bench", help="Benchmark cached ASR x Flow x cooperation matrix")
    bn.add_argument("--paratype", default=None)
    bn.add_argument("--asr", action="append", help="Override ASR model (ALIAS=PATH or PATH)")
    bn.add_argument("--flow", action="append", help="Override Flow model (ALIAS=PATH or PATH)")
    bn.set_defaults(func=cmd_bench)

    jd = sub.add_parser("judge", help="Blind shuffled judge (gemini, agy audio, vibe text, or --offline-only)")
    jd.add_argument("--backend", choices=["auto", "gemini", "agy", "vibe"], default="auto")
    jd.add_argument("--judge-model", default="")
    jd.add_argument("--max-candidates", type=int, default=4)
    jd.add_argument("--candidates", default="", help="Comma-separated candidate keys to judge head-to-head")
    jd.add_argument("--batch-size", type=int, default=0)
    jd.add_argument("--max-price", type=float, default=0.30, help="Budget cap in USD for vibe backend")
    jd.add_argument("--offline-only", action="store_true")
    jd.set_defaults(func=cmd_judge)

    tn = sub.add_parser("tune", help="Fit parameters on dev split and gate untouched holdout")
    tn.set_defaults(func=cmd_tune)

    ap = sub.add_parser("apply", help="Back up config and prepare applying tuned settings")
    ap.add_argument("--yes", action="store_true")
    ap.set_defaults(func=cmd_apply)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
