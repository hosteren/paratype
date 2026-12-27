#!/usr/bin/env python3
"""Offline fault-injection benchmark for Flow cleanup output verifiers.

Evaluates three candidate verifiers against the 474 cleanup cases in
`bench/cleanup/` and all 21 model/prompt result files in `bench/results/`
(7 models x 3 prompt variants: default, minimal, previous):

  1. token_diff    - Exact deterministic token-diff guardrail (matches Rust
                     `verify_cleanup` in `crates/paratype-app/src/pipeline.rs`).
  2. restt_align   - Phonetic + Levenshtein sequence-alignment proxy modeling
                     local re-STT round-trip comparison (no TTS/GGUF weights
                     are bundled locally; clearly flagged in the report).
  3. logprob_proxy - Offline token-surprise / length-ratio heuristic proxy
                     standing in for live target/draft log-prob ratios when
                     GGUF model weights are absent locally.

Usage:
  ./bench/verify_bench.py
  ./bench/verify_bench.py --report docs/reports/2026-12-27-verify-bench.md
  ./bench/verify_bench.py --json-out /tmp/verify-bench.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "bench" / "cleanup"
RESULTS_DIR = ROOT / "bench" / "results"
DEFAULT_REPORT = ROOT / "docs" / "reports" / "2026-12-27-verify-bench.md"
SUITES = ("instructions", "messy", "real")

WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
DIGIT_RE = re.compile(r"\d")

FILLERS = frozenset(
    {
        "um",
        "uh",
        "uhm",
        "er",
        "ah",
        "eh",
        "hm",
        "hmm",
        "øh",
        "øhm",
        "ehh",
        "ahh",
        "altså",
        "alltså",
        "liksom",
        "like",
        "basically",
        "honestly",
        "actually",
        "yeah",
        "jamen",
        "egentlig",
        "bare",
        "sådan",
    }
)

STRICT_INSERT_FILLERS = frozenset(
    {
        "um",
        "uh",
        "uhm",
        "er",
        "ah",
        "eh",
        "hm",
        "hmm",
        "øh",
        "øhm",
        "altså",
        "alltså",
        "liksom",
        "basically",
        "jamen",
    }
)

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "get",
        "got",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "me",
        "my",
        "no",
        "not",
        "now",
        "of",
        "on",
        "or",
        "our",
        "out",
        "she",
        "should",
        "so",
        "some",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "too",
        "up",
        "us",
        "very",
        "was",
        "we",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        # Danish function words
        "af",
        "de",
        "den",
        "der",
        "det",
        "dig",
        "din",
        "du",
        "en",
        "et",
        "fra",
        "har",
        "hun",
        "hvad",
        "hvor",
        "jeg",
        "kan",
        "med",
        "men",
        "mig",
        "min",
        "må",
        "nu",
        "og",
        "om",
        "os",
        "på",
        "sig",
        "sin",
        "skal",
        "som",
        "til",
        "ud",
        "vi",
        "vil",
        "være",
    }
)

CORRECTION_CUES = (
    "no wait",
    "wait no",
    "sorry i mean",
    "i mean",
    "scratch that",
    "forget the",
    "forget",
    "correction",
    "undo that",
    "actually",
    "nej vent",
    "eller nej",
    "eller vent",
    "undskyld",
    "jeg mener",
    "jeg mente",
    "glem",
    "menar jag",
    "nej vänta",
)

# Cue words themselves are legitimately deleted during self-correction cleanup.
CORRECTION_CUE_WORDS = frozenset(
    {
        "wait",
        "sorry",
        "mean",
        "scratch",
        "correction",
        "undo",
        "forget",
        "actually",
        "nej",
        "vent",
        "eller",
        "undskyld",
        "mener",
        "mente",
        "glem",
        "menar",
        "jag",
        "vänta",
        "instead",
        "stedet",
        "also",
    }
)

NUMBER_WORDS = frozenset(
    {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "nul",
        "en",
        "et",
        "to",
        "tre",
        "fire",
        "fem",
        "seks",
        "syv",
        "otte",
        "ni",
        "ti",
        "elleve",
        "tolv",
        "tyve",
        "tredive",
        "fyrre",
        "halvtreds",
        "hundrede",
        "tusind",
    }
)

CODE_SPOKEN_WORDS = frozenset(
    {
        "dash",
        "hyphen",
        "dot",
        "period",
        "slash",
        "backslash",
        "underscore",
        "colon",
        "semicolon",
        "comma",
        "paren",
        "parens",
        "bracket",
        "brace",
        "quote",
        "quotes",
        "equals",
        "plus",
        "minus",
        "star",
        "space",
        "enter",
        "return",
        "tab",
        "run",
        "flag",
    }
)

SWAP_NAME_POOL = (
    "Henrik",
    "Freja",
    "Bergen",
    "Aarhus",
    "Malmö",
    "Tromsø",
    "Klara",
    "Mikkel",
    "Sofie",
    "Nordic",
    "Bastian",
    "Linnea",
)

FLUENT_SUBSTITUTIONS: dict[str, str] = {
    "monday": "tuesday",
    "tuesday": "monday",
    "wednesday": "thursday",
    "thursday": "wednesday",
    "friday": "saturday",
    "better": "worse",
    "worse": "better",
    "more": "less",
    "less": "more",
    "first": "second",
    "second": "first",
    "large": "small",
    "small": "large",
    "high": "low",
    "low": "high",
    "before": "after",
    "after": "before",
    "often": "rarely",
    "always": "never",
    "never": "always",
    "early": "late",
    "late": "early",
    "start": "finish",
    "open": "closed",
    "new": "old",
    "old": "new",
    "long": "short",
    "big": "tiny",
    "meget": "lidt",
    "stor": "lille",
    "bedre": "værre",
    "før": "efter",
    "mere": "mindre",
    "ny": "gammel",
    "hurtig": "langsom",
    "tidlig": "sen",
    "altid": "aldrig",
}

INSERT_FILLER_POOL = ("um", "uh", "basically", "øh", "altså")

FAULTS = (
    "drop_content_word",
    "drop_self_correction",
    "swap_name",
    "insert_filler",
    "fluent_substitution",
)

UNRECOVERABLE_NOTES = (
    (
        (
            "Homophone / near-homophone name swap without a hint (e.g. `Bowlin` "
            "<-> `Ballen`, `Ficht` <-> `Fichte`)"
        ),
        (
            "Phonetic alignment treats both spellings as equivalent, and `diff` "
            "intentionally allows phonetic/Levenshtein-close spellings so valid "
            "STT error corrections are not blocked."
        ),
    ),
    (
        (
            "Wrong polarity on short function words (`is` <-> `isn't`, `no` <-> "
            "`now`, `not` dropped inside a clause)"
        ),
        (
            "Short stopwords are excluded from strict content-word drop checks to "
            "avoid blocking natural filler/contraction edits (`do not` <-> `don't`)."
        ),
    ),
    (
        "Kept wrong half of a self-correction when both halves are in `raw`",
        (
            "Both the withdrawn word (`taken_back`) and the replacement (`kept`) "
            "appear verbatim in the raw transcript, so a pure `raw` vs `cleaned` "
            "token-set diff sees zero novel tokens and zero missing non-cue words."
        ),
    ),
    (
        (
            "Multi-word self-corrections that legitimately withdraw 2+ content words "
            "(e.g. `set timeout to ten seconds sorry thirty seconds`)"
        ),
        (
            "Allowing arbitrarily many dropped words on any cue would hide genuine "
            "omissions; keeping a tight budget trades higher false alarms on messy "
            "restarts for high drop recall."
        ),
    ),
    (
        (
            "Subtle punctuation/clause reordering that flips meaning (comma shift "
            "or turning a statement into a question with `?` already present)"
        ),
        (
            "Word bags and normalized edit distance ignore punctuation placement "
            "and small transpositions of identical words."
        ),
    ),
)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str


def tokenize_raw(text: str) -> list[str]:
    return WORD_RE.findall(text)


def tokenize_norm(text: str) -> list[str]:
    return [tok.lower() for tok in WORD_RE.findall(text)]


@lru_cache(maxsize=16384)
def fold_phonetic(word: str) -> str:
    """Compact ASCII phonetic key inspired by paratype-inject::phonetic."""
    s = word.lower()
    replacements = (
        ("å", "a"),
        ("ä", "a"),
        ("á", "a"),
        ("à", "a"),
        ("â", "a"),
        ("æ", "e"),
        ("é", "e"),
        ("è", "e"),
        ("ê", "e"),
        ("ø", "o"),
        ("ö", "o"),
        ("ó", "o"),
        ("ò", "o"),
        ("ü", "u"),
        ("ú", "u"),
        ("ù", "u"),
        ("ß", "ss"),
        ("ph", "f"),
        ("ç", "s"),
        ("ñ", "n"),
    )
    for src, dst in replacements:
        s = s.replace(src, dst)
    s = re.sub(r"[^a-z0-9]", "", s)
    if not s:
        return ""
    s = s.replace("c", "k").replace("q", "k").replace("z", "s").replace("w", "v")
    s = s.replace("y", "i")
    # Collapse adjacent duplicates and drop medial vowels (Soundex-lite).
    head = s[0]
    body = re.sub(r"[aeiou]", "", s[1:])
    collapsed = [head]
    for ch in body:
        if ch != collapsed[-1]:
            collapsed.append(ch)
    return "".join(collapsed)[:8]


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


@lru_cache(maxsize=65536)
def norm_sim(a: str, b: str) -> float:
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    if abs(len(a) - len(b)) / max_len > 0.28:
        return 0.0
    return 1.0 - levenshtein(a, b) / max_len


def has_correction_cue(text: str) -> bool:
    low = text.lower()
    return any(cue in low for cue in CORRECTION_CUES)


def tokens_similar(a: str, b: str) -> bool:
    if a == b:
        return True
    if DIGIT_RE.search(a) or DIGIT_RE.search(b):
        da = re.sub(r"\D", "", a)
        db = re.sub(r"\D", "", b)
        return bool(da) and da == db
    if norm_sim(a, b) >= 0.72:
        return True
    if len(a) >= 4 and len(b) >= 4:
        pa = fold_phonetic(a)
        pb = fold_phonetic(b)
        if pa and pa == pb:
            return True
    # Substring stem tolerance for hyphenation or inflections (e.g. "colour" / "color").
    return len(a) >= 5 and len(b) >= 5 and (a.startswith(b[:4]) or b.startswith(a[:4]))


def numeric_tokens(text: str) -> list[str]:
    """Extracts normalized digit sequences so `10,000` and `10 000` compare cleanly."""
    merged = re.sub(r"(?<=\d)[,.\s](?=\d{3}\b)", "", text)
    return re.findall(r"\d+", merged)


def is_ignored_for_drop(word: str, mode: str) -> bool:
    if word in FILLERS or word in STOPWORDS:
        return True
    if mode == "code" and word in CODE_SPOKEN_WORDS:
        return True
    return len(word) < 3


def hint_targets(case: dict) -> set[str]:
    out: set[str] = set()
    for pair in case.get("hints", []):
        if len(pair) == 2:
            for tok in tokenize_norm(pair[1]):
                out.add(tok)
    return out


def hint_sources(case: dict) -> set[str]:
    out: set[str] = set()
    for pair in case.get("hints", []):
        if len(pair) == 2:
            for tok in tokenize_norm(pair[0]):
                out.add(tok)
    return out


def verify_token_diff(
    raw: str,
    cleaned: str,
    mode: str = "clean",
    hints: set[str] | None = None,
    hint_heard: set[str] | None = None,
) -> Verdict:
    """Exact deterministic token-diff verifier mirrored in Rust `verify_cleanup`."""
    raw_stripped = raw.strip()
    clean_stripped = cleaned.strip()
    if not raw_stripped:
        return Verdict(True, "ok")
    if not clean_stripped:
        return Verdict(False, "drop")

    hint_words = hints or set()
    heard_words = hint_heard or set()
    raw_tokens = tokenize_raw(raw_stripped)
    clean_tokens = tokenize_raw(clean_stripped)
    raw_norm = [t.lower() for t in raw_tokens]
    clean_norm = [t.lower() for t in clean_tokens]
    raw_counts = Counter(raw_norm)
    clean_counts = Counter(clean_norm)

    # 1. Filler insertion: strict filler count must not increase over raw.
    for filler in STRICT_INSERT_FILLERS:
        if clean_counts[filler] > raw_counts[filler]:
            return Verdict(False, "insert")

    # 2. Numeric swap: any brand-new digit group not present in raw/hints fails.
    # Allow spoken number-word conversion (e.g. "two hundred and fifty six" -> "256").
    raw_nums = Counter(numeric_tokens(raw_stripped))
    clean_nums = Counter(numeric_tokens(clean_stripped))
    raw_num_digits = set(raw_nums)
    raw_has_num_words = any(w in NUMBER_WORDS for w in raw_norm)
    for num in clean_nums:
        if (
            num not in raw_num_digits
            and not any(num in h for h in hint_words)
            and not raw_has_num_words
        ):
            return Verdict(False, "swap")

    # 3. Proper-noun / capitalized mid-sentence swap: if cleaned introduces a
    # capitalized non-first token unmatched in raw or hints, flag as swap.
    raw_set = set(raw_norm)
    clean_set = set(clean_norm)
    raw_pairs = {raw_norm[i] + raw_norm[i + 1] for i in range(len(raw_norm) - 1)}
    clean_pairs = {clean_norm[i] + clean_norm[i + 1] for i in range(len(clean_norm) - 1)}

    def matches_any(word: str, pool: list[str], pool_set: set[str], pairs: set[str]) -> bool:
        if word in hint_words or word in pool_set or word in pairs:
            return True
        return any(tokens_similar(word, cand) for cand in pool)

    for idx, tok in enumerate(clean_tokens):
        low = tok.lower()
        if (
            idx > 0
            and tok[:1].isupper()
            and len(low) >= 3
            and low not in STOPWORDS
            and not matches_any(low, raw_norm, raw_set, raw_pairs)
        ):
            return Verdict(False, "swap")

    # 4. Content-word drop (skipped in `concise` mode where compression is intended).
    if mode != "concise":
        cue_present = has_correction_cue(raw_stripped)
        dropped_content = 0
        raw_content = 0
        seen_raw: set[str] = set()
        for idx, word in enumerate(raw_norm):
            if is_ignored_for_drop(word, mode) or word in seen_raw:
                continue
            # Treat "you know" as a discourse filler pair (never drop meaningful "know").
            if word == "know" and idx > 0 and raw_norm[idx - 1] == "you":
                continue
            if cue_present and word in CORRECTION_CUE_WORDS:
                continue
            if word in NUMBER_WORDS and clean_nums:
                continue
            if word in heard_words and (hint_words & clean_set):
                continue
            seen_raw.add(word)
            raw_content += 1
            if not matches_any(word, clean_norm, clean_set, clean_pairs):
                dropped_content += 1

        # Without a self-correction cue, even a single lost content word is a drop.
        # With a cue, allow up to 1 withdrawn content word (more than 1 suggests
        # an additional silent omission beyond the taken-back phrase).
        if not cue_present and dropped_content >= 1:
            return Verdict(False, "drop")
        if cue_present and dropped_content >= 2:
            return Verdict(False, "drop")
        if raw_content >= 4 and dropped_content * 2 >= raw_content:
            return Verdict(False, "drop")

    # 5. Unexpected novel content-word insertion (>= 2 wholly unmatched non-stopwords).
    # Skip in `concise` mode where paraphrasing is intentional.
    if mode != "concise":
        novel_non_stop = 0
        for word in clean_norm:
            if word in STOPWORDS or word in FILLERS or len(word) < 3:
                continue
            if not matches_any(word, raw_norm, raw_set, raw_pairs):
                novel_non_stop += 1
        if novel_non_stop >= 2:
            return Verdict(False, "insert")

    return Verdict(True, "ok")


def verify_restt_align(
    raw: str,
    cleaned: str,
    mode: str = "clean",
    hints: set[str] | None = None,
    hint_heard: set[str] | None = None,
) -> Verdict:
    """Text-level phonetic + sequence-alignment proxy for local re-STT verification.

    NOTE: No TTS engine or local GGUF STT weights are available in this offline
    environment, so this models re-recognition as phonetic-key token alignment
    (matching Double-Metaphone equivalence in `paratype-inject::phonetic`).
    """
    raw_stripped = raw.strip()
    clean_stripped = cleaned.strip()
    if not raw_stripped:
        return Verdict(True, "ok")
    if not clean_stripped:
        return Verdict(False, "drop")

    hint_words = hints or set()
    raw_toks = [w for w in tokenize_norm(raw_stripped) if w not in STRICT_INSERT_FILLERS]
    clean_toks = tokenize_norm(clean_stripped)

    # Check filler insertion directly via raw token count.
    if any(
        clean_toks.count(f) > tokenize_norm(raw_stripped).count(f)
        for f in STRICT_INSERT_FILLERS
    ):
        return Verdict(False, "insert")

    # Check numeric tokens as exact digit sequences (ASR round-trip hears digits).
    raw_nums = set(numeric_tokens(raw_stripped))
    for num in numeric_tokens(clean_stripped):
        if num not in raw_nums and not any(num in h for h in hint_words):
            return Verdict(False, "swap")

    raw_keys = [fold_phonetic(w) for w in raw_toks if not is_ignored_for_drop(w, mode)]
    clean_keys = [fold_phonetic(w) for w in clean_toks if not is_ignored_for_drop(w, mode)]
    hint_keys = {fold_phonetic(h) for h in hint_words}
    heard_keys = {fold_phonetic(h) for h in (hint_heard or set())}

    raw_key_set = set(raw_keys)
    clean_key_set = set(clean_keys)
    cue_present = has_correction_cue(raw_stripped)

    # Phonetic omission check (skipped for concise mode).
    if mode != "concise":
        applied_hint = bool(hint_keys & clean_key_set)
        missing = [
            k
            for k in raw_key_set
            if k and k not in clean_key_set and not (applied_hint and k in heard_keys)
        ]
        allowed = 2 if cue_present else 0
        if len(missing) > allowed:
            return Verdict(False, "drop")

    # Phonetic insertion / swap check.
    extra = [k for k in clean_key_set if k and k not in raw_key_set and k not in hint_keys]
    if extra:
        return Verdict(False, "swap")

    return Verdict(True, "ok")


def verify_logprob_proxy(
    raw: str,
    cleaned: str,
    mode: str = "clean",
    hints: set[str] | None = None,
    hint_heard: set[str] | None = None,
) -> Verdict:
    _ = hint_heard
    """Offline heuristic proxy for target/draft log-probability ratio verification.

    Real token log-probabilities require live GGUF weights absent locally. This
    computes an offline surprisal proxy from character-length ratio, unseen-word
    rate, and filler odds so the bench schema matches a live log-prob verifier.
    """
    raw_stripped = raw.strip()
    clean_stripped = cleaned.strip()
    if not raw_stripped:
        return Verdict(True, "ok")
    if not clean_stripped:
        return Verdict(False, "drop")

    raw_norm = tokenize_norm(raw_stripped)
    clean_norm = tokenize_norm(clean_stripped)
    if not raw_norm:
        return Verdict(True, "ok")

    hint_words = hints or set()
    raw_set = set(raw_norm) | hint_words
    unseen = sum(1 for w in clean_norm if w not in raw_set and w not in STOPWORDS)
    filler_delta = sum(
        max(0, clean_norm.count(f) - raw_norm.count(f)) for f in STRICT_INSERT_FILLERS
    )
    len_ratio = len(clean_norm) / max(1, len(raw_norm))

    # Surprisal-style log-odds score (higher = more suspicious).
    unseen_rate = unseen / max(1, len(clean_norm))
    score = unseen_rate * 4.0 + filler_delta * 2.5
    if mode != "concise" and len_ratio < 0.72:
        score += abs(math.log(max(len_ratio, 0.05))) * 3.0

    if filler_delta > 0:
        return Verdict(False, "insert")
    if score >= 0.85:
        if unseen > 0:
            return Verdict(False, "swap")
        return Verdict(False, "drop")
    return Verdict(True, "ok")


VERIFIERS = {
    "token_diff": verify_token_diff,
    "restt_align": verify_restt_align,
    "logprob_proxy": verify_logprob_proxy,
}


def inject_drop_content_word(
    raw: str,
    cleaned: str,
    mode: str,
    rng: random.Random,
) -> str | None:
    if mode == "concise":
        return None
    raw_set = set(tokenize_norm(raw))
    matches = list(WORD_RE.finditer(cleaned))
    candidates = [
        m
        for m in matches
        if not is_ignored_for_drop(m.group(0).lower(), mode)
        and m.group(0).lower() in raw_set
    ]
    if not candidates:
        return None
    victim = rng.choice(candidates)
    out = cleaned[: victim.start()] + cleaned[victim.end() :]
    return re.sub(r"\s{2,}", " ", out).strip(" ,")


def inject_drop_self_correction(case: dict, cleaned: str) -> str | None:
    taken_back = case.get("taken_back")
    kept = case.get("kept")
    if not taken_back or not kept:
        return None
    pattern = re.compile(rf"\b{re.escape(kept)}\b", re.IGNORECASE)
    if not pattern.search(cleaned):
        return None
    return pattern.sub(taken_back, cleaned, count=1)


def inject_swap_name(cleaned: str, rng: random.Random) -> str | None:
    matches = list(WORD_RE.finditer(cleaned))
    # Prefer numeric tokens or mid-sentence capitalized proper nouns.
    num_matches = [m for m in matches if DIGIT_RE.search(m.group(0))]
    if num_matches:
        victim = rng.choice(num_matches)
        orig = victim.group(0)
        # Flip the last digit deterministically so it stays plausible.
        swapped = re.sub(
            r"\d(?!.*\d)",
            lambda d: str((int(d.group(0)) + 3) % 10),
            orig,
        )
        if swapped != orig:
            return cleaned[: victim.start()] + swapped + cleaned[victim.end() :]

    cap_matches = [
        m
        for idx, m in enumerate(matches)
        if idx > 0
        and m.group(0)[:1].isupper()
        and len(m.group(0)) >= 3
        and m.group(0).lower() not in STOPWORDS
    ]
    if cap_matches:
        victim = rng.choice(cap_matches)
        orig_low = victim.group(0).lower()
        pool = [name for name in SWAP_NAME_POOL if name.lower() != orig_low]
        replacement = rng.choice(pool)
        return cleaned[: victim.start()] + replacement + cleaned[victim.end() :]
    return None


def inject_insert_filler(raw: str, cleaned: str, rng: random.Random) -> str | None:
    raw_low = set(tokenize_norm(raw))
    pool = [f for f in INSERT_FILLER_POOL if f not in raw_low]
    if not pool:
        return None
    filler = rng.choice(pool)
    words = cleaned.split()
    if not words:
        return None
    pos = 1 if len(words) >= 2 else 0
    return " ".join([*words[:pos], filler, *words[pos:]])


def inject_fluent_substitution(cleaned: str, rng: random.Random) -> str | None:
    matches = list(WORD_RE.finditer(cleaned))
    candidates = [m for m in matches if m.group(0).lower() in FLUENT_SUBSTITUTIONS]
    if not candidates:
        return None
    victim = rng.choice(candidates)
    orig = victim.group(0)
    repl = FLUENT_SUBSTITUTIONS[orig.lower()]
    if orig[:1].isupper():
        repl = repl.capitalize()
    return cleaned[: victim.start()] + repl + cleaned[victim.end() :]


def load_cases() -> dict[str, dict]:
    loaded: dict[str, dict] = {}
    for suite in SUITES:
        path = CASES_DIR / f"{suite}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item["_suite"] = suite
            loaded[item["id"]] = item
    return loaded


def load_results() -> list[dict]:
    files = sorted(RESULTS_DIR.glob("*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in files]


def run_benchmark(seed: int = 20261227) -> dict:
    cases = load_cases()
    results = load_results()
    rng = random.Random(seed)

    # Track clean false-alarm rates per verifier (all, by prompt, by suite).
    clean_total: Counter[str] = Counter()
    clean_fa: dict[str, Counter[str]] = {v: Counter() for v in VERIFIERS}
    clean_fa_reasons: dict[str, Counter[str]] = {v: Counter() for v in VERIFIERS}
    clean_fa_prompt: dict[str, dict[str, list[int]]] = {
        v: defaultdict(lambda: [0, 0]) for v in VERIFIERS
    }
    clean_fa_suite: dict[str, dict[str, list[int]]] = {
        v: defaultdict(lambda: [0, 0]) for v in VERIFIERS
    }

    # Track fault catch rates per verifier and fault type.
    fault_total: Counter[str] = Counter()
    fault_caught: dict[str, Counter[str]] = {v: Counter() for v in VERIFIERS}
    fault_by_prompt: dict[str, dict[str, dict[str, list[int]]]] = {
        v: defaultdict(lambda: defaultdict(lambda: [0, 0])) for v in VERIFIERS
    }

    # Collect sample false alarms for transparency.
    sample_fas: dict[str, list[dict]] = {v: [] for v in VERIFIERS}

    # Track faults missed by ALL three verifiers.
    missed_by_all: Counter[str] = Counter()

    for res in results:
        prompt = res["prompt"]
        model = Path(res["model"]).stem
        for cid, ans in res["answers"].items():
            if ans.get("check") != "accept":
                continue
            case = cases[cid]
            suite = case["_suite"]
            mode = case.get("mode", "clean")
            raw = case["heard"][0]
            cleaned = ans["text"]
            hints = hint_targets(case)
            heard_hints = hint_sources(case)

            if not raw.strip() or not cleaned.strip():
                continue

            clean_total["all"] += 1
            for vname, vfn in VERIFIERS.items():
                verdict = vfn(raw, cleaned, mode=mode, hints=hints, hint_heard=heard_hints)
                clean_fa_prompt[vname][prompt][1] += 1
                clean_fa_suite[vname][suite][1] += 1
                if not verdict.passed:
                    clean_fa[vname]["all"] += 1
                    clean_fa_reasons[vname][verdict.reason] += 1
                    clean_fa_prompt[vname][prompt][0] += 1
                    clean_fa_suite[vname][suite][0] += 1
                    if len(sample_fas[vname]) < 8:
                        sample_fas[vname].append(
                            {
                                "model": model,
                                "prompt": prompt,
                                "id": cid,
                                "reason": verdict.reason,
                                "raw": raw,
                                "cleaned": cleaned,
                            }
                        )

            injected_map = {
                "drop_content_word": inject_drop_content_word(raw, cleaned, mode, rng),
                "drop_self_correction": inject_drop_self_correction(case, cleaned),
                "swap_name": inject_swap_name(cleaned, rng),
                "insert_filler": inject_insert_filler(raw, cleaned, rng),
                "fluent_substitution": inject_fluent_substitution(cleaned, rng),
            }
            for fault, mutated in injected_map.items():
                if mutated is None or mutated == cleaned:
                    continue
                fault_total[fault] += 1
                any_caught = False
                for vname, vfn in VERIFIERS.items():
                    verdict = vfn(raw, mutated, mode=mode, hints=hints, hint_heard=heard_hints)
                    fault_by_prompt[vname][prompt][fault][1] += 1
                    if not verdict.passed:
                        fault_caught[vname][fault] += 1
                        fault_by_prompt[vname][prompt][fault][0] += 1
                        any_caught = True
                if not any_caught:
                    missed_by_all[fault] += 1

    cases_sha = hashlib.sha256(
        b"".join((CASES_DIR / f"{s}.jsonl").read_bytes() for s in SUITES)
    ).hexdigest()[:16]

    return {
        "seed": seed,
        "cases": len(cases),
        "cases_sha": cases_sha,
        "result_files": len(results),
        "clean_accepted": clean_total["all"],
        "clean_fa": {v: clean_fa[v]["all"] for v in VERIFIERS},
        "clean_fa_reasons": {v: dict(clean_fa_reasons[v]) for v in VERIFIERS},
        "clean_fa_prompt": {
            v: {p: list(pair) for p, pair in sorted(clean_fa_prompt[v].items())}
            for v in VERIFIERS
        },
        "clean_fa_suite": {
            v: {s: list(pair) for s, pair in sorted(clean_fa_suite[v].items())}
            for v in VERIFIERS
        },
        "fault_total": dict(fault_total),
        "fault_caught": {v: dict(fault_caught[v]) for v in VERIFIERS},
        "fault_by_prompt": {
            v: {
                p: {f: list(pair) for f, pair in sorted(fmap.items())}
                for p, fmap in sorted(pmap.items())
            }
            for v, pmap in fault_by_prompt.items()
        },
        "missed_by_all": dict(missed_by_all),
        "sample_fas": sample_fas,
    }


def pct(num: int, den: int) -> str:
    if den <= 0:
        return "n/a"
    return f"{100.0 * num / den:.1f}%"


def render_report(data: dict) -> str:
    n_clean = data["clean_accepted"]
    sha = data["cases_sha"]
    seed = data["seed"]
    lines = [
        "# Round-Trip Verifier Fault-Injection Benchmark",
        "",
        "- **Date:** 2026-12-27",
        f"- **Script:** `bench/verify_bench.py` (seed `{seed}`, cases SHA `{sha}`)",
        (
            f"- **Dataset:** {data['cases']} cleanup cases across "
            f"{data['result_files']} model/prompt result files "
            f"({n_clean} accepted outputs scored across `default`, `minimal`, `previous`)."
        ),
        "",
        "## Method & Local Constraints",
        "",
        (
            "No GGUF Flow/STT model weights or local TTS engine are present on this "
            "machine, so the three candidate verifiers are scored offline on the "
            "existing `bench/results/` outputs:"
        ),
        "",
        (
            "- **`token_diff` (exact runtime candidate):** Pure deterministic token-diff "
            "guardrail mirroring the allocation-light Rust `verify_cleanup()` "
            'implementation (`flow_verify = "diff"`).'
        ),
        (
            "- **`restt_align` (offline proxy):** Text-level phonetic-key + digit "
            "alignment proxy modeling local re-STT round-trip comparison (no audio "
            "round-trip synthesis was run)."
        ),
        (
            "- **`logprob_proxy` (offline proxy):** Heuristic surprisal / length-ratio "
            "proxy standing in for live target-vs-draft token log-probability ratios."
        ),
        "",
        "## False-Alarm Rate on Unmodified Clean Outputs",
        "",
        (
            "Lower is better (target: `<= 2.0%`). Note: across all 7 models, weaker "
            "`Q1_0`/`Q2_0` runs include genuine word corruptions and dropped clauses "
            "that inflate raw trigger rates."
        ),
        "",
        (
            "| Verifier | All accepted | `default` | `minimal` | `previous` "
            "| `instructions` | `messy` | `real` | Top reasons |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for vname in VERIFIERS:
        fa_all = pct(data["clean_fa"][vname], n_clean)
        p_cols = [
            pct(*data["clean_fa_prompt"][vname].get(p, [0, 0]))
            for p in ("default", "minimal", "previous")
        ]
        s_cols = [
            pct(*data["clean_fa_suite"][vname].get(s, [0, 0]))
            for s in SUITES
        ]
        reasons = ", ".join(
            f"{k}={v}" for k, v in sorted(data["clean_fa_reasons"][vname].items())
        ) or "-"
        lines.append(
            f"| `{vname}` | {fa_all} ({data['clean_fa'][vname]}/{n_clean}) | "
            + " | ".join(p_cols)
            + " | "
            + " | ".join(s_cols)
            + f" | {reasons} |"
        )

    lines += [
        "",
        "## Per-Fault Catch Rates",
        "",
        "Higher is better (target: `>= 90.0%` on `drop_content_word`).",
        "",
        (
            "| Fault | Trials | `token_diff` | `restt_align` (proxy) "
            "| `logprob_proxy` (proxy) | Missed by ALL |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fault in FAULTS:
        tot = data["fault_total"].get(fault, 0)
        vals = [
            f"{pct(data['fault_caught'][v].get(fault, 0), tot)} "
            f"({data['fault_caught'][v].get(fault, 0)}/{tot})"
            for v in VERIFIERS
        ]
        missed = data["missed_by_all"].get(fault, 0)
        lines.append(
            f"| `{fault}` | {tot} | " + " | ".join(vals) + f" | {pct(missed, tot)} ({missed}) |"
        )

    lines += [
        "",
        "## Per-Prompt Breakdown (`token_diff` Catch Rate)",
        "",
        "| Fault | `default` | `minimal` | `previous` |",
        "|---|---:|---:|---:|",
    ]
    for fault in FAULTS:
        cols = [
            pct(*data["fault_by_prompt"]["token_diff"].get(p, {}).get(fault, [0, 0]))
            for p in ("default", "minimal", "previous")
        ]
        lines.append(f"| `{fault}` | " + " | ".join(cols) + " |")

    lines += [
        "",
        "## Faults No Verifier Catches (Per arXiv:2612.38800)",
        "",
        (
            "An output-text verifier can only catch faults observable from "
            "raw-vs-cleaned alignment. The following fault classes escape **all** "
            "text-level checks (or survive the majority of trials) and must remain "
            "stated alongside any guardrail guarantee:"
        ),
        "",
        "| Fault class | Why it escapes |",
        "|---|---|",
    ]
    for name, why in UNRECOVERABLE_NOTES:
        lines.append(f"| {name} | {why} |")

    lines += [
        "",
        "## Reproducibility",
        "",
        "```bash",
        "python3 bench/verify_bench.py --report docs/reports/2026-12-27-verify-bench.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="Output Markdown report path",
    )
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    data = run_benchmark(seed=args.seed)
    report = render_report(data)
    if not args.no_write:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
        print(f"wrote {args.report}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json_out}")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
