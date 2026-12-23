#!/usr/bin/env python3
"""Builds the cleanup test cases in bench/cleanup/ (see docs/BENCHMARKS.md).

Needs the FLEURS clips list that the model factory makes, and `paratype`:
  build-cleanup-cases.py <clips.jsonl> --model <speech model>
The same input always gives the same cases.
"""
import argparse
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "bench/cleanup"
FILLERS = {"en": ["um", "uh", "you know", "um so"], "da": ["øh", "øhm", "altså", "øh altså"]}
TAKE_BACK = {"en": ["no wait", "sorry I mean", "no"], "da": ["nej vent", "undskyld jeg mener", "eller nej"]}
PER_LANGUAGE = 100


def bare(text):
    """As speech recognition without punctuation would write it."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", text)).strip().lower()


def messy(text, lang, rng, swaps):
    """Adds what people do when they talk: fillers, repeats and one take-back."""
    words = bare(text).split()
    notes = {}
    if rng.random() < 0.6:
        spots = [i for i, w in enumerate(words) if len(w) >= 5 and i > 0 and w.isalpha()]
        if spots:
            i = rng.choice(spots)
            wrong = rng.choice([w for w in swaps if w not in words])
            notes = {"taken_back": wrong, "kept": words[i]}
            words[i:i + 1] = [wrong, rng.choice(TAKE_BACK[lang]), words[i]]
    for _ in range(rng.choice([1, 2, 2, 3])):
        words.insert(rng.randrange(len(words)), rng.choice(FILLERS[lang]))
    if rng.random() < 0.3:
        i = rng.randrange(len(words))
        if words[i].isalpha():
            words.insert(i, words[i])
    return " ".join(words), notes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("clips")
    ap.add_argument("--model", required=True, help="speech model for the real-speech cases")
    ap.add_argument("--paratype", default="paratype")
    args = ap.parse_args()

    rng = random.Random(20261222)
    seen, clips = set(), {"en": [], "da": []}
    for line in open(args.clips, encoding="utf-8"):
        clip = json.loads(line)
        lang = clip["lang"][:2]
        if clip["text"] not in seen and 6 <= len(clip["text"].split()) <= 25:
            seen.add(clip["text"])
            clips[lang].append(clip)

    spoken, real = [], []
    for lang, pool in clips.items():
        rng.shuffle(pool)
        assert len(pool) >= 2 * PER_LANGUAGE, f"{lang}: only {len(pool)} sentences"
        # Different sentences in the two sets, and swap words from neither.
        swaps = sorted({w for c in pool[2 * PER_LANGUAGE:] for w in bare(c["text"]).split() if len(w) >= 5 and w.isalpha()})
        for n, clip in enumerate(pool[:PER_LANGUAGE]):
            heard, notes = messy(clip["text"], lang, rng, swaps)
            spoken.append({"id": f"messy-{lang}-{n:03}", "language": lang, "languages": ["en", "da"],
                           "heard": [heard], "want": clip["text"], **notes})
        real += [{"clip": c, "id": f"real-{lang}-{n:03}", "language": lang}
                 for n, c in enumerate(pool[PER_LANGUAGE:2 * PER_LANGUAGE])]

    # An empty configuration, so nobody's personal word list ends up in the cases.
    with tempfile.TemporaryDirectory() as empty:
        # An argument list without a shell; the program is the maintainer's own --paratype path.
        out = subprocess.run(
            # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-tainted-env-args.dangerous-subprocess-use-tainted-env-args
            [args.paratype, "transcribe", "--json", "--model", args.model, *[r["clip"]["wav"] for r in real]],
            capture_output=True, text=True, check=True, env={**os.environ, "XDG_CONFIG_HOME": empty}).stdout
    heard = json.loads(out)
    assert len(heard) == len(real)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"id": r["id"], "language": r["language"], "languages": ["en", "da"],
             "heard": [h["text"].strip()], "want": r["clip"]["text"]} for r, h in zip(real, heard)]
    for name, cases in (("messy", spoken), ("real", rows)):
        (OUT / f"{name}.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
        print(name, len(cases))


if __name__ == "__main__":
    main()
