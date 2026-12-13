#!/usr/bin/env python3
"""The model factory: fetch, merge, quantise, score, gate, report.

    factory/run.py sweep            the whole line (hours; safe to stop and rerun)
    factory/run.py sweep --limit 5  a quick rehearsal on 5 clips per language
    factory/run.py check            is the committed evidence still valid?
    factory/run.py verify NAME      rebuild a model and compare its hash

Needs a release build (`cargo build --release`), the quantiser from `core/build`,
numpy and curl. Downloads and models go to ~/.cache/paratype/factory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tomllib
from datetime import date
from pathlib import Path

from gate import judge, wer

FACTORY = Path(__file__).resolve().parent
ROOT = FACTORY.parent
EVIDENCE = FACTORY / "evidence"
CACHE = Path(os.environ.get("PARATYPE_FACTORY_CACHE", Path.home() / ".cache/paratype/factory"))
PARATYPE = ROOT / "target/release/paratype"
QUANTIZE = ROOT / "core/build/paratype-whisper-quantize"
MERGE = ROOT / "scripts/merge-whisper-ggml.py"
# What a score depends on: the speech engine and the code that does the counting.
ENGINE_PATHS = ["core", "crates/paratype-core-sys/src", "crates/paratype-app/src/score.rs"]


def log(message: str) -> None:
    print(f"[factory] {message}", flush=True)


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def engine_identity() -> str:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", *ENGINE_PATHS], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    return sha_json({p: sha_file(ROOT / p) for p in sorted(listed.split("\0")) if p})


# --- stations ----------------------------------------------------------------


def download(url: str, dest: Path, sha256: str | None = None) -> Path:
    if not dest.exists():
        log(f"fetch {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        subprocess.run(["curl", "-fsSL", "-C", "-", url, "-o", str(part)], check=True)
        part.rename(dest)
    if sha256 and (found := sha_file(dest)) != sha256:
        raise SystemExit(f"{dest} has SHA-256 {found}, expected {sha256}: delete it and rerun")
    return dest


def clips(recipe: dict, split: str, limit: int) -> Path:
    """Downloads one split and returns its clip list for `paratype score`."""
    data = recipe["data"]
    part = data[split]
    base = f"https://huggingface.co/datasets/{data['dataset']}/resolve/{data['revision']}/data"
    lines = []
    for language, locale in data["locales"].items():
        folder = CACHE / "data" / data["revision"][:12] / locale
        table = download(f"{base}/{locale}/{part}.tsv", folder / f"{part}.tsv")
        audio = folder / "audio"
        done = audio / f".{part}-unpacked"
        if not done.exists():
            archive = download(f"{base}/{locale}/audio/{part}.tar.gz", folder / f"{part}.tar.gz")
            log(f"unpack {locale} {part}")
            with tarfile.open(archive) as tar:
                tar.extractall(audio, filter="data")
            done.touch()
        rows = [line.split("\t") for line in table.read_text(encoding="utf-8").splitlines()]
        for row in rows[: limit or len(rows)]:
            wav = audio / part / Path(row[1]).name
            lines.append(json.dumps({"wav": str(wav), "text": row[2], "lang": language}, ensure_ascii=False))
    path = CACHE / "clips" / f"{recipe['name']}-{part}-{limit or 'all'}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def variant_name(v: dict) -> str:
    if v["method"] == "parent":
        return v["parent"]["name"]
    return f"{v['method']}-enc{round(v['encoder_alpha'] * 100):02d}-dec{round(v['decoder_alpha'] * 100):02d}"


def build(recipe: dict, v: dict) -> Path:
    """Merges (unless it is a parent) and quantises; returns the model file."""
    quant = recipe["quantisation"]
    models = CACHE / "models"
    models.mkdir(parents=True, exist_ok=True)
    out = models / f"{recipe['name']}-{variant_name(v)}-{quant}.bin"
    stamp = out.with_suffix(".inputs")
    inputs = sha_json([v, recipe["base"], recipe["finetune"], quant, sha_file(MERGE)])
    if out.exists() and stamp.exists() and stamp.read_text() == inputs:
        return out

    def source(parent: dict) -> Path:
        return download(parent["url"], CACHE / "sources" / f"{parent['sha256'][:12]}.bin", parent["sha256"])

    f16 = None
    if v["method"] == "parent":
        unquantised = source(v["parent"])
    else:
        base, finetune = source(recipe["base"]), source(recipe["finetune"])
        unquantised = f16 = models / f"{variant_name(v)}-f16.bin"
        log(f"merge {variant_name(v)}")
        subprocess.run(
            [sys.executable, str(MERGE), "--base", str(base), "--finetune", str(finetune), "--output", str(f16)]
            + ["--method", v["method"], "--encoder-alpha", str(v["encoder_alpha"])]
            + ["--decoder-alpha", str(v["decoder_alpha"]), "--density", str(v["density"]), "--seed", str(v["seed"])],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    subprocess.run([str(QUANTIZE), str(unquantised), str(out), quant], check=True, capture_output=True)
    if f16:
        f16.unlink()
    stamp.write_text(inputs)
    return out


def identity(recipe: dict, v: dict, split: str, limit: int) -> dict:
    """Everything a score depends on. If any of it changes, the score is stale."""
    parents = [recipe["base"], recipe["finetune"]]
    return {
        "variant": v,
        "parents": [p["sha256"] for p in parents],
        "quantisation": recipe["quantisation"],
        "data": {**recipe["data"], "split": split, "limit": limit},
        "merge_script": sha_file(MERGE),
        "engine": engine_identity(),
    }


def evidence_path(recipe: dict, v: dict, split: str, limit: int) -> Path:
    folder = CACHE / "rehearsal" if limit else EVIDENCE
    return folder / f"{recipe['name']}--{variant_name(v)}--{split}.json"


def score(recipe: dict, v: dict, split: str, limit: int) -> dict:
    path = evidence_path(recipe, v, split, limit)
    inputs = identity(recipe, v, split, limit)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["inputs"] == inputs:
            return saved
    manifest = clips(recipe, split, limit)
    model = build(recipe, v)
    log(f"score {variant_name(v)} on {split}")
    # A blank config home: shipped defaults, never your own settings or words.
    env = {**os.environ, "XDG_CONFIG_HOME": str(CACHE / "config")}
    run = subprocess.run(
        [str(PARATYPE), "score", str(manifest), "--model", str(model)], env=env, capture_output=True, text=True
    )
    if not run.stdout.strip():
        raise SystemExit(f"score failed for {variant_name(v)}:\n{run.stderr[-2000:]}")
    result = json.loads(run.stdout)
    saved = {
        "name": variant_name(v),
        "split": split,
        "date": date.today().isoformat(),
        "inputs": inputs,
        "model_sha256": sha_file(model),
        "clips": result["clips"],
        "failed": result["failed"],
        "loops": result["loops"],
        "wer": result["wer"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    log(f"  {variant_name(v)}: " + "  ".join(f"{g} {wer(saved, g):.2f}%" for g in ["all", *recipe["languages"]]))
    return saved


# --- the line ----------------------------------------------------------------


def parent_variants(recipe: dict) -> list[dict]:
    return [{"method": "parent", "parent": recipe[key]} for key in ("base", "finetune")]


def grid_variants(recipe: dict) -> list[dict]:
    grid = recipe["grid"]
    return [
        {"method": grid["method"], "encoder_alpha": e, "decoder_alpha": d, "density": grid["density"], "seed": grid["seed"]}
        for e in grid["encoder_alpha"]
        for d in grid["decoder_alpha"]
    ]


def report(recipe: dict, tuned: list[dict], held: dict, verdicts: dict, winner: str | None) -> str:
    languages = recipe["languages"]
    head = "| model | all | " + " | ".join(languages) + " | loops |"
    rule = "|---|" + "---:|" * (len(languages) + 2)

    def row(s: dict) -> str:
        cells = " | ".join(f"{wer(s, g):.2f}" for g in ["all", *languages])
        return f"| {s['name']} | {cells} | {s['loops']} |"

    lines = [f"# Factory report: {recipe['name']}", "", f"Word error rate in percent, {date.today().isoformat()}.", ""]
    lines += [f"## Held-out ({recipe['data']['held_out']} split)", "", head, rule]
    lines += [row(s) for s in held.values()]
    lines += ["", "## Gate", ""]
    for name, reasons in verdicts.items():
        lines.append(f"- **{name}**: " + ("passes" if not reasons else "refused: " + "; ".join(reasons)))
    lines += ["", f"**Winner: {winner}**" if winner else "**No model passed. Nothing to publish.**"]
    lines += ["", f"## Tuning ({recipe['data']['tune']} split, used to choose)", "", head, rule]
    lines += [row(s) for s in sorted(tuned, key=lambda s: wer(s, "all"))]
    return "\n".join(lines) + "\n"


def sweep(recipe: dict, limit: int) -> int:
    parents = parent_variants(recipe)
    tuned: list[tuple[dict, dict]] = []
    for v in parents + grid_variants(recipe):
        tuned.append((v, score(recipe, v, "tune", limit)))

    merges = [(v, s) for v, s in tuned if v["method"] != "parent"]
    best = min(merges, key=lambda pair: wer(pair[1], "all"))[0]
    for method in recipe["then"]["methods"]:
        v = {**best, "method": method}
        tuned.append((v, score(recipe, v, "tune", limit)))

    merges = sorted((p for p in tuned if p[0]["method"] != "parent"), key=lambda p: wer(p[1], "all"))
    finalists = [v for v, _ in merges[:3]]
    bad = recipe["known_bad"]
    held = {variant_name(v): score(recipe, v, "held_out", limit) for v in parents + finalists + [bad]}
    against = [held[variant_name(v)] for v in parents]
    verdicts = {
        variant_name(v): judge(held[variant_name(v)], against, recipe["languages"]) for v in finalists + [bad]
    }
    # The first finalist in tuning order that passes: held-out numbers never pick.
    winner = next((variant_name(v) for v in finalists if not verdicts[variant_name(v)]), None)

    text = report(recipe, [s for _, s in tuned], held, verdicts, winner)
    out = (CACHE / "rehearsal" if limit else EVIDENCE) / f"{recipe['name']}--REPORT.md"
    out.write_text(text)
    print(text)
    if not verdicts[variant_name(bad)]:
        log("THE GATE PASSED THE KNOWN-BAD RECIPE. Do not trust this run.")
        return 1
    return 0


def check(recipe: dict) -> int:
    found = sorted(EVIDENCE.glob(f"{recipe['name']}--*.json"))
    stale = []
    for path in found:
        saved = json.loads(path.read_text())
        inputs = saved["inputs"]
        if inputs != identity(recipe, inputs["variant"], inputs["data"]["split"], 0):
            stale.append(path.name)
    for name in stale:
        print(f"stale: {name}")
    print(f"{len(found) - len(stale)} of {len(found)} results still match their inputs")
    return 1 if stale or not found else 0


def verify(recipe: dict, name: str) -> int:
    saved = [json.loads(p.read_text()) for p in EVIDENCE.glob(f"{recipe['name']}--{name}--*.json")]
    if not saved:
        print(f"no evidence for {name}")
        return 1
    v = saved[0]["inputs"]["variant"]
    for leftover in (CACHE / "models").glob(f"{recipe['name']}-{name}-*"):
        leftover.unlink()
    found = sha_file(build(recipe, v))
    same = found == saved[0]["model_sha256"]
    print(f"{name}: rebuilt {found}, recorded {saved[0]['model_sha256']}: {'same' if same else 'DIFFERENT'}")
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["sweep", "check", "verify"])
    ap.add_argument("name", nargs="?", help="model name, for verify")
    ap.add_argument("--recipe", type=Path, default=FACTORY / "recipes/da-en-turbo.toml")
    ap.add_argument("--limit", type=int, default=0, help="clips per language; results are kept out of the repo")
    args = ap.parse_args()
    recipe = tomllib.loads(args.recipe.read_text())
    if args.command == "check":
        return check(recipe)
    for tool in (PARATYPE, QUANTIZE):
        if not tool.exists():
            raise SystemExit(f"{tool} is missing: see factory/run.py --help")
    if args.command == "verify":
        if not args.name:
            ap.error("verify needs a model name")
        return verify(recipe, args.name)
    return sweep(recipe, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
