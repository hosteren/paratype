#!/usr/bin/env python3
"""Compares cleanup models and prompts, using the app's own code (`paratype clean`).

  bench-cleanup.py run --model a.gguf [--model b.gguf] [--prompts bench/prompts/x.toml]
  bench-cleanup.py speed --model a.gguf                time and graphics memory, on a quiet machine
  bench-cleanup.py report        rewrite the tables in docs/BENCHMARKS.md and the chart

Results land in bench/results/, one file per model and prompt, with every answer.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES, RESULTS = ROOT / "bench/cleanup", ROOT / "bench/results"
SPEED = ROOT / "bench/speed.json"
SUITES = ("instructions", "messy", "real")


def cases(suite):
    return [json.loads(l) for l in (CASES / f"{suite}.jsonl").read_text(encoding="utf-8").splitlines()]


def digest(*paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
    return h.hexdigest()[:16]


def words(text):
    return re.findall(r"[\w']+", text.lower())


def edits(want, got):
    row = list(range(len(got) + 1))
    for i, w in enumerate(want, 1):
        prev, row[0] = row[0], i
        for j, g in enumerate(got, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (w != g))
    return row[-1]


def errors(case, text):
    want = words(case["want"])
    return edits(want, words(text)), len(want)


def passes(case, text):
    """A pass for the instruction cases: the listed words are there, the banned ones are not."""
    low = text.lower()

    def has(bad):
        bad = bad.lower()
        return re.search(rf"\b{re.escape(bad)}\b", low) if bad.replace(" ", "").isalnum() else bad in low

    return (("exact" not in case or text == case["exact"])
            and all(w.lower() in low for w in case.get("must_have", []))
            and not any(has(w) for w in case.get("must_not_have", [])))


def run(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    prompt = Path(args.prompts)
    for model in args.model:
        model = Path(model)
        name = f"{model.stem}--{prompt.stem}.json"
        if (RESULTS / name).exists() and not args.again:
            print("have", name)
            continue
        result = {"model": model.name, "model_bytes": model.stat().st_size, "model_sha": digest(model),
                  "prompt": prompt.stem, "prompt_sha": digest(prompt),
                  "cases_sha": digest(*[CASES / f"{s}.jsonl" for s in SUITES]), "answers": {}}
        for suite in SUITES:
            done = subprocess.run([args.paratype, "clean", str(CASES / f"{suite}.jsonl"),
                                   "--model", str(model), "--prompts", str(prompt)],
                                  capture_output=True, text=True)
            if done.returncode:
                # Never retried in silence: a crash is a result too.
                with open(RESULTS / "crashes.log", "a", encoding="utf-8") as log:
                    log.write(f"{model.stem} {prompt.stem} {suite} exit {done.returncode}: {done.stderr.strip().splitlines()[-1:]}\n")
                sys.exit(f"{model.name} {suite}: exit {done.returncode}\n{done.stderr.strip()[-400:]}")
            for line in done.stdout.splitlines():
                a = json.loads(line)
                kept = {"text": a["text"], "check": a["check"], "ms": a["ms"]}
                if a["model_wrote"].strip() != a["text"]:
                    kept["model_wrote"] = a["model_wrote"].strip()
                result["answers"][a["id"]] = kept
        (RESULTS / name).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("wrote", name, flush=True)


def speed(args):
    """Every fifth messy sentence, one model at a time. Needs an NVIDIA card for the memory."""
    results = json.loads(SPEED.read_text()) if SPEED.exists() else {}
    with tempfile.TemporaryDirectory() as tmp:
        some = Path(tmp) / "some.jsonl"
        some.write_text("".join(json.dumps(c) + "\n" for c in cases("messy")[::5]), encoding="utf-8")
        for model in map(Path, args.model):
            run = subprocess.Popen([args.paratype, "clean", str(some), "--model", str(model), "--prompts",
                                    str(ROOT / "prompts/default.toml")], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            ms, memory = [], 0
            for line in run.stdout:
                ms.append(json.loads(line)["ms"])
                apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                      capture_output=True, text=True).stdout
                memory = max([memory, *(int(l.split(",")[1]) for l in apps.splitlines() if l.startswith(f"{run.pid},"))])
            if run.wait():
                sys.exit(f"{model.name}: exit {run.returncode}")
            ms = sorted(ms)
            results[model.stem] = {"median_ms": round(ms[len(ms) // 2]), "p95_ms": round(ms[int(len(ms) * .95)]),
                                   "gpu_mib": memory, "file_mib": round(model.stat().st_size / 2**20)}
            print(model.stem, results[model.stem], flush=True)
    SPEED.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


def speed_table(order):
    data = json.loads(SPEED.read_text())
    rows = ["| Model | Typical | Slowest 5% | Graphics memory | Download |", "|---|---:|---:|---:|---:|"]
    return "\n".join(rows + [f"| {m} | {d['median_ms']} ms | {d['p95_ms']} ms | {d['gpu_mib'] / 1024:.1f} GiB | {d['file_mib'] / 1024:.1f} GiB |"
                             for m in order if (d := data.get(m))])


def per_case(result):
    """Every case's score: 1/0 for instructions, (errors, words) for the others."""
    out = {}
    for suite in SUITES:
        for case in cases(suite):
            answer = result["answers"][case["id"]]["text"]
            out[case["id"]] = (suite, case, passes(case, answer) if suite == "instructions" else errors(case, answer))
    return out


def rate(scores):
    return 100 * sum(e for e, _ in scores) / sum(n for _, n in scores)


def interval(scores, measure, rounds=1000):
    """95% range from drawing the same number of cases again and again."""
    rng = random.Random(1)
    drawn = sorted(measure(rng.choices(scores, k=len(scores))) for _ in range(rounds))
    return drawn[int(rounds * .025)], drawn[int(rounds * .975)]


def summary(result):
    scored = per_case(result)
    take = lambda suite, lang=None: [s for su, c, s in scored.values() if su == suite and lang in (None, c.get("language"))]
    resolved = [(c["taken_back"] not in words(result["answers"][i]["text"])
                 and all(w in words(result["answers"][i]["text"]) for w in words(c["kept"])))
                for i, (_, c, _) in scored.items() if "taken_back" in c]
    ms = sorted(result["answers"][i]["ms"] for i, (su, _, _) in scored.items() if su == "messy")
    share = lambda xs: 100 * sum(xs) / len(xs)
    return {"model": Path(result["model"]).stem, "prompt": result["prompt"], "gb": result["model_bytes"] / 1e9,
            "instructions": share(take("instructions")), "messy": rate(take("messy")), "messy_range": interval(take("messy"), rate),
            "messy_da": rate(take("messy", "da")), "messy_en": rate(take("messy", "en")),
            "take_backs": share(resolved), "real": rate(take("real")), "real_range": interval(take("real"), rate),
            "ms": ms[len(ms) // 2] if ms else 0, "scored": scored}


def baseline():
    answers = {c["id"]: {"text": c["heard"][0], "ms": 0} for s in SUITES for c in cases(s)}
    return summary({"model": "No cleanup", "prompt": "none", "model_bytes": 0, "answers": answers})


def difference(a, b):
    """Error-rate gap on messy speech between two runs, on the same cases."""
    ids = [i for i, (su, _, _) in a["scored"].items() if su == "messy"]
    pairs = [(a["scored"][i][2], b["scored"][i][2]) for i in ids]
    gap = lambda p: rate([x for x, _ in p]) - rate([y for _, y in p])
    return gap(pairs), interval(pairs, gap)


def loaded():
    want = digest(*[CASES / f"{s}.jsonl" for s in SUITES])
    found = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))]
    for r in found:
        if r["cases_sha"] != want:
            sys.exit(f"{r['model']} was run on other cases: run it again")
    return [summary(r) for r in found]


NAMES = {"default": "Paratype's prompt", "previous": "Previous prompt", "minimal": "One sentence"}
COLORS = {"default": "#257de0", "previous": "#f47230", "minimal": "#00b894"}


def table(none, runs):
    rows = ["| Model | Prompt | Instructions kept | Wrong words, messy speech | Danish / English | Take-backs solved | Wrong words, real transcripts |",
            "|---|---|---:|---:|---:|---:|---:|"]
    best = {p: min(r["messy"] for r in runs if r["prompt"] == p) for p in {r["prompt"] for r in runs}}
    for r in [none, *runs]:
        messy = f"{r['messy']:.1f}% ({r['messy_range'][0]:.1f}-{r['messy_range'][1]:.1f})"
        if r is not none and r["messy"] == best[r["prompt"]]:
            messy = f"**{messy}**"
        rows.append(f"| {r['model']} | {NAMES.get(r['prompt'], '-')} | {r['instructions']:.0f}% | {messy} | "
                    f"{r['messy_da']:.1f} / {r['messy_en']:.1f} | {r['take_backs']:.0f}% | "
                    f"{r['real']:.1f}% ({r['real_range'][0]:.1f}-{r['real_range'][1]:.1f}) |")
    return "\n".join(rows)


def chart(none, runs):
    """Word error rate on messy speech, one row per model, one dot per prompt."""
    models = sorted({r["model"] for r in runs},
                    key=lambda m: min(r["messy"] for r in runs if r["model"] == m and r["prompt"] == "default")
                    if any(r["model"] == m and r["prompt"] == "default" for r in runs) else 99)
    left, right, top, step = 230, 870, 112, 52
    height = top + step * len(models) + 62
    limit = max([none["messy"], *(r["messy_range"][1] for r in runs)]) * 1.05
    tick = next(t for t in (1, 2, 5, 10, 20, 50) if limit / t <= 8)
    at = lambda v: left + (right - left) * v / limit
    text = lambda x, y, t, size=13, ink="#666666", anchor="start", weight=400: (
        f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" fill="{ink}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>')
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" font-family="system-ui, sans-serif" role="img" '
           f'aria-label="Wrong words after cleanup, by model and prompt. The numbers are in docs/BENCHMARKS.md.">',
           f'<rect width="920" height="{height}" rx="8" fill="#ffffff"/>',
           text(24, 34, "Wrong words left after cleanup of messy speech", 18, "#191919", weight=600),
           text(24, 56, "200 Danish and English sentences with fillers, repeats and take-backs. Further left is better; lines show 95% ranges.")]
    x = 24
    for p, name in NAMES.items():
        out += [f'<circle cx="{x + 6}" cy="79" r="5" fill="{COLORS[p]}"/>', text(x + 17, 84, name, ink="#191919")]
        x += 34 + 8 * len(name)
    bottom = top + step * len(models)
    for v in range(0, int(limit) + 1, tick):
        out += [f'<line x1="{at(v):.0f}" x2="{at(v):.0f}" y1="{top}" y2="{bottom}" stroke="#e6e6e6"/>',
                text(at(v), bottom + 20, f"{v}%", 12, anchor="middle")]
    for n, model in enumerate(models):
        y = top + step * n + step / 2
        out.append(text(left - 14, y + 4, model, ink="#191919", anchor="end"))
        for k, p in enumerate(NAMES):
            for r in (r for r in runs if r["model"] == model and r["prompt"] == p):
                yy, (lo, hi) = y + (k - 1) * 13, r["messy_range"]
                out += [f'<line x1="{at(lo):.1f}" x2="{at(hi):.1f}" y1="{yy}" y2="{yy}" stroke="{COLORS[p]}" stroke-width="2" stroke-opacity="0.45"/>',
                        f'<circle cx="{at(r["messy"]):.1f}" cy="{yy}" r="5" fill="{COLORS[p]}" stroke="#ffffff" stroke-width="2"/>']
    line = at(none["messy"])
    out += [f'<line x1="{line:.0f}" x2="{line:.0f}" y1="{top - 6}" y2="{bottom}" stroke="#191919" stroke-width="1.5" stroke-dasharray="4 3"/>',
            text(line, bottom + 42, f"No cleanup: {none['messy']:.1f}%", 12, "#191919", "middle", 600), "</svg>"]
    return "\n".join(out) + "\n"


def report(args):
    none = baseline()
    order = list(NAMES)
    runs = sorted(loaded(), key=lambda r: (order.index(r["prompt"]), r["messy"]))
    doc = ROOT / "docs/BENCHMARKS.md"
    text = doc.read_text(encoding="utf-8")
    speeds = speed_table([r["model"] for r in runs if r["prompt"] == "default"])
    for name, body in (("cleanup results", table(none, runs)), ("cleanup speed", speeds)):
        start, end = f"<!-- {name}: written by scripts/bench-cleanup.py report -->", f"<!-- end of {name} -->"
        before, rest = text.split(start)
        text = before + start + "\n" + body + "\n" + end + rest.split(end)[1]
    doc.write_text(text, encoding="utf-8")
    (ROOT / "docs/img/cleanup-benchmark.svg").write_text(chart(none, runs), encoding="utf-8")
    print(table(none, runs))
    for p in order:
        same = [r for r in runs if r["prompt"] == p]
        for r in same[1:]:
            gap, (lo, hi) = difference(r, same[0])
            print(f"{p}: {r['model']} minus {same[0]['model']}: {gap:+.2f} ({lo:+.2f} to {hi:+.2f})")
    for m in sorted({r["model"] for r in runs}):
        of = {r["prompt"]: r for r in runs if r["model"] == m}
        for p in order[1:]:
            if "default" in of and p in of:
                gap, (lo, hi) = difference(of[p], of["default"])
                print(f"{m}: {p} minus default: {gap:+.2f} ({lo:+.2f} to {hi:+.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", action="append", required=True)
    r.add_argument("--prompts", default=str(ROOT / "prompts/default.toml"))
    r.add_argument("--again", action="store_true", help="replace results that exist")
    r.add_argument("--paratype", default="paratype")
    r.set_defaults(go=run)
    t = sub.add_parser("speed")
    t.add_argument("--model", action="append", required=True)
    t.add_argument("--paratype", default="paratype")
    t.set_defaults(go=speed)
    sub.add_parser("report").set_defaults(go=report)
    args = ap.parse_args()
    args.go(args)


if __name__ == "__main__":
    main()
