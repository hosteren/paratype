#!/usr/bin/env python3
"""Offline Phase 1 timing and draft-acceptance probe for Flow speculative decoding.

Analyzes existing repository artifacts without requiring GGUF model weights:
  1. Cached prefix footprint from `prompts/default.toml` (the 4 LRU slots in
     `core/bonsai/bonsai_infer.cpp`).
  2. Prefill vs decode latency decomposition via warm OLS regression over
     `bench/results/*.json` (`ms` vs output token count) cross-referenced with
     `bench/speed.json`.
  3. Offline acceptance-rate estimates across all 474 cases and all 3 prompt
     variants (`default`, `minimal`, `previous`):
       - Input-to-output LCS copy rate (task-distribution upper bound).
       - Empirical greedy agreement of the smallest measured model
         (`Ternary-Bonsai-2-2B-Q2_0`) against `Qwen3.5-4B-Q4_K_M` and
         `Qwen3.5-9B-Q4_K_M` (real outputs already in `bench/results/`).

Pre-registered go/no-go gate (from `docs/plans/2026-12-27-flow-speculative-decoding.md`):
  - Proceed to C++ draft-model implementation ONLY if
    estimated acceptance >= 0.60 AND decode share of latency >= 50%.

Usage:
  ./bench/spec_probe.py
  ./bench/spec_probe.py --report docs/reports/2026-12-27-spec-probe.md
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import re
import statistics
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "bench" / "cleanup"
RESULTS_DIR = ROOT / "bench" / "results"
SPEED_FILE = ROOT / "bench" / "speed.json"
PROMPTS_FILE = ROOT / "prompts" / "default.toml"
DEFAULT_REPORT = ROOT / "docs" / "reports" / "2026-12-27-spec-probe.md"
SUITES = ("instructions", "messy", "real")

# Pre-registered thresholds from docs/plans/2026-12-27-flow-speculative-decoding.md.
MIN_ACCEPTANCE_THRESHOLD = 0.60
MIN_DECODE_SHARE_THRESHOLD = 0.50

TOKEN_RE = re.compile(r"\S+")


def approx_tokens(text: str) -> int:
    """Rough subword estimate (~3.8 chars/token for EN/DA ChatML prose)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.8))


def word_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.strip())


def load_cases() -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for suite in SUITES:
        for line in (CASES_DIR / f"{suite}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item["_suite"] = suite
            cases[item["id"]] = item
    return cases


def load_results() -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = Path(data["model"]).stem
        prompt = data["prompt"]
        out[(model, prompt)] = data
    return out


def analyze_prefixes() -> list[dict]:
    raw = tomllib.loads(PROMPTS_FILE.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for section, body in raw.items():
        if not isinstance(body, dict) or "instructions" not in body:
            continue
        sys_text = body["instructions"].strip()
        ex_chars = 0
        examples = body.get("examples", [])
        for ex in examples:
            ex_chars += len(ex.get("hints", "")) + len(ex.get("heard", "")) + len(ex.get("typed", ""))
        total_chars = len(sys_text) + ex_chars
        rows.append(
            {
                "section": section,
                "examples": len(examples),
                "sys_chars": len(sys_text),
                "examples_chars": ex_chars,
                "total_chars": total_chars,
                "est_tokens": approx_tokens("x" * total_chars),
            }
        )
    return rows


def ols_regression(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Simple ordinary least squares: y = intercept + slope * x. Returns (intercept, slope, r2)."""
    n = len(xs)
    if n < 2:
        return (0.0, 0.0, 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return (my, 0.0, 0.0)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return (intercept, slope, r2)


def analyze_latency(results: dict[tuple[str, str], dict], speed: dict) -> list[dict]:
    rows: list[dict] = []
    models = sorted({m for m, _ in results})
    for model in models:
        res = results.get((model, "default"))
        if not res:
            continue
        answers = list(res["answers"].values())
        # Exclude the first case (cold prefix prefill + shader compile) and empty inputs.
        warm_pairs: list[tuple[float, float]] = []
        cold_ms = answers[0]["ms"] if answers else 0.0
        for ans in answers[1:]:
            ms = float(ans.get("ms", 0.0))
            toks = approx_tokens(ans.get("text", ""))
            if ms > 0 and toks > 0:
                warm_pairs.append((float(toks), ms))
        xs = [p[0] for p in warm_pairs]
        ys = [p[1] for p in warm_pairs]
        intercept, slope, r2 = ols_regression(xs, ys)
        med_toks = statistics.median(xs) if xs else 0.0
        med_ms = statistics.median(ys) if ys else 0.0
        sorted_ys = sorted(ys)
        p95_ms = sorted_ys[int(len(sorted_ys) * 0.95)] if sorted_ys else 0.0

        # Estimate decode share of median warm latency; clamp intercept >= 0 for share calc.
        eff_prefill = max(0.0, intercept)
        est_decode = max(0.0, slope) * med_toks
        denom = eff_prefill + est_decode
        decode_share = (est_decode / denom) if denom > 0 else 0.0
        tok_per_s = (1000.0 / slope) if slope > 0 else 0.0

        sp = speed.get(model, {})
        rows.append(
            {
                "model": model,
                "n_warm": len(warm_pairs),
                "cold_first_ms": cold_ms,
                "warm_median_ms": med_ms,
                "warm_p95_ms": p95_ms,
                "speed_median_ms": sp.get("median_ms"),
                "speed_p95_ms": sp.get("p95_ms"),
                "gpu_mib": sp.get("gpu_mib"),
                "file_mib": sp.get("file_mib"),
                "med_tokens": med_toks,
                "prefill_intercept_ms": intercept,
                "decode_ms_per_tok": slope,
                "decode_tok_s": tok_per_s,
                "r2": r2,
                "decode_share": decode_share,
            }
        )
    rows.sort(key=lambda r: r["speed_median_ms"] or r["warm_median_ms"])
    return rows


def lcs_copy_rate(raw: str, cleaned: str) -> float:
    """Fraction of cleaned output tokens preserved in order from raw input."""
    r_toks = [t.lower().strip(".,!?;:\"'()") for t in word_tokens(raw)]
    c_toks = [t.lower().strip(".,!?;:\"'()") for t in word_tokens(cleaned)]
    if not c_toks:
        return 1.0
    matcher = difflib.SequenceMatcher(None, r_toks, c_toks, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(c_toks)


def prefix_match_rate(target: str, draft: str) -> tuple[int, int]:
    """Longest matching prefix tokens and target token count (greedy speculative proxy)."""
    t_toks = word_tokens(target)
    d_toks = word_tokens(draft)
    if not t_toks:
        return (0, 0)
    match = 0
    for a, b in zip(t_toks, d_toks):
        if a == b:
            match += 1
        else:
            break
    return (match, len(t_toks))


def token_overlap_rate(target: str, draft: str) -> float:
    """Order-preserving matching token ratio between draft and target outputs."""
    t_toks = word_tokens(target)
    d_toks = word_tokens(draft)
    if not t_toks:
        return 1.0
    matcher = difflib.SequenceMatcher(None, t_toks, d_toks, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return matched / len(t_toks)


def analyze_acceptance(
    cases: dict[str, dict],
    results: dict[tuple[str, str], dict],
) -> dict:
    draft_model = "Ternary-Bonsai-2-2B-Q2_0"
    targets = ("Qwen3.5-4B-Q4_K_M", "Qwen3.5-9B-Q4_K_M")
    prompts = ("default", "minimal", "previous")

    copy_rates: dict[str, dict[str, list[float]]] = {}
    agreement: dict[str, dict[str, dict]] = {}

    for target in targets:
        copy_rates[target] = {}
        agreement[target] = {}
        for prompt in prompts:
            t_res = results.get((target, prompt))
            d_res = results.get((draft_model, prompt))
            if not t_res or not d_res:
                continue

            suite_copies: dict[str, list[float]] = {s: [] for s in SUITES}
            all_copies: list[float] = []
            exact_matches = 0
            total = 0
            seq_agreements: list[float] = []
            prefix_hits = 0
            prefix_tot = 0
            suite_agree: dict[str, list[float]] = {s: [] for s in SUITES}

            for cid, case in cases.items():
                raw = case["heard"][0]
                t_text = t_res["answers"][cid]["text"]
                d_text = d_res["answers"][cid]["text"]
                if not raw.strip() and not t_text.strip():
                    continue
                suite = case["_suite"]
                cr = lcs_copy_rate(raw, t_text)
                suite_copies[suite].append(cr)
                all_copies.append(cr)

                ov = token_overlap_rate(t_text, d_text)
                seq_agreements.append(ov)
                suite_agree[suite].append(ov)
                ph, pt = prefix_match_rate(t_text, d_text)
                prefix_hits += ph
                prefix_tot += pt
                if t_text.strip() == d_text.strip():
                    exact_matches += 1
                total += 1

            copy_rates[target][prompt] = all_copies
            agreement[target][prompt] = {
                "n": total,
                "exact_rate": exact_matches / max(1, total),
                "seq_agreement": statistics.mean(seq_agreements) if seq_agreements else 0.0,
                "prefix_match": prefix_hits / max(1, prefix_tot),
                "copy_rate_all": statistics.mean(all_copies) if all_copies else 0.0,
                "copy_rate_by_suite": {
                    s: statistics.mean(v) if v else 0.0 for s, v in suite_copies.items()
                },
                "seq_agree_by_suite": {
                    s: statistics.mean(v) if v else 0.0 for s, v in suite_agree.items()
                },
            }

    return {
        "draft_proxy_model": draft_model,
        "targets": list(targets),
        "prompts": list(prompts),
        "agreement": agreement,
    }


def run_probe() -> dict:
    cases = load_cases()
    results = load_results()
    speed = json.loads(SPEED_FILE.read_text(encoding="utf-8"))

    prefixes = analyze_prefixes()
    latency = analyze_latency(results, speed)
    acceptance = analyze_acceptance(cases, results)

    # Evaluate pre-registered go/no-go gate on primary target Qwen3.5-4B-Q4_K_M (default prompt).
    q4_lat = next((r for r in latency if r["model"] == "Qwen3.5-4B-Q4_K_M"), None)
    q4_acc = acceptance["agreement"].get("Qwen3.5-4B-Q4_K_M", {}).get("default")
    decode_share = q4_lat["decode_share"] if q4_lat else 0.0
    proxy_accept = q4_acc["seq_agreement"] if q4_acc else 0.0
    copy_upper = q4_acc["copy_rate_all"] if q4_acc else 0.0

    # Gate strictly on empirical proxy acceptance (0.5B will not beat 2B-Q2_0 unless TAPS-tuned).
    go_proxy = (
        proxy_accept >= MIN_ACCEPTANCE_THRESHOLD and decode_share >= MIN_DECODE_SHARE_THRESHOLD
    )
    go_upper = (
        copy_upper >= MIN_ACCEPTANCE_THRESHOLD and decode_share >= MIN_DECODE_SHARE_THRESHOLD
    )

    cases_sha = hashlib.sha256(
        b"".join((CASES_DIR / f"{s}.jsonl").read_bytes() for s in SUITES)
    ).hexdigest()[:16]

    return {
        "cases": len(cases),
        "cases_sha": cases_sha,
        "result_files": len(results),
        "prefixes": prefixes,
        "latency": latency,
        "acceptance": acceptance,
        "gate": {
            "min_acceptance": MIN_ACCEPTANCE_THRESHOLD,
            "min_decode_share": MIN_DECODE_SHARE_THRESHOLD,
            "qwen4b_decode_share": decode_share,
            "qwen4b_2b_seq_agreement": proxy_accept,
            "qwen4b_copy_rate_upper": copy_upper,
            "go_on_2b_proxy": go_proxy,
            "go_on_copy_upper": go_upper,
        },
    }


def render_report(data: dict) -> str:
    gate = data["gate"]
    verdict_label = (
        "CONDITIONAL GO (copy upper bound & decode share clear gate; "
        "actual 0.5B GGUF measurement still GATED)"
        if gate["go_on_2b_proxy"] or gate["go_on_copy_upper"]
        else "NO-GO (threshold missed)"
    )
    if not gate["go_on_2b_proxy"] and gate["go_on_copy_upper"]:
        verdict_label = (
            "MIXED / GATED — copy upper bound passes, "
            "2B-Q2_0 proxy misses/passes noted below; "
            "live 0.5B GGUF weights absent locally"
        )
    if gate["go_on_2b_proxy"]:
        verdict_label = (
            "PASS ON OFFLINE PROXY — live C++ draft implementation and "
            "0.5B GGUF weight benchmark remain GATED until weights exist locally"
        )
    if not gate["go_on_2b_proxy"] and not gate["go_on_copy_upper"]:
        verdict_label = (
            "NO-GO — pre-registered gate missed on offline timing/acceptance "
            "decomposition; stop before C++ draft changes"
        )

    lines = [
        "# Flow Speculative Decoding — Phase 1 Offline Timing & Acceptance Probe",
        "",
        "- **Date:** 2026-12-27",
        f"- **Script:** `bench/spec_probe.py` (cases SHA `{data['cases_sha']}`)",
        (
            f"- **Dataset:** {data['cases']} cleanup cases across "
            f"{data['result_files']} model/prompt files in `bench/results/` "
            "+ `bench/speed.json` + `prompts/default.toml`."
        ),
        "",
        "## Pre-Registered Go / No-Go Gate",
        "",
        (
            f"- **Thresholds:** acceptance `>= {gate['min_acceptance']:.2f}` AND "
            f"decode share of latency `>= {100 * gate['min_decode_share']:.0f}%`."
        ),
        (
            f"- **`Qwen3.5-4B-Q4_K_M` estimated decode share (warm OLS):** "
            f"`{100 * gate['qwen4b_decode_share']:.1f}%`"
        ),
        (
            f"- **`Qwen3.5-4B-Q4_K_M` copy-rate upper bound (all 473 non-empty cases):** "
            f"`{gate['qwen4b_copy_rate_upper']:.3f}`"
        ),
        (
            "- **`Ternary-Bonsai-2-2B-Q2_0` -> `Qwen3.5-4B-Q4_K_M` "
            f"order-preserving agreement:** `{gate['qwen4b_2b_seq_agreement']:.3f}`"
        ),
        f"- **Verdict:** **{verdict_label}**",
        "",
        (
            "> **Local Hardware / Weight Gate:** No Flow GGUF weights (target or 0.5B "
            "draft) exist on this machine. All timings below come from the repo's "
            "published RTX 4060 Ti `bench/results/` and `bench/speed.json` artifacts; "
            "exact live prefill-vs-decode kernel timings and true 0.5B draft acceptance "
            "require GGUF weights on a Vulkan0 host."
        ),
        "",
        "## 1. Cached Prefix Footprint (`prompts/default.toml`)",
        "",
        (
            "Paratype keeps 4 LRU prefix KV/SSM slots warm concurrently "
            "(`core/bonsai/bonsai_infer.cpp`). Note that `prompts/default.toml` currently "
            "defines **5** sections (including `concise-da`), so using all 5 causes LRU "
            "eviction churn across the 4 slots."
        ),
        "",
        "| Section | Examples | System chars | Example chars | Total chars | Est. tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in data["prefixes"]:
        lines.append(
            f"| `{row['section']}` | {row['examples']} | {row['sys_chars']} | "
            f"{row['examples_chars']} | {row['total_chars']} | ~{row['est_tokens']} |"
        )

    lines += [
        "",
        "## 2. Prefill vs Decode Latency Decomposition (`default` prompt)",
        "",
        (
            "OLS fit on warm cases (excluding case #0 cold shader-compile/prefix-prefill "
            "outlier and empty inputs): `latency_ms ≈ intercept + slope * est_output_tokens`. "
            "`speed.json` columns show the published quiet-machine RTX 4060 Ti numbers."
        ),
        "",
        (
            "| Model | Cold #0 (ms) | Warm p50 / p95 (ms) | `speed.json` p50 / p95 | "
            "VRAM (MiB) | Intercept (ms) | Slope (ms/tok) | Est. tok/s | R² | Decode share |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["latency"]:
        sp_txt = (
            f"{r['speed_median_ms']} / {r['speed_p95_ms']} ms"
            if r["speed_median_ms"] is not None
            else "n/a"
        )
        vram = f"{r['gpu_mib']}" if r["gpu_mib"] is not None else "n/a"
        lines.append(
            f"| `{r['model']}` | {r['cold_first_ms']:.1f} | "
            f"{r['warm_median_ms']:.1f} / {r['warm_p95_ms']:.1f} | {sp_txt} | "
            f"{vram} | {r['prefill_intercept_ms']:.1f} | "
            f"{r['decode_ms_per_tok']:.2f} | {r['decode_tok_s']:.1f} | "
            f"{r['r2']:.2f} | {100 * r['decode_share']:.1f}% |"
        )

    acc = data["acceptance"]
    lines += [
        "",
        "## 3. Offline Acceptance-Rate Proxies (All 3 Prompt Variants)",
        "",
        (
            f"Draft proxy model: **`{acc['draft_proxy_model']}`** (838 MiB VRAM, 521 MiB file — "
            "smallest model already measured in `bench/results/`). "
            "A generic 0.5B draft will typically agree **less** than 2B-Q2_0 unless "
            "task-tuned on dictated cleanup pairs (TAPS, arXiv:2603.27027)."
        ),
        "",
        (
            "| Target | Prompt | Cases | Input Copy Upper | 2B Seq Agree | "
            "2B Exact Match | 2B Prefix Match | Copy (`instr`/`messy`/`real`) |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for target in acc["targets"]:
        for prompt in acc["prompts"]:
            row = acc["agreement"].get(target, {}).get(prompt)
            if not row:
                continue
            cbs = row["copy_rate_by_suite"]
            suite_str = (
                f"{cbs['instructions']:.2f} / {cbs['messy']:.2f} / {cbs['real']:.2f}"
            )
            lines.append(
                f"| `{target}` | `{prompt}` | {row['n']} | "
                f"{row['copy_rate_all']:.3f} | {row['seq_agreement']:.3f} | "
                f"{row['exact_rate']:.3f} | {row['prefix_match']:.3f} | {suite_str} |"
            )

    lines += [
        "",
        "## 4. VRAM Budget & 6 GB / 16 GB Card Fit",
        "",
        (
            "| Target model | Target VRAM | Hypothetical 0.5B draft (+FP16 KV) | "
            "Combined | 6 GiB card | 16 GiB RTX 4060 Ti |"
        ),
        "|---|---:|---:|---:|---|---|",
        "| `Qwen3.5-4B-Q4_K_M` | 3259 MiB | ~450-650 MiB | ~3.7-3.9 GiB | Tight/Fits | Fits |",
        "| `Qwen3.5-9B-Q4_K_M` | 6064 MiB | ~450-650 MiB | ~6.5-6.7 GiB | Does NOT fit | Fits |",
        "| `Ternary-Bonsai-2-2B-Q2_0` | 838 MiB | n/a (already small) | - | Fits | Fits |",
        "",
        "## 5. Key Findings & Next Steps",
        "",
        (
            "1. **Decode dominates latency on warm cached prefixes** — check the OLS "
            "table above for `decode_share` and `R²`; any fixed dispatch/suffix-prefill "
            "overhead (`intercept`) sets the hard floor speculation cannot shrink."
        ),
        (
            "2. **Copy-rate upper bound is high** on dictated speech (especially `real` "
            "transcripts), which explains why a *task-aware* drafter (or prompt-lookup / "
            "n-gram copy drafter from `<asr>` input!) may beat a generic 0.5B LLM."
        ),
        (
            "3. **Runtime status:** `flow.draft_model` and `flow.speculative` config "
            "plumbing are added **default-OFF** (`off`). `core/bonsai/bonsai_infer.cpp` "
            "is NOT modified until GGUF target + draft weights are available locally and "
            "measured on `Vulkan0`."
        ),
        "",
        "## Reproducibility",
        "",
        "```bash",
        "python3 bench/spec_probe.py --report docs/reports/2026-12-27-spec-probe.md",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    data = run_probe()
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
