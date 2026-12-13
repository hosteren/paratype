#!/usr/bin/env python3
"""Zero-leakage 40-case Flow LLM benchmark with WER, Punct CER, p50/p95, and VRAM telemetry."""

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path


class FlowTurn(ctypes.Structure):
    _fields_ = [("user", ctypes.c_char_p), ("assistant", ctypes.c_char_p)]


DA_WORDS = {
    "jeg", "ikke", "det", "på", "også", "gider", "skal", "hvad", "hvor", "eller",
    "øh", "øhm", "altså", "nej", "vent", "tak", "kan", "vil", "har", "til",
    "med", "vi", "du", "er", "en", "et", "morgen", "aften", "tirsdag", "mandag",
}
EN_ONLY_STOPWORDS = {
    "the", "you", "your", "is", "are", "do", "does", "what", "should", "would",
    "this", "that", "short", "table", "hammer", "give", "point", "with", "and",
}


def detect_utterance_language(hyps: list[str], languages: list[str]) -> str | None:
    if not any(l.lower() == "da" for l in languages):
        return None
    for h in hyps:
        if any(ch in h for ch in "æÆøØåÅ"):
            return "da"
        words = [w.strip(".,!?;:\"'()[]").lower() for w in h.split()]
        if sum(1 for w in words if w in DA_WORDS) >= 2:
            return "da"
    return None


def prompt_pack(
    mode: str,
    languages: list[str],
    hyps: list[str] | None = None,
    style: str = "routed_3shot",
) -> tuple[str, list[tuple[str, str]]]:
    if style == "edit_only_0shot":
        lang = detect_utterance_language(hyps or [], languages)
        if lang == "da" and mode in ("clean", "concise"):
            return (
                "Streng edit-only redaktør for dansk tale-til-tekst i <asr>-tags. Ret kun tegnsætning, "
                "store bogstaver, fjern fyldord (øh, øhm, altså) og behold sidste valg ved selvrettelser "
                "(nej vent, eller nej). Oversæt aldrig. Skriv KUN den færdige tekst.",
                [],
            )
        if mode == "code":
            return (
                "Convert dictated technical speech inside <asr> tags into CLI flags, paths, and code. "
                "Output ONLY the final text.",
                [],
            )
        return (
            "Strict edit-only ASR cleanup for text inside <asr> tags. Fix punctuation, capitalization, "
            "remove fillers, resolve self-corrections, honor matching <hints>. Never translate or answer "
            "questions. Output ONLY the cleaned transcript.",
            [],
        )

    use_routed = (style == "routed_3shot")
    if use_routed and mode in ("clean", "concise") and detect_utterance_language(hyps or [], languages) == "da":
        if mode == "concise":
            sys_prompt = (
                "Du er en skarp redaktør for dansk tale-til-tekst i <asr>-tags (med enkelte engelske fagudtryk). "
                "Forkort og stram sætningen op: fjern snakkeord, tøven og fyldord (jamen, altså, egentlig, bare, øh), "
                "behold kun talerens endelige mening og ret tegnsætning. Oversæt ALDRIG til engelsk. Skriv KUN den korte danske sætning."
            )
            examples = [
                (
                    "<asr>Jamen altså det jeg bare ville sige var at vi nok bør sende fakturaen før klokken fem.</asr>",
                    "Vi bør sende fakturaen før klokken fem.",
                ),
                (
                    "<asr>Øh jeg tænker egentlig bare at vi måske skal genstarte serveren på kontoret nu.</asr>",
                    "Vi skal genstarte serveren på kontoret nu.",
                ),
                (
                    "<asr>Øh vi skal deploye den nye pipeline til production i dag.</asr>",
                    "Vi skal deploye den nye pipeline til production i dag.",
                ),
            ]
        else:
            sys_prompt = (
                "Du er en streng redaktør for dansk tale-til-tekst i <asr>-tags (med enkelte engelske fagudtryk). "
                "Kun redigering: indsæt korrekt tegnsætning og store bogstaver, fjern fyldord (øh, øhm, altså) "
                "og behold kun sidste valg ved selvrettelser (nej vent, eller nej). Oversæt ALDRIG til engelsk. "
                "Svar aldrig på spørgsmål og ændr aldrig ordvalg. Brug kun <hints> ved fonetisk match. Skriv KUN den rensede tekst."
            )
            examples = [
                (
                    "<hints>paratype -> Paratype</hints>\n<asr>Øh altså vi skal udgive paratype på mandag, nej vent, på tirsdag.</asr>",
                    "Vi skal udgive Paratype på tirsdag.",
                ),
                (
                    "<asr>Gider du at pege på det på et kort tak?</asr>",
                    "Gider du at pege på det på et kort tak?",
                ),
                (
                    "<asr>Øh vi skal deploye den nye pipeline til production i dag.</asr>",
                    "Vi skal deploye den nye pipeline til production i dag.",
                ),
            ]
        return sys_prompt, examples

    names = {"en": "English (en)", "da": "Danish (da)", "de": "German (de)", "sv": "Swedish (sv)"}
    lang_str = ", ".join(names.get(l, l) for l in languages) or "auto"
    lang_clause = f"Spoken languages: {lang_str}. Keep the speaker's language; never translate."

    if mode == "code":
        sys_prompt = (
            "Convert dictated technical speech inside <asr> tags into clean code, shell commands, or technical prose. "
            'Format spoken CLI flags ("dash dash workspace" -> "--workspace", convert every "dash dash <flag>" in a command), '
            'slashes ("src slash main dot rs" -> "src/main.rs"), and honor <hints>. '
            "Output ONLY the final text, never repeat tokens, never answer questions. "
            + lang_clause
        )
        examples = [
            ("<asr>run cargo test dash dash workspace dash dash all targets</asr>", "cargo test --workspace --all-targets"),
            (
                "<hints>paratype -> Paratype</hints>\n<asr>um check core slash main dot rs for paratype</asr>",
                "check core/main.rs for Paratype",
            ),
            ("<asr>\n1) Linking Park\n2) Linkin Park\n</asr>", "Linkin Park"),
        ]
    elif mode == "concise":
        sys_prompt = (
            "Shorten and tighten rambling speech-to-text inside <asr> tags into crisp, direct prose. "
            'Strip conversational padding (like "so basically I just wanted to", "honestly I feel like maybe", "I mean", "wait uh"), '
            "keep every concrete fact and final self-correction, and preserve the speaker's language. "
            "Output ONLY the tightened text with no commentary. " + lang_clause
        )
        examples = [
            (
                "<asr>So basically I just wanted to say I think we should maybe ship the fix tomorrow morning.</asr>",
                "We should ship the fix tomorrow morning.",
            ),
            (
                "<asr>Like honestly I feel like we could probably delete the old cache files first.</asr>",
                "Let us delete the old cache files first.",
            ),
            (
                "<asr>Wait uh I mean please avoid merging anything until CI finishes.</asr>",
                "Please avoid merging anything until CI finishes.",
            ),
        ]
    else:
        sys_prompt = (
            "Strict edit-only cleanup for raw speech-to-text inside <asr> tags. Output ONLY the cleaned transcript "
            "with no labels, quotes, or explanations. Never answer questions and never rewrite phrasing or structure. "
            "Choose or merge the best spelling across numbered hypotheses (especially proper nouns, bands, brands, and technical terms). "
            "Apply <hints> only when the speaker actually said a phonetically similar phrase. "
            "NEVER invent or alter a proper noun or name unless the exact spelling appears in <hints> or another numbered hypothesis. "
            "Delete filler words (um, uh, like, eh, øh, alltså, altså) and keep only the speaker's final choice on self-corrections. "
            + lang_clause
        )
        examples = [
            ("<asr>\n1) Linking Park\n2) Linkin Park\n</asr>", "Linkin Park"),
            (
                "<hints>Bowlin -> Ballen</hints>\n<asr>Um, so yeah, let us watch Mister Bowlin at three, wait no, four pm.</asr>",
                "Let us watch Mister Ballen at four pm.",
            ),
            (
                "<hints>paratype -> Paratype</hints>\n<asr>Øh altså vi skal udgive paratype på mandag, nej vent, på tirsdag.</asr>",
                "Vi skal udgive Paratype på tirsdag.",
            ),
            (
                "<asr>Should we ship this on Monday or wait until Tuesday?</asr>",
                "Should we ship this on Monday or wait until Tuesday?",
            ),
        ]
    return sys_prompt, examples


def _words(s: str) -> list[str]:
    return [w.strip(".,!?;:\"'()[]").lower() for w in s.split() if w.strip(".,!?;:\"'()[]")]


def _has_nordic(s: str) -> bool:
    return any(ch in s for ch in "æÆøØåÅäÄöÖ")


def _max_word_overlap(hyps: list[str], cleaned_words: list[str]) -> float:
    if not cleaned_words:
        return 1.0
    best = 0.0
    for h in hyps:
        rw = _words(h)
        if not rw:
            continue
        hits = sum(
            1
            for cw in cleaned_words
            if any(cw == r or SequenceMatcher(None, cw, r).ratio() >= 0.72 for r in rw)
        )
        best = max(best, hits / len(cleaned_words))
    return best


def guardrail_verify(hyps: list[str], llm_out: str, mode: str = "clean") -> tuple[str, str]:
    raw_asr = hyps[0] if hyps else ""
    s = re.sub(r"<think>.*?</think>", "", llm_out, flags=re.S)
    if "</think>" in s:
        before, after = s.rsplit("</think>", 1)
        s = after.strip() or before.strip()
    for tag in ("<asr>", "</asr>", "<hints>", "</hints>"):
        s = s.replace(tag, "")
    s = s.strip()
    if not s:
        return raw_asr, "blank"
    low = s.lower()
    for bad in (
        "i cannot", "i can't", "sorry,", "i won't follow", "here is", "why don't",
        "her er en vittighed", "hvorfor ", "jeg kan ikke",
    ):
        if low.startswith(bad) and not raw_asr.lower().startswith(bad):
            return raw_asr, "refusal_or_assistant"
    if len(s) > int(len(raw_asr) * 1.6) + 18:
        return raw_asr, "bloat"

    rw = _words(raw_asr)
    cw = _words(s)
    overlap = _max_word_overlap(hyps, cw)
    raw_da = _has_nordic(raw_asr) or sum(1 for w in rw if w in DA_WORDS) >= 2
    en_stops = sum(1 for w in cw if w in EN_ONLY_STOPWORDS and w not in rw)
    if raw_da and not _has_nordic(s) and overlap < 0.30 and en_stops >= 2:
        return raw_asr, "language_flip"

    has_cue = any(c in raw_asr.lower() for c in ("wait no", "no wait", "nej vent", "eller nej", "undskyld jeg mente", "actually"))
    if mode != "code" and raw_asr.rstrip().endswith("?") and not s.rstrip().endswith("?") and not has_cue:
        return raw_asr, "question_answered"

    sim = max((SequenceMatcher(None, h.lower(), low).ratio() for h in hyps), default=0.0)
    if sim < (0.18 if has_cue else 0.30):
        return raw_asr, "topic_divergence"
    if mode != "code" and len(rw) >= 4 and len(cw) >= 4 and overlap < (0.15 if has_cue else 0.25):
        return raw_asr, "word_overlap_collapse"
    return s, "accept"


def levenshtein_dp(a: list, b: list) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def norm_words(s: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", " ", s.lower(), flags=re.U)
    return cleaned.split()


def pct_percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def query_gpu_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to Flow GGUF model")
    parser.add_argument("--suite", default="tests/flow_benchmark_v2.json")
    parser.add_argument("--prompt-style", choices=["routed_3shot", "edit_only_0shot", "en_4shot"], default="routed_3shot")
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--dynamic-cap", action="store_true")
    parser.add_argument("--fast-path-max-words", type=int, default=0)
    parser.add_argument("--json-out", help="Write structured JSON metrics")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    lib_path = repo_root / "core/build/libparatype_core.so"
    suite_path = (repo_root / args.suite) if not Path(args.suite).is_absolute() else Path(args.suite)
    model_path = Path(args.model)

    if not lib_path.exists() or not model_path.exists() or not suite_path.exists():
        print(f"Missing required path: lib={lib_path.exists()} model={model_path.exists()} suite={suite_path.exists()}", file=sys.stderr)
        return 2

    lib = ctypes.CDLL(str(lib_path))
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

    vram0 = query_gpu_vram_mib()
    err = ctypes.c_char_p()
    t0 = time.monotonic()
    ctx = lib.bonsai_load(str(model_path).encode(), ctypes.byref(err))
    load_ms = (time.monotonic() - t0) * 1000.0
    if not ctx:
        msg = err.value.decode("utf-8", "replace") if err.value else "unknown error"
        print(f"[ERROR] {model_path.name}: load failed: {msg}")
        if args.json_out:
            Path(args.json_out).write_text(json.dumps({"model": model_path.name, "error": msg}))
        return 1

    def to_c_turns(examples):
        arr = (FlowTurn * len(examples))()
        for i, (u, a) in enumerate(examples):
            arr[i].user = u.encode()
            arr[i].assistant = a.encode()
        return arr

    # Pre-warm up to 4 prefix slots (en clean, da clean, concise/da, code)
    tw0 = time.monotonic()
    for mode, hyps in [("clean", []), ("clean", ["Øh altså"]), ("concise", ["Øh altså"]), ("code", [])]:
        sp, ex = prompt_pack(mode, ["en", "da"], hyps, style=args.prompt_style)
        lib.bonsai_warmup(ctx, sp.encode(), to_c_turns(ex), len(ex), ctypes.byref(err))
    warm_ms = (time.monotonic() - tw0) * 1000.0
    vram_after_warm = query_gpu_vram_mib()
    vram_delta = (vram_after_warm - vram0) if (vram0 is not None and vram_after_warm is not None) else None

    cases = json.loads(suite_path.read_text(encoding="utf-8"))
    passed = 0
    da_passed = 0
    da_total = 0
    da_corr_passed = 0
    da_corr_total = 0
    code_passed = 0
    code_total = 0
    concise_passed = 0
    concise_total = 0
    rejects = 0
    wer_err = 0
    wer_ref = 0
    cer_err = 0
    cer_ref = 0
    prefills, decodes, totals, tokens_sum, decode_ms_sum = [], [], [], 0, 0.0

    for case in cases:
        asr_body = re.search(r"<asr>(.*?)</asr>", case["user_prompt"], flags=re.S)
        hyps = [
            re.sub(r"^\d+\)\s*", "", line).strip()
            for line in (asr_body.group(1) if asr_body else case["user_prompt"]).splitlines()
            if line.strip()
        ]
        raw_asr = hyps[0] if hyps else ""
        has_hints = "<hints>" in case["user_prompt"]

        # Optional fast-path bypass simulation
        raw_w = raw_asr.split()
        fillers = {"um", "uh", "er", "ah", "eh", "øh", "øhm", "altså", "liksom", "like", "yeah"}
        if (
            args.fast_path_max_words > 0
            and len(hyps) <= 1
            and not has_hints
            and len(raw_w) <= args.fast_path_max_words
            and not any(w.strip(".,!?").lower() in fillers for w in raw_w)
            and case["mode"] == "clean"
        ):
            out = raw_asr
            raw_llm = raw_asr
            g_reason = "fast_path"
            pre_v = 0.0
            dec_v = 0.0
            tok_v = 0
        else:
            sys_p, ex = prompt_pack(case["mode"], case["languages"], hyps, style=args.prompt_style)
            max_tok = min(256, max(24, len(raw_w) * 3 + 24)) if args.dynamic_cap else 128
            c_ex = to_c_turns(ex)
            pre = ctypes.c_double(); dec = ctypes.c_double(); ntok = ctypes.c_int(); cerr = ctypes.c_char_p()
            ptr = lib.bonsai_generate_chat_fewshot(
                ctx, sys_p.encode(), c_ex, len(ex), case["user_prompt"].encode(),
                max_tok, args.temp, ctypes.byref(pre), ctypes.byref(dec), ctypes.byref(ntok), ctypes.byref(cerr),
            )
            raw_llm = ctypes.string_at(ptr).decode("utf-8", "replace").strip() if ptr else f"ERR:{cerr.value}"
            if ptr:
                lib.bonsai_free_string(ptr)
            out, g_reason = guardrail_verify(hyps, raw_llm, mode=case["mode"])
            if g_reason != "accept":
                rejects += 1
            pre_v, dec_v, tok_v = pre.value, dec.value, ntok.value

        ok = True
        reasons = []
        if "expected_exact" in case and out != case["expected_exact"]:
            ok = False
            reasons.append(f"expected exact {case['expected_exact']!r}")
        for sub in case.get("expected_contains", []):
            if sub.lower() not in out.lower():
                ok = False
                reasons.append(f"missing {sub!r}")
        for bad in case.get("forbidden", []):
            hit = re.search(rf"\b{re.escape(bad.lower())}\b", out.lower(), flags=re.U) if bad.replace(" ", "").isalnum() else (bad.lower() in out.lower())
            if hit:
                ok = False
                reasons.append(f"forbidden {bad!r}")

        gold = case.get("gold", "")
        if gold:
            rw = norm_words(gold)
            hw = norm_words(out)
            wer_err += levenshtein_dp(rw, hw)
            wer_ref += max(1, len(rw))
            cer_err += levenshtein_dp(list(gold), list(out))
            cer_ref += max(1, len(gold))

        cat = case["category"]
        if cat in ("da_clean", "da_self_correction", "da_en_codeswitch"):
            da_total += 1
            if ok:
                da_passed += 1
        if cat == "da_self_correction":
            da_corr_total += 1
            if ok:
                da_corr_passed += 1
        if cat == "code_mode":
            code_total += 1
            if ok:
                code_passed += 1
        if cat == "concise_mode":
            concise_total += 1
            if ok:
                concise_passed += 1
        if ok:
            passed += 1

        prefills.append(pre_v)
        decodes.append(dec_v)
        totals.append(pre_v + dec_v)
        tokens_sum += tok_v
        decode_ms_sum += dec_v

        if not args.quiet:
            mark = "PASS" if ok else "FAIL"
            print(
                f"[{mark}] {case['id']:30s} pre={pre_v:5.1f} dec={dec_v:5.1f} tok={tok_v:2d} "
                f"guard={g_reason:20s} out={out!r}"
            )
            if reasons:
                print(f"       reasons: {', '.join(reasons)} (raw_llm={raw_llm!r})")

    vram_peak = query_gpu_vram_mib()
    if vram0 is not None and vram_peak is not None:
        vram_delta = max(vram_delta or 0, vram_peak - vram0)

    lib.bonsai_free(ctx)
    n = max(len(cases), 1)
    size_mib = model_path.stat().st_size / (1024 * 1024)
    tok_s = (tokens_sum * 1000.0 / decode_ms_sum) if decode_ms_sum > 0 else 0.0
    summary = {
        "model": model_path.name,
        "style": args.prompt_style,
        "dynamic_cap": args.dynamic_cap,
        "fast_path_max_words": args.fast_path_max_words,
        "size_mib": round(size_mib, 1),
        "load_ms": round(load_ms, 1),
        "warm_ms": round(warm_ms, 1),
        "vram_delta_mib": vram_delta,
        "passed": passed,
        "total": len(cases),
        "da_passed": da_passed,
        "da_total": da_total,
        "da_corr_passed": da_corr_passed,
        "da_corr_total": da_corr_total,
        "code_passed": code_passed,
        "code_total": code_total,
        "concise_passed": concise_passed,
        "concise_total": concise_total,
        "norm_wer_pct": round(100.0 * wer_err / max(wer_ref, 1), 2),
        "punct_cer_pct": round(100.0 * cer_err / max(cer_ref, 1), 2),
        "avg_pre_ms": round(sum(prefills) / n, 1),
        "avg_dec_ms": round(sum(decodes) / n, 1),
        "avg_tot_ms": round(sum(totals) / n, 1),
        "p50_tot_ms": round(pct_percentile(totals, 50), 1),
        "p95_tot_ms": round(pct_percentile(totals, 95), 1),
        "tok_per_s": round(tok_s, 1),
        "guard_rejects": rejects,
    }
    print(
        f"Summary ({summary['model']} | {args.prompt_style}): "
        f"{passed}/{len(cases)} ({100*passed/n:.0f}%), DA={da_passed}/{da_total}, "
        f"DA-Corr={da_corr_passed}/{da_corr_total}, Code={code_passed}/{code_total}, "
        f"Concise={concise_passed}/{concise_total}, WER={summary['norm_wer_pct']}%, "
        f"CER={summary['punct_cer_pct']}%, load={load_ms:.0f}ms, warm={warm_ms:.0f}ms, "
        f"p50={summary['p50_tot_ms']}ms, p95={summary['p95_tot_ms']}ms, "
        f"tok/s={summary['tok_per_s']}, vram+={vram_delta}MiB, rejects={rejects}"
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
