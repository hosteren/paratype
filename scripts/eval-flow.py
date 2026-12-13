#!/usr/bin/env python3
"""Golden Flow benchmark & prefix-cache equivalence test against libparatype_core.so."""

import argparse
import ctypes
import json
import os
import re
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


def prompt_pack(mode: str, languages: list[str], hyps: list[str] | None = None) -> tuple[str, list[tuple[str, str]]]:
    if mode in ("clean", "concise") and detect_utterance_language(hyps or [], languages) == "da":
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


def guardrail_verify(hyps: list[str], llm_out: str) -> tuple[str, str]:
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
    for bad in ("i cannot", "i can't", "sorry,", "i won't follow", "here is", "why don't"):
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

    has_cue = any(c in raw_asr.lower() for c in ("wait no", "no wait", "nej vent", "actually"))
    if len(rw) >= 4 and len(cw) >= 4 and overlap < (0.15 if has_cue else 0.25):
        return raw_asr, "word_overlap_collapse"

    sim = max((SequenceMatcher(None, h.lower(), low).ratio() for h in hyps), default=0.0)
    if sim < (0.18 if has_cue else 0.30):
        return raw_asr, "topic_divergence"
    return s, "accept"


def load_lib(lib_path: Path):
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
    return lib


def to_c_turns(examples: list[tuple[str, str]]):
    arr = (FlowTurn * len(examples))()
    for i, (u, a) in enumerate(examples):
        arr[i].user = u.encode()
        arr[i].assistant = a.encode()
    return arr


def eval_one_model(lib, model_path: Path, cases: list[dict], verbose: bool = True) -> dict:
    size_mib = model_path.stat().st_size / (1024 * 1024)
    err = ctypes.c_char_p()
    t_load0 = time.monotonic()
    ctx = lib.bonsai_load(str(model_path).encode(), ctypes.byref(err))
    load_ms = (time.monotonic() - t_load0) * 1000.0
    if not ctx:
        msg = err.value.decode("utf-8", "replace") if err.value else "unknown error"
        if verbose:
            print(f"[ERROR] {model_path.name}: load failed: {msg}")
        return {
            "name": model_path.name, "size_mib": size_mib, "load_ms": load_ms,
            "error": msg, "passed": 0, "total": len(cases), "da_passed": 0, "da_total": 0,
            "avg_pre": 0.0, "avg_dec": 0.0, "avg_tot": 0.0, "rejects": 0,
        }

    # Warm EN + DA prefixes so both prefix slots are hot.
    sys_en, ex_en = prompt_pack("clean", ["en", "da"], [])
    lib.bonsai_warmup(ctx, sys_en.encode(), to_c_turns(ex_en), len(ex_en), ctypes.byref(err))
    sys_da, ex_da = prompt_pack("clean", ["en", "da"], ["Øh skal vi"])
    lib.bonsai_warmup(ctx, sys_da.encode(), to_c_turns(ex_da), len(ex_da), ctypes.byref(err))

    passed = 0
    da_passed = 0
    da_total = 0
    rejects = 0
    prefills, decodes, totals = [], [], []

    for case in cases:
        asr_body = re.search(r"<asr>(.*?)</asr>", case["user_prompt"], flags=re.S)
        hyps = [
            re.sub(r"^\d+\)\s*", "", line).strip()
            for line in (asr_body.group(1) if asr_body else case["user_prompt"]).splitlines()
            if line.strip()
        ]
        sys_p, ex = prompt_pack(case["mode"], case["languages"], hyps)
        c_ex = to_c_turns(ex)
        pre = ctypes.c_double(); dec = ctypes.c_double(); ntok = ctypes.c_int(); cerr = ctypes.c_char_p()
        ptr = lib.bonsai_generate_chat_fewshot(
            ctx, sys_p.encode(), c_ex, len(ex), case["user_prompt"].encode(),
            128, 0.0, ctypes.byref(pre), ctypes.byref(dec), ctypes.byref(ntok), ctypes.byref(cerr),
        )
        raw_llm = ctypes.string_at(ptr).decode("utf-8", "replace").strip() if ptr else f"ERR:{cerr.value}"
        if ptr:
            lib.bonsai_free_string(ptr)

        out, g_reason = guardrail_verify(hyps, raw_llm)
        if g_reason != "accept":
            rejects += 1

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
            if bad.lower() in out.lower():
                ok = False
                reasons.append(f"forbidden {bad!r}")

        is_da = case.get("category") == "danish_clean" or case["id"].startswith("da_")
        if is_da:
            da_total += 1
            if ok:
                da_passed += 1
        if ok:
            passed += 1
        prefills.append(pre.value)
        decodes.append(dec.value)
        totals.append(pre.value + dec.value)
        if verbose:
            mark = "PASS" if ok else "FAIL"
            print(
                f"[{mark}] {case['id']:32s} prefill={pre.value:5.1f}ms decode={dec.value:5.1f}ms "
                f"tok={ntok.value:2d} guard={g_reason:20s} out={out!r}"
            )
            if reasons:
                print(f"       reasons: {', '.join(reasons)} (raw_llm={raw_llm!r})")

    lib.bonsai_free(ctx)
    n = max(len(cases), 1)
    return {
        "name": model_path.name,
        "size_mib": size_mib,
        "load_ms": load_ms,
        "passed": passed,
        "total": len(cases),
        "da_passed": da_passed,
        "da_total": da_total,
        "avg_pre": sum(prefills) / n,
        "avg_dec": sum(decodes) / n,
        "avg_tot": sum(totals) / n,
        "rejects": rejects,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", help="Path(s) to Flow GGUF models to benchmark")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    lib_path = repo_root / "core/build/libparatype_core.so"
    golden_path = repo_root / "tests/flow_golden.json"
    if not lib_path.exists():
        print(f"missing {lib_path}", file=sys.stderr)
        return 2

    default_model = Path(
        os.environ.get(
            "PARATYPE_FLOW_MODEL",
            Path.home() / ".cache/paratype/models/Ternary-Bonsai-2-2B-Q2_0.gguf",
        )
    )
    models = [Path(p) for p in args.model] if args.model else [default_model]
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    lib = load_lib(lib_path)

    rows = []
    for m in models:
        if not m.exists():
            print(f"missing model: {m}", file=sys.stderr)
            rows.append({"name": m.name, "error": "missing file", "size_mib": 0, "load_ms": 0,
                         "passed": 0, "total": len(cases), "da_passed": 0, "da_total": 0,
                         "avg_pre": 0, "avg_dec": 0, "avg_tot": 0, "rejects": 0})
            continue
        if len(models) > 1:
            print(f"\n=== Benchmarking {m.name} ===")
        res = eval_one_model(lib, m, cases, verbose=not args.quiet)
        rows.append(res)
        if not res.get("error"):
            print(
                f"Summary ({res['name']}): {res['passed']}/{res['total']} ({100*res['passed']/res['total']:.0f}%), "
                f"DA={res['da_passed']}/{res['da_total']}, load={res['load_ms']:.0f}ms, "
                f"avg_pre={res['avg_pre']:.1f}ms, avg_dec={res['avg_dec']:.1f}ms, "
                f"avg_tot={res['avg_tot']:.1f}ms, guard_rejects={res['rejects']}"
            )

    if len(rows) > 1:
        print("\n| Model | Size MiB | Load ms | Avg Prefill | Avg Decode | Avg Total | Overall | Danish | Guard Rejects |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            if r.get("error"):
                print(f"| `{r['name']}` | {r['size_mib']:.0f} | ERR | - | - | - | ERR | - | {r['error']} |")
            else:
                print(
                    f"| `{r['name']}` | {r['size_mib']:.0f} | {r['load_ms']:.0f} | {r['avg_pre']:.1f}ms | "
                    f"{r['avg_dec']:.1f}ms | {r['avg_tot']:.1f}ms | {r['passed']}/{r['total']} | "
                    f"{r['da_passed']}/{r['da_total']} | {r['rejects']} |"
                )

    return 0 if any(r.get("passed", 0) >= int(0.8 * len(cases)) for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
