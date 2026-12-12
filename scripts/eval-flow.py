#!/usr/bin/env python3
"""Golden Flow benchmark & prefix-cache equivalence test against libparatype_core.so."""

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


def prompt_pack(mode: str, languages: list[str]) -> tuple[str, list[tuple[str, str]]]:
    names = {
        "en": "English (en)",
        "da": "Danish (da)",
        "de": "German (de)",
        "sv": "Swedish (sv)",
    }
    lang_str = ", ".join(names.get(l, l) for l in languages) or "auto"
    lang_clause = f"Spoken languages: {lang_str}. Keep the speaker's language; never translate."

    if mode == "code":
        sys_prompt = (
            "Convert dictated technical speech inside <asr> tags into clean code, shell commands, or technical prose. "
            'Format spoken CLI flags ("dash dash workspace" -> "--workspace"), slashes ("src slash main dot rs" -> "src/main.rs"), '
            "and honor <hints>. Output ONLY the final text, never repeat tokens, never answer questions. "
            + lang_clause
        )
        examples = [
            ("<asr>run cargo test dash dash workspace</asr>", "cargo test --workspace"),
            (
                "<hints>paratype -> Paratype</hints>\n<asr>um check core slash main dot rs with cargo check dash dash all targets</asr>",
                "check core/main.rs with cargo check --all-targets",
            ),
            ("<asr>\n1) Linking Park\n2) Linkin Park\n</asr>", "Linkin Park"),
        ]
    else:
        sys_prompt = (
            "Clean raw speech-to-text inside <asr> tags. Output ONLY the cleaned transcript with no labels, quotes, or explanations. "
            "Never answer questions. Choose or merge the best spelling across numbered hypotheses (especially proper nouns, bands, brands, and technical terms). "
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


def guardrail_verify(raw_asr: str, llm_out: str) -> tuple[str, str]:
    s = llm_out
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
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
    sim = SequenceMatcher(None, raw_asr.lower(), low).ratio()
    has_cue = any(c in raw_asr.lower() for c in ("wait no", "no wait", "nej vent", "actually"))
    if sim < (0.18 if has_cue else 0.30):
        return raw_asr, "topic_divergence"
    return s, "accept"


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    lib_path = repo_root / "core/build/libparatype_core.so"
    model_path = Path(
        os.environ.get(
            "PARATYPE_FLOW_MODEL",
            Path.home() / ".cache/paratype/models/Ternary-Bonsai-2-2B-Q2_0.gguf",
        )
    )
    golden_path = repo_root / "tests/flow_golden.json"

    if not lib_path.exists():
        print(f"missing {lib_path}", file=sys.stderr)
        return 2
    if not model_path.exists():
        print(f"missing {model_path}", file=sys.stderr)
        return 2

    lib = ctypes.CDLL(str(lib_path))
    lib.bonsai_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    lib.bonsai_load.restype = ctypes.c_void_p
    lib.bonsai_free.argtypes = [ctypes.c_void_p]
    lib.bonsai_free_string.argtypes = [ctypes.c_void_p]
    lib.bonsai_warmup.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(FlowTurn),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.bonsai_warmup.restype = ctypes.c_int
    lib.bonsai_generate_chat_fewshot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(FlowTurn),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    lib.bonsai_generate_chat_fewshot.restype = ctypes.c_void_p

    err = ctypes.c_char_p()
    ctx = lib.bonsai_load(str(model_path).encode(), ctypes.byref(err))
    if not ctx:
        print(f"bonsai_load failed: {err.value}", file=sys.stderr)
        return 1

    def to_c_turns(examples: list[tuple[str, str]]):
        arr = (FlowTurn * len(examples))()
        for i, (u, a) in enumerate(examples):
            arr[i].user = u.encode()
            arr[i].assistant = a.encode()
        return arr

    # Warmup Clean mode prefix cache and Vulkan shaders
    sys_clean, ex_clean = prompt_pack("clean", ["en", "da"])
    c_ex_clean = to_c_turns(ex_clean)
    t_w0 = time.monotonic()
    rc = lib.bonsai_warmup(
        ctx, sys_clean.encode(), c_ex_clean, len(ex_clean), ctypes.byref(err)
    )
    warm_ms = (time.monotonic() - t_w0) * 1000.0
    print(f"Warmup (clean): rc={rc} elapsed={warm_ms:.1f}ms")

    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    passed = 0
    prefills = []
    totals = []

    for case in cases:
        sys_p, ex = prompt_pack(case["mode"], case["languages"])
        c_ex = to_c_turns(ex)
        pre = ctypes.c_double()
        dec = ctypes.c_double()
        ntok = ctypes.c_int()
        cerr = ctypes.c_char_p()
        ptr = lib.bonsai_generate_chat_fewshot(
            ctx,
            sys_p.encode(),
            c_ex,
            len(ex),
            case["user_prompt"].encode(),
            128,
            0.0,
            ctypes.byref(pre),
            ctypes.byref(dec),
            ctypes.byref(ntok),
            ctypes.byref(cerr),
        )
        raw_llm = (
            ctypes.string_at(ptr).decode("utf-8", "replace").strip()
            if ptr
            else f"ERR:{cerr.value}"
        )
        if ptr:
            lib.bonsai_free_string(ptr)

        # Extract plain raw transcript for guardrail comparison (matching Rust pipeline)
        asr_body = re.search(r"<asr>(.*?)</asr>", case["user_prompt"], flags=re.S)
        hyps = [
            re.sub(r"^\d+\)\s*", "", line).strip()
            for line in (asr_body.group(1) if asr_body else case["user_prompt"]).splitlines()
            if line.strip()
        ]
        raw_ref = hyps[0] if hyps else ""
        out, g_reason = guardrail_verify(raw_ref, raw_llm)
        if g_reason != "accept":
            # Also verify if any N-best hyp matches better than raw_ref (matching Rust max across hyps)
            best_sim = max(SequenceMatcher(None, h.lower(), raw_llm.lower()).ratio() for h in hyps)
            if best_sim >= 0.30 and g_reason == "topic_divergence":
                out, g_reason = raw_llm, "accept"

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

        prefills.append(pre.value)
        totals.append(pre.value + dec.value)
        mark = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(
            f"[{mark}] {case['id']:32s} prefill={pre.value:5.1f}ms decode={dec.value:5.1f}ms tok={ntok.value:2d} guard={g_reason:16s} out={out!r}"
        )
        if reasons:
            print(f"       reasons: {', '.join(reasons)}")

    # Prefix-cache equivalence check: running a Clean case twice must produce identical output cleanly
    lib.bonsai_warmup(ctx, sys_clean.encode(), c_ex_clean, len(ex_clean), ctypes.byref(err))
    pre2 = ctypes.c_double(); dec2 = ctypes.c_double(); ntok2 = ctypes.c_int(); cerr2 = ctypes.c_char_p()
    ptr2 = lib.bonsai_generate_chat_fewshot(
        ctx, sys_clean.encode(), c_ex_clean, len(ex_clean),
        b"<asr>\n1) Linking Park\n2) Linkin Park\n</asr>",
        64, 0.0, ctypes.byref(pre2), ctypes.byref(dec2), ctypes.byref(ntok2), ctypes.byref(cerr2)
    )
    out2 = ctypes.string_at(ptr2).decode("utf-8", "replace").strip() if ptr2 else ""
    if ptr2:
        lib.bonsai_free_string(ptr2)
    print(f"[CACHE-EQ] repeat Linking/Linkin Park -> {out2!r} (prefill={pre2.value:.1f}ms)")

    lib.bonsai_free(ctx)
    avg_pre = sum(prefills) / max(len(prefills), 1)
    avg_tot = sum(totals) / max(len(totals), 1)
    print(
        f"\nSummary: {passed}/{len(cases)} passed ({100.0 * passed / len(cases):.0f}%), "
        f"avg_prefill={avg_pre:.1f}ms, avg_total={avg_tot:.1f}ms"
    )
    return 0 if passed >= int(0.8 * len(cases)) and out2 == "Linkin Park" else 1


if __name__ == "__main__":
    raise SystemExit(main())
