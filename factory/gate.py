"""The factory's gate: decides whether a merged model is worth keeping.

Pure functions on word-error numbers, so the rules can be tested without models
or audio. `test_gate.py` feeds it bad results and checks that each is refused.
"""

from __future__ import annotations

# How many percentage points a single language may trail the best parent.
MAX_LANGUAGE_LOSS = 1.0


def wer(score: dict, group: str) -> float:
    entry = score["wer"][group]
    return 100.0 * entry["errors"] / entry["words"]


def judge(candidate: dict, parents: list[dict], languages: list[str]) -> list[str]:
    """Returns the reasons to refuse `candidate`; an empty list means it passes.

    `candidate` and `parents` are `paratype score` results on the same clips.
    """
    reasons: list[str] = []
    if not parents:
        return ["no parents to compare with"]
    if candidate.get("failed"):
        reasons.append(f"{candidate['failed']} clips could not be transcribed")
    if candidate.get("loops"):
        reasons.append(f"{candidate['loops']} clips came out as repetition loops")
    for other in parents:
        if other.get("clips") != candidate.get("clips"):
            return reasons + ["parents were scored on different clips"]
    missing = [g for g in ["all", *languages] if any(g not in s["wer"] for s in [candidate, *parents])]
    if missing:
        return reasons + [f"no score for {', '.join(missing)}"]

    best_parent = min(wer(p, "all") for p in parents)
    if wer(candidate, "all") >= best_parent:
        reasons.append(
            f"combined error {wer(candidate, 'all'):.2f}% does not beat the best parent's {best_parent:.2f}%"
        )
    for language in languages:
        limit = min(wer(p, language) for p in parents) + MAX_LANGUAGE_LOSS
        if wer(candidate, language) > limit:
            reasons.append(f"{language} error {wer(candidate, language):.2f}% is over the limit of {limit:.2f}%")
    return reasons
