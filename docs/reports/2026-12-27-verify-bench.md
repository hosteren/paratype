# Round-Trip Verifier Fault-Injection Benchmark

- **Date:** 2026-12-27
- **Script:** `bench/verify_bench.py` (seed `20261227`, cases SHA `bfcc1e89844b5ee5`)
- **Dataset:** 474 cleanup cases across 21 model/prompt result files (9601 accepted outputs scored across `default`, `minimal`, `previous`).

## Method & Local Constraints

No GGUF Flow/STT model weights or local TTS engine are present on this machine, so the three candidate verifiers are scored offline on the existing `bench/results/` outputs:

- **`token_diff` (exact runtime candidate):** Pure deterministic token-diff guardrail mirroring the allocation-light Rust `verify_cleanup()` implementation (`flow_verify = "diff"`).
- **`restt_align` (offline proxy):** Text-level phonetic-key + digit alignment proxy modeling local re-STT round-trip comparison (no audio round-trip synthesis was run).
- **`logprob_proxy` (offline proxy):** Heuristic surprisal / length-ratio proxy standing in for live target-vs-draft token log-probability ratios.

## False-Alarm Rate on Unmodified Clean Outputs

Lower is better (target: `<= 2.0%`). Note: across all 7 models, weaker `Q1_0`/`Q2_0` runs include genuine word corruptions and dropped clauses that inflate raw trigger rates.

| Verifier | All accepted | `default` | `minimal` | `previous` | `instructions` | `messy` | `real` | Top reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `token_diff` | 12.6% (1207/9601) | 10.5% | 15.5% | 11.9% | 7.7% | 15.1% | 11.8% | drop=929, insert=84, swap=194 |
| `restt_align` | 28.2% (2704/9601) | 24.8% | 33.7% | 26.2% | 18.8% | 36.6% | 23.0% | drop=2290, insert=71, swap=343 |
| `logprob_proxy` | 10.5% (1011/9601) | 11.2% | 10.3% | 10.1% | 21.8% | 14.1% | 3.0% | drop=711, insert=71, swap=229 |

## Per-Fault Catch Rates

Higher is better (target: `>= 90.0%` on `drop_content_word`).

| Fault | Trials | `token_diff` | `restt_align` (proxy) | `logprob_proxy` (proxy) | Missed by ALL |
|---|---:|---:|---:|---:|---:|
| `drop_content_word` | 9492 | 78.7% (7471/9492) | 84.7% (8040/9492) | 14.7% (1391/9492) | 14.4% (1363) |
| `drop_self_correction` | 2394 | 23.6% (566/2394) | 51.0% (1220/2394) | 15.0% (358/2394) | 46.7% (1119) |
| `swap_name` | 4746 | 92.9% (4408/4746) | 99.8% (4737/4746) | 11.1% (525/4746) | 0.2% (9) |
| `insert_filler` | 9601 | 100.0% (9601/9601) | 100.0% (9601/9601) | 100.0% (9601/9601) | 0.0% (0) |
| `fluent_substitution` | 1485 | 78.3% (1163/1485) | 99.1% (1471/1485) | 10.2% (152/1485) | 0.9% (14) |

## Per-Prompt Breakdown (`token_diff` Catch Rate)

| Fault | `default` | `minimal` | `previous` |
|---|---:|---:|---:|
| `drop_content_word` | 79.3% | 79.1% | 77.7% |
| `drop_self_correction` | 23.5% | 24.0% | 23.4% |
| `swap_name` | 92.9% | 93.0% | 92.7% |
| `insert_filler` | 100.0% | 100.0% | 100.0% |
| `fluent_substitution` | 80.0% | 78.6% | 76.4% |

## Faults No Verifier Catches (Per arXiv:2612.38800)

An output-text verifier can only catch faults observable from raw-vs-cleaned alignment. The following fault classes escape **all** text-level checks (or survive the majority of trials) and must remain stated alongside any guardrail guarantee:

| Fault class | Why it escapes |
|---|---|
| Homophone / near-homophone name swap without a hint (e.g. `Bowlin` <-> `Ballen`, `Ficht` <-> `Fichte`) | Phonetic alignment treats both spellings as equivalent, and `diff` intentionally allows phonetic/Levenshtein-close spellings so valid STT error corrections are not blocked. |
| Wrong polarity on short function words (`is` <-> `isn't`, `no` <-> `now`, `not` dropped inside a clause) | Short stopwords are excluded from strict content-word drop checks to avoid blocking natural filler/contraction edits (`do not` <-> `don't`). |
| Kept wrong half of a self-correction when both halves are in `raw` | Both the withdrawn word (`taken_back`) and the replacement (`kept`) appear verbatim in the raw transcript, so a pure `raw` vs `cleaned` token-set diff sees zero novel tokens and zero missing non-cue words. |
| Multi-word self-corrections that legitimately withdraw 2+ content words (e.g. `set timeout to ten seconds sorry thirty seconds`) | Allowing arbitrarily many dropped words on any cue would hide genuine omissions; keeping a tight budget trades higher false alarms on messy restarts for high drop recall. |
| Subtle punctuation/clause reordering that flips meaning (comma shift or turning a statement into a question with `?` already present) | Word bags and normalized edit distance ignore punctuation placement and small transpositions of identical words. |

## Reproducibility

```bash
python3 bench/verify_bench.py --report docs/reports/2026-12-27-verify-bench.md
```
