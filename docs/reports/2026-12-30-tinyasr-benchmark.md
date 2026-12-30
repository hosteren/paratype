# TinyASR against Paratype's speech models (2026-12-30)

**Verdict: not worth integrating as a speech model for Paratype.** TinyASR is small and fast, and
better than the default Parakeet in Danish. It is clearly worse in English, and the models people
already pick for Danish and English are far more accurate. It could suit a computer with very little memory.

[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) is by Telegram Messenger / dkaraush
([code](https://github.com/dkaraush/tinyasr), Apache-2.0). Nothing from it is included in Paratype.

## Accuracy

FLEURS `test`: 1,577 clips (930 Danish, 647 English). Word error rate in percent, lower is better.

| Model | All | Danish | English | Download |
|---|---:|---:|---:|---:|
| **TinyASR, language detected** | **13.70** | **17.55** | **8.36** | 74 MiB (two packs, detector, VAD) |
| TinyASR, language given | 13.68 | 17.51 | 8.36 | 70 MiB |
| Parakeet TDT 0.6B v3 Q8 (the default, rerun today) | 13.30 | 18.64 | 5.87 | 705 MiB |
| large-v3-turbo q5_0 (recorded, GPU) | 10.51 | 14.37 | 5.15 | 547 MiB |
| `r3-base-lin30` q5_0 (recorded, GPU) | 6.95 | 7.59 | 6.06 | 547 MiB |

"Language detected" is the fair row, because Paratype's models are not told the language.
95% bootstrap ranges for it, resampling sentences: all 12.7-14.7, Danish 16.2-19.0, English 7.6-9.2.
So the combined and Danish differences from Parakeet are within the uncertainty. The English one is not.

No clip failed and none came out as a repetition loop.

### The rule, fixed before the test run

| Needed for an integration plan | Result | |
|---|---|---|
| Combined error no worse than Parakeet (13.30) | 13.70 | missed |
| Danish within 1 point of Parakeet (18.64) | 17.55 | met |
| English within 1 point of Parakeet (5.87) | 8.36, 2.49 points worse | **missed** |
| No failed clips or loops | 0 and 0 | met |

### Language detection

Danish and English are in different packs, and TinyASR must be told the language. Its own detector, `tinylid`,
chose correctly between the two for 928 of 930 Danish clips and 647 of 647 English ones, so routing is
not the problem on clean, single-language speech. A sentence that mixes the two still goes to one pack; that was not tested.

### Streaming

On every fifth clip (316), the final text after streaming had 922 word errors against 941 for whole-file mode:
no real difference, because TinyASR decodes again with full context when a sentence ends. The words shown *while* speaking were not scored.

## Speed and memory

Both on the CPU (Core i5-14400F, six performance cores), 120 clips averaging 10.6 s, alternating blocks on a quiet machine.
TinyASR's times include language detection.

| Model | Typical clip | Slowest 5% | Times faster than real time | Peak memory |
|---|---:|---:|---:|---:|
| TinyASR, 4 threads | 191 ms | 411 ms | 50 | 253 MiB |
| TinyASR, 1 thread | 424 ms | 1012 ms | 21 | 194 MiB |
| Parakeet, Paratype's settings | 673 ms | 1085 ms | 15 | 921 MiB |

TinyASR's memory is for the whole Python benchmark process with both packs and the detector loaded.

## Real dictation (26 private clips)

Totals only, 442 words. The recordings and their text stay on the author's computer.

| Model | Word errors | Error rate |
|---|---:|---:|
| TinyASR, language detected | 55 | 12.4% |
| Parakeet | 58 | 13.1% |
| `ggml-edda-turbo-en-da-q5_0` | 18 | 4.1%, **not comparable** |

TinyASR and Parakeet are level: three words apart. The third row is biased. 25 of the 26 reference texts
started as that model's own output and were then corrected, and 17 were left unchanged.

## What to be careful about

- FLEURS is read speech, and `test` has been used in earlier Paratype rounds.
- TinyASR says it was trained "primarily" on YODAS v3. The full list is not published, so overlap with FLEURS cannot be ruled out.
- Upstream reports 16.8 for Danish and 7.8 for English on FLEURS; we got 17.5 and 8.4. Normalisation rules may differ.
- Only Danish and English were tested. The English pack was `en-ru-uk`.

## How it was done

- Settings were chosen on FLEURS `dev` only (789 clips). English pack, beam 4 / beam 1: `en-ru-uk` **9.12** / 9.70,
  `en-es-it-pt` 10.49 / 10.84, `en-km` 11.05 / 11.41, `en-fa` 12.07 / 11.56. Danish: **16.13** / 16.72.
- Scoring uses the same rules as `paratype score`; the reference word counts match (20,130 and 14,479).
  Today's Parakeet run reproduced the recorded 13.30 / 18.64 / 5.87 exactly.
- Streaming used a fixed clock. With the default clock TinyASR adapts to how busy the computer is, and the text can change.
- Pinned versions and all totals: [`bench/results/tinyasr.json`](../../bench/results/tinyasr.json).

To repeat it, or try another pack, put the [library and unpacked models](../../scripts/bench-tinyasr.py) in place as the script's header says, then:

```bash
python3 scripts/bench-tinyasr.py clips.jsonl --lang detect --jobs 8
python3 scripts/bench-tinyasr.py clips.jsonl --en-pack en-es-it-pt
```

Harness written by Mistral 5 Flash (Vibe) and its tests by Claude Sonnet 5.6, from a specification reviewed with Google's
[Elephant-Goldfish Model](https://github.com/google/elephant-goldfish-model) (Apache-2.0). Reviewed by Claude Opus 5.6, and in part by
DeepSeek 4.1 Flash through [Open Code Review](https://github.com/alibaba/open-code-review) (Apache-2.0), which ran out of its token budget before finishing.
