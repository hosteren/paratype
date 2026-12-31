# Pianissimo-da and Cohere Nano (2026-12-30)

**Verdict: use them as a pair.** Pianissimo for Danish and Cohere Nano for English make 6.37% word errors
together, against 6.95% for our best single model, if the right one is picked for each language.
The whole gain is in English. In Danish, Pianissimo ties with our merge, but needs no graphics card.

- [Pianissimo-da](https://huggingface.co/KlangAI/pianissimo-da) by Klang, CC BY 4.0, built on NVIDIA's Parakeet v3.
- [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) by Cohere Labs, Apache-2.0,
  converted to GGUF by handy-computer and run with their [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT).

Neither is included in Paratype. Pianissimo can be downloaded with `scripts/setup-models.sh --pianissimo-da`.

## Accuracy

FLEURS `test`, word error rate in percent, lower is better.

| Model | Danish (930 clips) | English (647 clips) | Runs on |
|---|---:|---:|---|
| **Pianissimo-da** Q8 | **7.54** | 10.05 (50 clips only) | CPU, Paratype's own engine |
| **Cohere Nano** Q8, language detected | not supported | **4.74** | GPU, transcribe.cpp |
| `r3-base-lin30` q5_0 (recorded) | 7.59 | 6.06 | GPU |
| `edda-v0.2` q5_0 (recorded) | 7.51 | 59.52 | GPU |
| large-v3-turbo q5_0 (recorded) | 14.37 | 5.15 | GPU |
| Parakeet v3 Q8 (the default) | 18.64 | 5.87 | CPU |

- No clip failed and none came out as a repetition loop.
- Nano scored 4.77 when told the language. The 95% bootstrap range for 4.74, resampling sentences, is 4.2-5.3,
  so its lead over turbo (5.15) is not certain.
- 6.37 is (1517 Danish + 686 English errors) / 34,609 words. It assumes no wrong choice of language.

### The rules, fixed before the runs

| Rule | Result | |
|---|---|---|
| Pianissimo: at most 2 points worse than the merge on 100 Danish `dev` clips | 6.79 against 7.59 | met |
| Pianissimo: replace the merge only at 6.8 or lower on `test` | 7.54 | **missed** |
| Nano: at least 0.5 points better than the merge on 394 English `dev` clips | 5.35 against 6.89 | met |

## Speed and memory

| Model | Per clip | Memory |
|---|---:|---:|
| Pianissimo, CPU (Core i5-14400F, 30 clips averaging 10 s) | 0.70 s | 948 MiB RAM |
| Parakeet, same clips | 0.71 s | 948 MiB RAM |
| Nano, RTX 4060 Ti, Vulkan (394 clips) | 0.06 s | about 0.9 GiB GPU, a rough reading on a card in use |

### Long recordings (added 2026-12-31)

112 Danish `dev` clips, joined into longer recordings with one second of silence between them. Paratype stops a recording after five minutes.

| Length | Pianissimo errors | Memory | Parakeet errors | Memory |
|---|---:|---:|---:|---:|
| 11 s (112) | 7.22 | 957 MiB | 18.64 | 956 MiB |
| 44 s (28) | 7.48 | 1,242 MiB | not run | |
| 5 min 12 s (4) | 8.14 | **7,662 MiB** | **56.02** | **7,662 MiB** |

- Pianissimo holds up. Parakeet, the default, does not on Danish recordings this long.
- Memory grows with the square of the length for both, because the engine looks at the whole recording at once. With
  `PARAKEET_ATT_CONTEXT=128` it looks 10 seconds each way: 3,368 MiB at five minutes, with 7.75 (Pianissimo) and 36.37 (Parakeet),
  but 8.01 for Pianissimo at 44 s. Splitting long recordings at pauses is probably better; not built.

## What to be careful about

- Klang says it trained on FLEURS (and CoRal) without saying which part, so 7.54 may be too good. We have not tested spontaneous Danish.
  Klang [reports](https://huggingface.co/KlangAI/pianissimo-da) 9.4 on DanPASS, conversations they kept out of the training, against 28.0 for Parakeet v3.
- FLEURS is read speech, and `test` has been used in earlier Paratype rounds.
- Sentences that mix Danish and English were not tested. Pianissimo is weak in English and Nano has no Danish.
- Nano's own card says it detects the language less well on clips under 4 seconds.
- transcribe.cpp on the GPU gave Pianissimo 7.24 on the same 100 clips where our CPU engine gave 6.79.

## How to repeat it

Pinned versions and totals: [`bench/results/pianissimo-nano.json`](../../bench/results/pianissimo-nano.json).
`CLIPS.jsonl` has one `{"wav", "text", "lang"}` per line; `CLIPS.list` has one path per line.

```bash
paratype score CLIPS.jsonl --model pianissimo-da-Q8_0.gguf
transcribe-cli -m cohere-transcribe-2.0-nano-Q8_0.gguf --backend vulkan --style clean --batch-jsonl --batch CLIPS.list
```

Nano's text was scored with `word_errors` and `collapse_loop` from `scripts/eval_personal_clips.py`, the same rules as `paratype score`.
