# The model factory

A small "software factory": a line that turns pinned inputs into a speech model,
and refuses to call it good unless the numbers say so. It is about 300 lines in
[`factory/`](../factory), meant to be read and copied.

## The idea

A software factory is not a bigger agent. It is a line where the steps are
repeatable and **the check, not the worker, decides what is done**. An agent (or
you) may write a new recipe; only the gate says whether it worked.

```
recipe → fetch → merge → quantise → score → gate → report
```

| Station | What happens |
|---|---|
| fetch | parents and speech data at pinned revisions, checksums verified |
| merge | weight-space merge of two Whisper models ([MERGING.md](MERGING.md)) |
| quantise | the vendored GGML quantiser |
| score | `paratype score`: the same engine users run, so no second implementation can drift |
| gate | [`factory/gate.py`](../factory/gate.py) |
| report | a table and a verdict in `factory/evidence/` |

## Five rules worth copying

1. **A check must be seen to fail.** [`test_gate.py`](../factory/test_gate.py)
   feeds the gate bad results, and every sweep also builds a recipe known to hurt
   English. If the gate lets it through, the run fails.
2. **Proof expires.** Each result records hashes of its recipe, parents, merge
   script, engine, scoring code and data. `factory/run.py check` calls it stale
   when any of them changes.
3. **Rerun, don't trust.** `factory/run.py verify <name>` rebuilds a model from
   the recipe and compares its SHA-256.
4. **Keep a test set you never tune on.** Recipes are chosen on FLEURS `dev`;
   the three best are then checked on FLEURS `test`. The winner is the first in
   *tuning* order that passes, so held-out numbers never pick.
5. **A person publishes.** The factory produces evidence. It uploads nothing.

## The gate

A merged model passes only if, on held-out speech:

- its combined word error rate beats the better parent's;
- neither language is more than 1 point behind the best parent in that language;
- no clip comes out as a repetition loop, and none fails.

## The first run: nothing passed

Large-v3-turbo (good at English) and Edda v0.2 (good at Danish), nine weight
combinations on `dare_ties`, then `della` and `slerp` on the best one.
Held-out results:

| Model | All | Danish (limit 8.51) | English (limit 6.15) |
|---|---:|---:|---:|
| large-v3-turbo | 10.51 | 14.37 | 5.15 |
| Edda v0.2 | 29.27 | 7.51 | 59.52 |
| `dare_ties` 60/15 | 7.67 | 8.55 | 6.43 |
| `della` 60/15 | 7.62 | 8.40 | 6.55 |
| `slerp` 60/15 | 7.61 | 8.28 | 6.67 |
| known bad, `dare_ties` 75/45 | 12.95 | 7.49 | 20.54 |

What it taught us:

- Every finalist beats both parents overall by almost 3 points, and every one
  loses more than 1 point of English. A single average would have said "ship it".
- The merge method barely mattered: the three are within 0.06 points. How much
  fine-tune goes into the decoder mattered far more for English.
- The old 40-clip numbers were optimistic: 7.05% there is 7.93% here, for the
  same model.

The limit was set before any numbers were seen, so it stays. A next round could
put less of the fine-tune into the decoder. Those held-out clips have now been
looked at, so each further round makes them weaker evidence.

The full report is in
[`factory/evidence/`](../factory/evidence/da-en-turbo--REPORT.md).

## Run it

```bash
cargo build --release
cmake -S core -B core/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build core/build
pip install numpy            # or your distribution's package
factory/run.py sweep --limit 5   # rehearsal
factory/run.py sweep             # the real thing: about 90 minutes on a 4060 Ti, resumable
```

It needs about 15 GB in `~/.cache/paratype/factory`. A GPU build of Paratype
makes scoring much faster.

## Make your own

Copy [`recipes/da-en-turbo.toml`](../factory/recipes/da-en-turbo.toml), point
`base` and `finetune` at another language's Whisper large-v3-turbo fine-tune (as
GGML f16), change `locales` to that FLEURS language, and run it with `--recipe`.
Check both parents' licences first: a merge inherits their restrictions.

## Why not an off-the-shelf factory?

We looked (December 2026) at Forgeo, watt-mind/factory, open-software-factory,
Gaffer, ProPR, SuperPlane, Facility and nicolasmelo1/software-factory. They are
built to run coding agents against a ticket queue, mostly in git worktrees with
pull requests. A model line needs none of that: its work is deterministic and its
verdict is a number. We borrowed ideas instead: gates that are tested against bad
input and evidence that expires
([software-factory](https://github.com/nicolasmelo1/software-factory)), and
rerunning verification rather than trusting a report
([watt-mind/factory](https://github.com/watt-mind/factory)).

## Limits

- FLEURS is read speech in quiet rooms. Dictation is not. Check a winner on your
  own recordings (`paratype recordings review`, then `paratype replay <model>`).
- Small differences between models are noise. Treat gaps under half a point as ties.
- Two parents and one method family. This is a sweep, not a search.
