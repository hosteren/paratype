# Speculative Decoding for the In-Process Flow Cleanup LLM

- **Date:** 2026-12-27
- **Status:** Proposed
- **Owner repo:** `paratype`
- **Scope:** Cut Flow cleanup p95 latency on the in-process Vulkan GGML model by adding draft-model speculative sampling with task-aware proposals, without changing cleanup quality or the "on failure, type the raw transcript" guarantee.

## WisdomVault Provenance

| Paper | arXiv / URI | `doc_id` | Core lesson applied |
|---|---|---|---|
| **TAPS: Task Aware Proposal Distributions for Speculative Sampling** | <https://arxiv.org/abs/2603.27027> | `e12cf162-b337-4799-81db-f6ccec7c4524` | Draft proposals must be tuned to the task distribution rather than taken from a generic drafter; measured acceptance rate is what decides whether speculation pays at all. |
| **DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression** | <https://arxiv.org/abs/2609.19969> | `26a7ecc3-114a-49aa-b499-6caaeb3e05f3` | Long prefixes are paid for in KV memory and bandwidth; in a fixed-prompt serving path the cache, not the sampler, is usually the real cost. |

## Where `paratype` is today

- Flow cleanup runs **in-process on Vulkan0** (`core/bonsai`) with an FP16 KV cache and a **4-slot LRU prefix KV/SSM cache** keeping EN Clean, DA Clean, Code and Concise prefixes warm concurrently (`docs/FLOW-LLM.md`).
- Latency is published in `bench/speed.json`: `Qwen3.5-4B-Q4_K_M` median 514 ms / p95 871 ms at 3259 MiB GPU; `Ternary-Bonsai-2-2B-Q2_0` median 221 ms / p95 426 ms at 838 MiB; `Qwen3.5-9B-Q4_K_M` median 769 ms / p95 1493 ms at 6064 MiB.
- Quality is measured per model and prompt in `bench/results/<model>--<prompt>.json` (`Qwen3.5-4B-Q4_K_M--default.json`, ...) with the method and numbers in `docs/BENCHMARKS.md` (seven models, three prompts, 474 cases).
- The entry points are `crates/paratype-app/src/clean.rs` (`clean_mode`, `clean`, `run`) and `crates/paratype-app/src/pipeline.rs` (`recognise` line 29, `clean_locally` 88, `local_model` 105, `run_pipeline` 151); prompts live in `prompts/default.toml` and `crates/paratype-inject`.
- `paratype_core_open` defaults `PARAKEET_DEVICE=cpu` and `GGML_VK_DISABLE_COOPMAT2=1` because GGML Vulkan returns wrong FastConformer transcripts, while Flow models stay on `Vulkan0` (`AGENTS.md`) - any draft model must live on the Flow side of that split.
- There is no speculation path: one model, one pass, repetition penalty disabled when `temperature <= 0.0` (so valid repeated dictated words survive), plus a fast-path bypass for short utterances.
- Determinism is part of the contract: the 474-case bench is what a latency change must be scored against, not a stopwatch on one sentence.
- `core/` also carries the `parakeet` and `whisper` engines and `core/tools` for model export, so a draft checkpoint would have to be produced by the same export path that ships the Flow models (`docs/NOTICES.md`, `docs/VENDOR.md` record licences for every weight).
- The five crates (`paratype-app`, `paratype-audio`, `paratype-core-sys`, `paratype-hotkey`, `paratype-inject`) split cleanly: speculation belongs in `core/bonsai` + `paratype-app` config, and must not touch `paratype-inject` (safety guardrails) or `paratype-hotkey`.
- `bench/results/` holds results per model **and** prompt (`--default`, `--minimal`, `--previous`), so a speculation change must be re-measured under all three prompt variants, not only the default one.
- The 4-slot LRU keeps EN Clean, DA Clean, Code and Concise prefixes warm, which is precisely the reuse a draft model would need to be worth its memory.
- `docs/CLI.md` documents the CLI surface, and `prompts/default.toml` is the single prompt file - neither should gain speculative-specific keys.

## Opportunity

- Half a second of median latency (871 ms p95) on the 4B model is the gap between "text appears" and "text appears while you are still exhaling" - and the 4B model is the one that scores best in the cleanup bench.
- TAPS says the win comes from matching proposals to the task; our task is unusually constrained (dictated speech, one line out, four hot cached prefixes), and the existing 4-slot LRU already gives a draft model the same warm prefix.
- DeepSeek-V4.1-Flash's lesson - KV bandwidth dominates - says measure decode throughput and cache traffic before adding machinery, which is exactly why Phase 1 is a simulation.
- Target outcome on `Qwen3.5-4B-Q4_K_M`: p95 871 ms -> <= 600 ms at **identical** cleanup output on all 474 cases (no case may change from correct to incorrect).

## Plan

1. **Phase 1 - measure where the time goes, no engine change.**
   - Add `bench/spec_probe.py`: time prefill vs decode for the four cached prefixes, and replay all 474 cases offline to compute the theoretical acceptance rate a 0.5B-class draft would get against each cleaned output.
   - Write `docs/reports/2026-12-27-spec-probe.md` with a pre-registered go/no-go threshold (proceed only if acceptance >= 0.6 and decode share of latency >= 50%).
   - **Acceptance:** numbers reproducible from the script; if the threshold is missed, the plan stops here and the number is reported.
2. **Phase 2 - draft model behind a flag, default-OFF.**
   - Add draft support in `core/bonsai` (`bonsai_infer.cpp`) plus `PARATYPE_FLOW_SPECULATIVE=off|warm` and a `draft_model` config path; assert draft and target share tokenizer ids at load and fail closed to non-speculative on mismatch.
   - Verify token-identical output vs the non-speculative path at `temperature <= 0.0` across all 474 cases; keep the fast-path bypass and the raw-transcript fallback untouched.
   - **Acceptance:** identical output strings on every bench case; `cargo fmt --all --check && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace` green; flag off is the default.
3. **Phase 3 - task-aware proposals and a published number.**
   - Tune the draft's proposal distribution on the cleanup task per TAPS (the four mode prefixes *are* the task distribution), then regenerate `bench/results/` and update `bench/speed.json` plus `docs/BENCHMARKS.md` with the measured p50/p95 and the added VRAM.
   - Keep the wrong-word table as the primary result: a latency win that costs even one case in the 474-case wrong-word count is rejected outright.
   - **Acceptance:** new numbers reproducible by a documented command; VRAM delta recorded per model; the 9B row notes whether a draft fits alongside 6064 MiB.
4. **Phase 4 - default decision and guardrails note.**
   - Recommend a default per model class (2B-class draft on; 9B off) with the evidence table, and add one line to `docs/FLOW-LLM.md` describing the draft path and its `off` fallback.
   - **Acceptance:** documented decision, `PARATYPE_FLOW_SPECULATIVE` default preserved until Trolle signs off.

## Non-goals / risks

- No change to cleanup quality, prompt text, or the safety guardrails in `crates/paratype-inject`; no cloud or server-side speculation.
- Draft acceptance on dictated text full of names and numbers may be poor - Phase 1 exists to find that out before any C++ changes.
- Memory: a draft that costs 200 MiB for 5% latency is a bad trade on a 6 GB-class card; the ledger must show the trade explicitly.
- `core/bonsai` is the highest-risk code in the repo (Vulkan correctness history in `AGENTS.md`); no Vulkan flag or device-routing change is in scope.
- Do not reword the cleanup prompts to make drafts agree more often - the prompts are the product, and the bench measures them.
- No server mode, no GPU offload split: Flow stays in-process on Vulkan0 or it does not ship.
- No change to `bench/speed.json` schema beyond adding measured fields - the file is the published contract.

## Effort

M/L. Phase 1 is S and worth doing alone. Phase 2 touches C++ inference (risk) and needs the full workspace test run. Phase 3 depends on Phase 2 and on re-running the 474-case bench.

- **Sequencing:** 1 (measure) -> 2 (correctness-first, flag off) -> 3 (tuning + numbers) -> 4 (default only with sign-off).
- **Dependencies:** a draft checkpoint in the same GGUF architecture family as the Flow models, and the `core/bonsai` loader's existing multi-architecture support (`qwen35`, `qwen3`, `qwen2`, `llama`).
