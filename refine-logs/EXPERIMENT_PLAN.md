# Spec-Omni v0.3 experiment plan · 2026-12-27

**Question.** How much end-to-end latency and KV pressure can audio compression remove at a fixed QA quality budget? The supported workload has one recording followed by a text question. Output is text.

## Claims to test

| Claim | Decisive observation | What could explain an apparent win |
|---|---|---|
| Fewer encoder outputs entering the LLM improve serving | Matched requests, P95 time to first nonempty text delta and correct answers per second on two A6000s | Reused audio embeddings, KV hits, easier prompts, fewer outputs, or different encoder batching |
| An audio-only risk predictor helps allocate the budget | Held-out QA regressions and recoveries against fixed and duration-only controls at comparable aggregate token counts | Spending a larger budget, fitting evaluation clips or changing the selector |

## Run order

1. Recompute the CPU traces on two public clips. Check chronology, shapes, full retention, cache clearing and prefix reconstruction.
2. Launch native and instrumented full paths on the same pair of GPUs. Require identical single-request answers and stop reasons before profiling. Limit the first timing campaign to a single concurrency setting to estimate GPU hours from observed elapsed seconds per arm × 2 / 3,600.
3. Compare full, uniform, temporal merge and Triage Stage 1. Evaluate fixed 25%, 50%, 75% on the rebuilt RACE split, then MMAU-mini and LibriSpeech test-other. Keep overlapping warm-up clips out. Inspect long and short inputs separately.
4. Collect three complete QA runs on 1,200 YODAS train rows. Freeze the backbone. Calibrate three-seed MLPs and their duration-only control on held-out recordings from that training source. Keep all evaluation audio external to fitting. Compare actual held-out token budgets before interpreting differences.
5. Sweep concurrency 1/4/8/16. Compare adjacent and interleaved questions with both caches enabled, KV disabled, and both disabled. Inspect server metrics and profiler traces for encoder, prefill, decode, queue and communication costs.

## Decision criteria

Measure each goal separately. Target at least 40% audio-token savings, at most two percentage points QA accuracy loss, at least 20% lower P95 TTFT and 20% more correct answers per second. Cluster bootstrap by recording. Preserve failures, capped output and raw counts. Do not select thresholds on test inputs. A failure to improve throughput or quality is a result worth reporting. Avoid a budget-switching policy until actual cache costs justify one.

See the [runbook](../docs/SGLANG.md) and [input inventory](../docs/AUDIO_DATA.md).

## RL control and rollout audit

Use the same frozen model, three budgets, grouped split and regression constraint for an exact categorical policy gradient, a sampled REINFORCE estimator, and the supervised predictor. Set deployment thresholds on calibration recordings only. Measure token cost from integer retained lengths. The separate group sampler holds the budget fixed and checks rewards and effective samples per second. Its outputs do not train the budget controller. Keep synthetic demonstrations separate from model results.
