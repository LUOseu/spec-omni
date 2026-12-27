# Spec-Omni v0.3 execution tracker · 2026-12-27

| ID | Stage | Status | Evidence or blocker |
|---|---|---|---|
| A1 | Public data smoke | DONE | [Two recordings, seven questions](../docs/audio_manifest.json) from a reconstructed subset. Original proposed holdout has no WAVs in the pinned release. |
| A2 | Qwen3-Omni audio encoder | DONE | [Two clips × three selectors × four budgets](../docs/audio_tokens.json). CPU FP32. |
| A3 | SGLang 1.0.1 embedding replay | DONE | [One real recording](../docs/audio_cache.json), two chunks, three exact reconstructions. No LLM. |
| A4 | Mixed-width upstream regression | DONE | [CPU reproducer and PR draft](../docs/upstream/sglang-omni-audio.md). Not submitted. |
| A5 | CPU multiple-choice controls | DONE | [50% and ablations](../docs/audio_qa50.json), [25% and 75%](../docs/audio_qa25_75.json). Two recordings and seven questions. No serving speed measurement. |
| S1 | Native vs full on two A6000s | BLOCKED | No empty pair at launch. Guard exited before starting the model. |
| S2 | GPU profiling, throughput and cache ablations | PENDING | Requires S1. |
| T1 | Budget trainer and policy replay | TESTED ON FIXTURES | 1,200 synthetic QA rows × three budgets. No learned quality result. |
| T2 | Public YODAS train input | BLOCKED | First parquet shard timed out repeatedly on the GPU server. No training labels generated. |
| T3 | Calibration and held-out comparisons | PENDING | Requires S1 and T2. |
| R1 | Constrained policy gradients | SYNTHETIC | [1,200 artificial contexts](../docs/bandit_demo.html). Exact and REINFORCE against fixed and supervised controls. No model quality claim. |
| R2 | SGLang rollout collection | MOCK ONLY | HTTP fixtures validate grouping and scoring. GPU rollout throughput is pending S1. |
