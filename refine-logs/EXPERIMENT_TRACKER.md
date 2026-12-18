# Experiment tracker · 2026-12-19

| ID | Stage | System / workload | Status | Records |
|---|---|---|---|---|
| R1 | sanity | Conditional toy law, greedy pairing | DONE | results/law.json, tests/test_audit.py |
| R2 | causal | 0.6B BF16/FP32, 1.7B BF16, 8 prompts each | DONE | results/tts-*-bf16.json, results/tts-06-fp32.json |
| R2b | control | Single-query cached replay | DONE | results/tts-06-cached.json |
| R3 | timing | Upstream, direct forward, serial graph, Jacobi | DONE | R2 component and utterance logs |
| R3b | extension | 0.6B BF16 sampled synthesis, 3 seeds | DONE | results/tts-06-wave.json and results/tts-06-wave-repeat.json |
| R4 | kernel | 3 seeds, CPU, Ascend, two CUDA devices, FP fusion toggle | DONE | results/gdn-*.json |
| R4b | extension | FSQ synthetic counterfactuals and GELU ablations | DONE | results/ora-codec-*.json, results/ora.json, results/ora-ops-npu.json, results/gelu-*.json |
| R4c | extension | Ora 9B BF16 teacher forcing and partial commit | DONE | results/ora-policy.json |
| R5 | packaging | Offline report and evidence checks | DONE | scripts/evidence.py, docs/RESULTS.md, docs/report.html |

Exploratory runs were excluded from headline data. The first GDN fixture
had inconsistent CPU reduction hashes across architectures. A preliminary
A6000 timing session overlapped with another job. The released matched runs
use the same fixtures, FP64 oracle and rotated timing order. The NPU native
attention fallback was kept and disclosed. The optional 1.7B waveform run
was skipped when its GPU was in use. The 1.7B greedy records are complete.
