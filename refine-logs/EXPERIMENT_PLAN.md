# PulseSpec experiment plan · 2026-12-19

Single-stream verification for autoregressive speech and recurrent decoders. No training.
Compare against an unmodified decoder or a recurrence evaluated on the accepted prefix.
Agreement is a software property, never a quality label.

| Claim under test | Minimum evidence | Alternative explanation |
|---|---|---|
| C1. A late residual can change the next semantic prediction. Preserving serial codebook dependencies can still reduce latency. | Single-edit paired logits including no-op, independently generated full greedy codes and timings. | Batch shape alone causes flips. The apparent gain comes from truncation or a Python baseline. |
| C2. Prefix replay can reduce persistent state while preserving GDN semantics. | Compare every allowed commit length against independent recurrence, include zero and full, measure graph-captured store vs replay. | Cost of replay erases the bandwidth gain, or reduction order changes decisions. |

| Order | Workload and setup | Evidence and gate | Estimate |
|---|---|---|---|
| R1 | CPU toy conditional sampling and trace tests | Reject missing pairs, test exact laws and known biased control. Stop on false negative. | seconds |
| R2 | Qwen3-TTS-12Hz-0.6B-CustomVoice, fixed EN/ZH text, greedy, no repetition penalty. Change one code, keep all other codes and text fixed. | Per-book top-1 flips and total variation vs no-op with identical shapes. Exclude no-change edits explicitly. No WER or perceptual claims. | <1 GPU h |
| R3 | Same prompts and checkpoint. Eager vs graph replay, plus causal speculative block verification. | Check all 16 codes and stopping, separate component and full generation latency. Disclose mismatches, even in BF16. No speed claim on altered output. | <2 GPU h |
| R4 | Independent synthetic GDN inputs, FP32 state, varying B, K, seeds 0/1/2, CPU/CUDA/Ascend where available. | Replay vs store, max absolute error <= 1e-4 on test inputs. Report scratch separately. No robot deadline inference. | <1 accelerator h |
| R5 | Optional second GPU or model and exported offline report | Check clean wheel, evidence regeneration and audit. | <2 GPU h |

Use synchronized warm runs, retain raw measurements, record environment and failures. No claims about
production engines, sampling quality, closed-loop control or fastest existing kernels. If serial replay
wins against speculation, ship the simpler path with the negative result.
