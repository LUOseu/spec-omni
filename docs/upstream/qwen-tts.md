# Reproducer for Qwen3-TTS — fixed-point agreement can miss residual drift

Local discussion draft for maintainers of block-verification backends.

We checked Qwen3-TTS-12Hz-0.6B-CustomVoice with qwen-tts 0.1.1,
Transformers 4.57.3, PyTorch 2.8.0+cu128 and SDPA on a GeForce RTX 3090.
From each of eight greedy utterances we saved frames 1 through 12 (zero-based).
Every comparison in one precision uses the same Talker hidden vector, first
codebook embedding and model weights.

1. Generate all 15 residuals with the released cached serial predictor.
2. Feed that exact sequence to the causal parallel predictor via
   `forward_finetune`. Position j sees only residuals before j.
3. Separately start at the preceding frame's codes, update all predictions
   simultaneously and repeat until the first 14 inputs are stable or 15 sweeps
   have run. Verify the resulting fixed point with one more parallel call.
4. Compare both paths against serial target tokens. Repeat in FP32.

In BF16 all 96 outputs passed the fixed-point check. In 51 frames the
parallel predictor changed at least one residual even when given the
serial target as input. The converged sequences also differed in 51 frames.
In FP32 both disagreement counts were zero on the separately generated
FP32 contexts. This comparison does not isolate a particular kernel.
It illustrates that self-consistency inside a verifier is insufficient
evidence of parity with cached serial generation.

For integration tests, consider including both the teacher-forced check
and a whole-utterance comparison with full residual IDs. The last residual
is never an input to its own frame's predictor, but the Talker does consume
its embedding when producing the next frame.

Reproduce with [bench_tts.py](../../scripts/bench_tts.py) and the
[fixed prompts](../../examples/prompts.json). The [BF16](../../results/tts-06-bf16.json)
and [FP32](../../results/tts-06-fp32.json) records include all per-frame outputs
for these comparisons. This is a diagnostic of a proposed verification
method. It is not a report of a sampling defect in the upstream model.
