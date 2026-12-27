# Paired regressions

Run `python scripts/check_registry.py` from the repository root. Each case must pass its control and fail its counterexample with the named verdict. This offline replay uses neither a GPU nor an engine installation. It also checks the [figure](../../docs/codebook-drift.svg) against the original code IDs.

| Case | What was actually measured | Reproduction / proposed fix |
|---|---|---|
| [Nucleus cutoff](faster-qwen3-tts-top-p.json) | With probabilities 0.6, 0.3, 0.1 and top-p 0.8 the original Torch sampler dropped the second token on every draw. It occurred 1,372 times in 4,096 draws with the correction. | [Probe](../../scripts/probe_top_p.py) · [PR 157](https://github.com/andimarafioti/faster-qwen3-tts/pull/157) |
| [Greedy residual sampling](faster-qwen3-tts-greedy.json) | Compare seeds 17 and 41 **within the fast path**. The first prompt changes at frame 0, book 1. The corrected graph preserves IDs across seeds but differs from dynamic attention. All eight prompts reached the 12-frame cap. | [Replay](../../scripts/bench_faster.py) · [PR 158](https://github.com/andimarafioti/faster-qwen3-tts/pull/158) |
| [Jacobi speech verification](qwen3-tts-jacobi.json) | PulseSpec's own verifier on greedy upstream inputs. Frame 0 is shared context. Frames 1 and 2 have independent residual replays. The example ends at the probe boundary. | [Original IDs](../../results/tts-06-bf16.json) · [Extraction](../../scripts/export_traces.py) |
| [SGLang-Omni PCM](sglang-omni-vocoder.json) | In the first non-streaming block, 80 warm requests yielded 80 distinct digests. The upstream candidate produced one digest. This replay checks repeatability within each build. | [HTTP probe](../../scripts/bench_omni_streams.py) · [PR 6466](https://github.com/sgl-project/sglang-omni/pull/6466) |
| [PulseSpec vLLM-Omni cache](pulsespec-vllm-cache.json) | PulseSpec's first adapter changed audio length but lost the budget salt with vLLM-Omni's processor cache enabled. Compare emitted identifiers across two budgets. No cross-request data leak or corrupted output was observed. | [Processor probe](../../scripts/check_vllm_audio.py) · [Plugin](../../plugins/vllm-omni/) |
| [Wrong resampling](residual-resampling.json) | Injected fault. Redraw from the target after rejection. | `pulsespec audit-lut --case residual --negative-control` |
| [Missing commit](partial-commit.json) | Injected fault. Drop the last accepted input before reading state. | `pulsespec audit-ssm --fault drop-last` |

A `fixed_by` link identifies a proposed patch. It does not imply a merged change or a released version. The two injected cases make no claim about a third-party engine. The result of each CLI argument array can be reproduced by placing its elements after `pulsespec`.

## Add a case

Supply a public input, version or exact commit, hardware, sampling settings, source, control and failing command. Record stops and caps. Keep raw media and identifiers private. For a distribution, include counts on a fixed support, independent of the tested sampler. For a measured fault, document the first differing position or the rejected law. Set `fixed_by` to null until a proposed fix is public. Add an assertion binding the reduced input to the original record and review the closed case count in [the distribution tests](../../tests/test_auditor_distribution.py).
