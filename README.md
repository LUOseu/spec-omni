# PulseSpec · Lossless Speculative & Omni Inference Auditor

[简体中文](README.zh-CN.md) · [Audit guide](docs/AUDITOR.md) · [Engine results](docs/AUDIT_REPORT.md) · [Offline dashboard · 中文](docs/auditor.html) · [CI](docs/CI.md) · [Regression cases](registry/known-regressions/)

PulseSpec catches fast paths that silently change a sampling distribution, lose recurrent state or emit a different speech codebook ID.

[![Qwen3-TTS residual check. Jacobi diverged on 51 of 96 frames. The first difference was at frame 2, codebook 9.](docs/codebook-drift.svg)](docs/AUDIT_REPORT.md)

In a [greedy Qwen3-TTS replay](results/tts-06-bf16.json), each method received the same frame inputs. The CUDA graph matched all 96 upstream predictions. The Jacobi verifier changed 51. These are residual predictions across eight prompts, not 96 utterances.

## Try it on a CPU

Run from the root of this checkout with Python 3.10 or later. No runtime dependencies, credentials, weights or GPU are required.

```bash
python -m pip install .
pulsespec self-test
pulsespec audit-lut --input results/v02/lut-http.json
```

The self-test should print `PASS` and locate the recorded change from **38 to 1974**. The second command rechecks 4,096 archived vLLM paths. To see the gate fail, run `pulsespec audit-ssm --fault drop-last`. The process returns 1 and identifies the first wrong slot. The repository is `spec-omni`, the distribution is `pulsespec-audit`, and the CLI is `pulsespec`.

## Choose a probe

| What changed? | Command | Inputs and coverage |
|---|---|---|
| Greedy text, actions or speech | [`compare`](docs/AUDITOR.md#paired-traces) | Two JSONL files from any engine. Align by request ID and check stop reasons and optional strict deadlines. |
| Speculative sampling | [`audit-lut`](docs/AUDITOR.md#sampling) | Known-law counts or a private Completions server running the ABCD fixture. HF, vLLM and llama.cpp records include execution evidence. |
| Recurrent cache commit | [`audit-ssm`](docs/AUDITOR.md#recurrent-state) | Two addressable slots, partial commits, corrections, rollback, EOS and a flush. Optional export to a small Qwen3.5 text model. |
| Voice drift or missed playout | [`audit-tts`](docs/AUDITOR.md#speech) | Paired frame × codebook traces, HTTP PCM, binary WebSocket PCM or recorded arrivals. TTFA, RTF, stalls and concurrency. |
| Reused audio cache keys | [`audit-cache`](docs/AUDITOR.md#media-cache-keys) | Check captured keys for repeatability within each budget and separation across budgets. |
| A CI gate | [`pulsespec-action`](docs/CI.md) | Run portable checks on a GitHub runner. Retain the JSON report on failure. |

The default LUT and slot-table runs exercise local controls. **A passing simulation says nothing about your engine.** HTTP alone cannot prove that speculation ran. A non-rejection is limited to the tested path law and sample size. PulseSpec withholds paired speedup on unequal trace outputs.

## Check your own change

Write one record per completed request. A speech trace uses a rectangular array. A text trace uses a flat array. Indices start at zero.

```json
{"id":"turn-17","tokens":[[21,52,13],[22,78,2]],"stop":"eos","ms":44.2}
```

```bash
pulsespec audit-tts src/pulsespec/fixtures/upstream.jsonl src/pulsespec/fixtures/jacobi.jsonl
```

This counterexample returns 1. Exit 0 means the selected checks passed, 1 means a failed or inconclusive check, and 2 means invalid input or an unsuccessful request. Use the exit code for CI. A deadline can fail even with identical tokens.

## Evidence and integrations

Run `python -S scripts/reproduce_audit.py` from the checkout to verify all
reviewed records. See the [live profile](docs/REPRODUCTION.md) to collect
new measurements in separate engine environments.

- [Engine report](docs/AUDIT_REPORT.md) and [input records](docs/audits/) cover sampler counts, codebook drift, streaming replay and audio selection. The [regression library](registry/known-regressions/) separates measured defects from injected faults.
- [Audio plugins](docs/SGLANG.md) shorten Qwen3-Omni inputs before KV allocation. Install the [SGLang](plugins/sglang/) or [vLLM-Omni](plugins/vllm-omni/) distribution separately. On [MMAU test-mini](docs/AUDIT_REPORT.md#mmau-test-mini-on-a-single-gpu), the first 50% TETRIS run lost 44 correct answers and recovered 36 errors.
- [Qwen3-TTS graphs](docs/SPEECH.md) are an optional, single-stream reference. The archived [5.03× result](docs/V02_RESULTS.md) covers 24 matched warm sequential requests. It excludes first capture and concurrent serving.
- [Hybrid decoder](src/pulsespec/hybrid.py) and [GDN kernels](docs/RESULTS.md#isolated-gdn-verify-and-commit) support deeper state checks. [Ora and policy experiments](experiments/) retain the original negative results.

[Reproduction](docs/METHODS.md) · [Earlier reports](docs/pulsespec.html) · [Contributing](CONTRIBUTING.md) · [Apache 2.0](LICENSE)

Independent implementation. No model checkpoints or third-party engine sources are bundled.
