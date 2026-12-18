# PulseSpec experiment audit · 2026-12-19

**Verdict — WARN (scope).** A separate, context-isolated read-only reviewer recalculated the original 22 JSON records. The requested cross-family reviewer version was unavailable. This used an independent session in the same model family. No independent hardware reproduction is claimed.

| Check | Verdict | What was verified |
|---|---|---|
| A. Provenance | PASS | The serial engine and CPU codec are reference implementations. No human labels. See `scripts/bench_tts.py` collection and `scripts/bench_ora.py` anchors. |
| B. Normalization | PASS | Timing ratios use wall times. Code flips use actually modified IDs. Distribution gaps are total variation. Raw measurements are retained. |
| C. Record integrity | PASS | File hashes, stage status and reported counts were checked against raw JSON. See `results/SHA256SUMS` and `scripts/evidence.py`. |
| D. Metrics | PASS | Metrics feed the CLI, timing loops, raw output or reports. |
| E. Scope | WARN | Eight synthetic text prompts, four voices and three sampling seeds. The waveform result covers one model/GPU pair. Three synthetic action histories do not measure policy quality. No serving-engine or robot performance claim. |
| F. Evaluation class | PASS | Model-vs-model and CPU-vs-accelerator checks are software proxies. Fixed points measure internal consistency. GDN fixtures, analytical GELU and the categorical toy sampler are simulations. |

## Findings and follow-through

- Distinguish the partial-cut tests from the full-block action comparison. The stock and custom block methods all showed the same differing action-only winner. Whole-decoder serial parity is not established.
- The 27 CUDA timing configurations cover nine shapes and three cut lengths. Historical mixed-cut conformance used fusion off. The current runner records and honors the requested setting. Both runner and report now check the stream error magnitudes, including the fusion ablation.
- The first sampled run omitted package and weight provenance from its raw file. A subsequent run over the same pairs recorded those fields and the actual EOS ID, used a longer warm-up and checked hashes again. The original measurements remain available. Treat these runs as paired diagnostics, not 48 independent samples.
- The NPU attention fallback and runtime version are preserved in `results/ascend-runtime.txt`. The unmodified NPU path and explicit GELU path used the same fallback.
- The release includes the full [methods](../docs/METHODS.md) and [generated results](../docs/RESULTS.md). Trace identity is supported on the sampled cases and isolated default GDN rollback matched snapshots. No distributional guarantee or universal speed ratio follows.

## Follow-up

The same reviewer independently checked the updated 24 checksums, waveform repeat,
stop IDs, negative controls and timing ratios. All four waveform paths matched over
the same 944 frames. The reviewer identified a possible NaN masking issue when
combining two errors via max. The runner now rejects nonfinite values before
combining them. See `test_nonfinite_second_comparison` for the regression test.
The scope warning remains.
