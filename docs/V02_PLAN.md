# PulseSpec 0.2 experiment decisions

This is an engineering validation release. Compare against both a direct implementation and a negative control. Keep the 0.1 archive unchanged. Avoid claims of priority, quality, real-time guarantees or invariance beyond the measured input set.

| Priority | Question | Discriminating comparison | Decision rule |
|---|---|---|---|
| 1 | Does generated speech cross real time? | Same 24 CustomVoice inputs, measured samples divided by actual sample rate, two original runs | Report per-pair RTF, aggregate time over total audio duration, caps and hash equality. RTF below one does not bound first-packet latency. |
| 2 | Can an outer graph save more time without changing predictions? | Profile first. Compare dynamic serial, residual capture, segmented decode and fixed-capacity attention | Require code, waveform, RNG and stop parity to publish a paired speed ratio. Keep a failing variant as a diagnostic only. |
| 3 | Can a known-law test exercise real engines? | Four-token one-layer Llama, analytical two-step law. Stock and assisted HF, vLLM AR vs n-gram, local HTTP with server counters | Detect an inactive path. Record counts and p-values, withhold any claim of universal correctness. |
| 4 | Does accelerator drift also occur on a newer Ascend stack? | Same analytic grid on the second notebook | Do not call a second machine on the same runtime a version comparison. |
| 5 | Is the GDN speed claim confounded by the implementation? | Cross serial/block and Torch/Triton on identical 5 supplied IDs. Replay separately. Compare the same projected activations at two query lengths | Time 5 rotated repeats per history. Report residual mismatch rather than assigning all drift to a GEMM. |
| 6 | Can Ora-DFlash2 drive accepted tokens after real camera prefill? | Pinned public held-out tensor archive, serial target vs greedy accepted-prefix commit vs KV-only crop | Report routing, proposals, verified outputs, phase boundaries, timings and divergences. The official proposal subset excludes action codes. Treat an action-only draft head as an experiment. |

The original 0.1 waveform archive has no explicit stop ID. Its ratio checks matching hashes and lengths only. The repeat and the 0.2 comparisons require matched stops as well.

The most reusable fast path is Qwen3-TTS. In the 0.1 experiment the upstream preset and RNG behavior were pinned. In 0.2 the cache key includes the entire sampling tuple to avoid silently reusing rounded thresholds from another request. A bounded LRU trades capture overhead for predictable memory. The precision check applies to complete requests, including final GPU RNG state.

For Ora, the released BF16 drafter and prepared evaluation archive can be used without Blackwell by implementing the same operations in ordinary Torch and observing layer outputs. The packaged TensorRT-LLM and SGLang serving paths have different dependencies. This work measures an independent adapter. No action is sent to a robot.
