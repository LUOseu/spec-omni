# PulseSpec 0.2 audit · 2026-12-19

**Final evidence verdict — PASS.** An isolated, read-only reviewer independently recomputed the release tables and 30 checksums. The reviewer used the same model family. This was an evidence review, with no external accelerator replication. The first review returned WARN. Records and scope limitations are preserved below.

| Question | Finding |
|---|---|
| A. Provenance | Software references. The speech reference is the public CustomVoice sampler. Ora uses held-out observation tensors and a serial control. Reference action IDs are logged separately. The DFlash2 CPU reference uses synthetic activations and actual weights. |
| B. Normalization | Wall time divided by measured audio duration, paired wall times for matched speed, analytical categorical probabilities for LUT. Prefix commits count consumed anchor and matching draft inputs. |
| C. Record integrity | All 30 release hashes matched. The initial reviewer independently reproduced the 19 records available then. The final pass covered the expanded archive, long probes, other model and compatibility stack, and vLLM 0.22.1. |
| D. Used metrics | Measured setup times and head magnitudes are now included. The report validates presence, counters, modes, accepted inputs, scores, stop conditions, and timer arithmetic. Mutation tests exercise several rejected cases. |
| E. Scope | Small, fixed speech cohorts and single-request synthesis. Two observations per source episode in the 82-row Ora archive. Forced branches, capped generations, no robot loop or human quality labels. No claim that every acceleration preserves outputs. |
| F. Evaluation type | Synthetic and software proxies for numerical parity. Real engines on a simulated known-law fixture. Real observation replay without task-success measurement. |

## Resolved findings and limitations

- The initial 3090 third-party pilot lacked weight digests. The additional four-way A6000 control records both model checksums for both library stacks.
- The initial static-graph negative control, failed short-context vLLM pilot, and changes under Triton prefill are retained. The second prefill pass warms every length. The two notebooks have the same software version.
- CPU smoke performed one 8-token probe despite a default budget field of 32. The runner now records the actual smoke budget. The main 32-token results are explicitly labeled as prefixes. Related 256-token probes include terminal EOS values that are emitted but never consumed as draft inputs.
- The original CPU drafter check hashed two upstream modules. The current checker also pins the imported PDL helper. The pilot and main n-gram receipts have identical counts and are not separate independent runs.
- The report preserves archived p-value bits after a numerical recomputation check to permit different libm rounding on macOS and Linux.

See [the measurements](../docs/V02_RESULTS.md) and [the scope decisions](../docs/V02_PLAN.md).
