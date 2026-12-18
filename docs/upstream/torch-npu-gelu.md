# Reproducer for torch_npu — FP32 GELU with approximate="none" tracks the tanh approximation

Local issue draft. Tested on Ascend 910B3, Linux aarch64, CANN 8.0.RC2,
PyTorch 2.1.0, torch_npu 2.1.0.post3. We would appreciate a reproduction on a
current stack before treating this as a current upstream issue.

## Reproduce

Run `python scripts/gelu_probe.py --device npu`. No model weights, RNG,
compiler extensions or network access are needed. Minimal operator comparison follows.

```python
import math
import torch
import torch_npu

x = torch.linspace(-6, 6, 12289, dtype=torch.float32)
reference = torch.tensor(
    [v * 0.5 * (1 + math.erf(v / math.sqrt(2))) for v in x.tolist()],
    dtype=torch.float64,
)
t = x.npu()
native = torch.nn.functional.gelu(t, approximate="none").cpu()
explicit = (0.5 * t * (1 + torch.erf(t * (1 / math.sqrt(2))))).cpu()
approx = torch.nn.functional.gelu(x, approximate="tanh")
print((native - reference).abs().max(), (explicit - reference).abs().max())
print((native - approx).abs().max())
```

With `approximate="none"` the reference is the Gaussian CDF formula.
On the tested installation the maximum absolute error was 4.7343e-4.
The explicit erf expression reduced that to 1.2556e-6.
The native output was within 4.77e-7 of the CPU tanh approximation on
this grid. That observation does not identify the implementation used.
See the [raw NPU output](../../results/gelu-910b.json) and
[CPU control](../../results/gelu-cpu.json).

## Downstream check

We ran the [Ora FSQ codec](https://huggingface.co/Amazon-FAR/Ora-BF16)
with its released weights on 96 synthetic normalized five-step chunks.
The unmodified NPU path disagreed with the same-host CPU encoder on
10 of 480 discrete IDs. Requiring original dtypes and disabling HF32
did not remove those mismatches. Replacing just the eight exact GELU modules
with explicit erf eliminated the mismatches on these inputs. The NPU runtime
reported a CPU fallback for native multi-head attention in these codec runs.
The standalone GELU reproducer does not use attention.

The same-ID decoder comparison is separate from the encoder comparison.
See [per-operator replay](../../results/ora-ops-npu.json),
[default](../../results/ora-codec-npu-default.json),
[precision flags](../../results/ora-codec-npu-keep.json) and
[erf](../../results/ora-codec-npu-erf.json). These are numerical checks.
They do not measure changes in robot task success.

Is this behavior expected for this runtime, and is there a release or setting
that selects the Gaussian CDF formulation for `approximate="none"`?
