"""Small self-contained reproduction with no model or network dependency."""

import argparse
import json
import math

import torch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "npu"], default="cpu")
    args = parser.parse_args()
    result = {"torch": torch.__version__, "device": args.device}
    if args.device == "npu":
        import torch_npu

        result.update(extension=torch_npu.__version__, hardware=torch.npu.get_device_name(0))
    elif args.device == "cuda":
        result.update(cuda=torch.version.cuda, hardware=torch.cuda.get_device_name(0))
    x = torch.linspace(-6, 6, 12289, dtype=torch.float32)
    reference = torch.tensor(
        [0.5 * v * (1 + math.erf(v / math.sqrt(2.0))) for v in x.tolist()], dtype=torch.float64
    )
    t = x.to(args.device)
    native = torch.nn.functional.gelu(t, approximate="none").cpu()
    explicit = (0.5 * t * (1 + torch.erf(t * (1 / math.sqrt(2.0))))).cpu()
    approx = torch.nn.functional.gelu(x, approximate="tanh")
    for name, y in (("native", native), ("explicit", explicit), ("cpu_tanh", approx)):
        delta = (y.double() - reference).abs()
        i = int(delta.argmax())
        result[name] = dict(
            max_abs=float(delta[i]),
            mean_abs=float(delta.mean()),
            at=float(x[i]),
            actual=float(y[i]),
            expected=float(reference[i]),
            above_1e_5=int((delta > 1e-5).sum()),
        )
    result["native_vs_cpu_tanh_max_abs"] = float((native - approx).abs().max())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
