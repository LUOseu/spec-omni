"""Replay individual FSQ operators on the *same* CPU activations."""

import argparse
import copy
import json
from pathlib import Path

import torch
from bench_ora import WEIGHTS, anchors, load_codec


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "npu", "cpu"], required=True)
    parser.add_argument("--cache", type=Path, default=Path(".scratch/ora"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "npu":
        import torch_npu  # noqa: F401
    elif args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    model = load_codec(args.cache, False)
    result = dict(torch=torch.__version__, backend=args.device, weights=WEIGHTS, operators=[])

    def replay(name):
        def hook(op, inputs, kwargs, output):
            # Preserve identity of q,k,v for the MHA fast path.
            buffers = {id(x): x.to(args.device) for x in inputs}
            moved = [buffers[id(x)] for x in inputs]
            actual = copy.deepcopy(op)
            actual._forward_hooks.clear()
            y = actual.to(args.device)(*moved, **kwargs)
            if isinstance(y, tuple):
                y, output = y[0], output[0]
            error = (y.cpu() - output).abs()
            result["operators"].append(
                dict(
                    name=name,
                    kind=type(op).__name__,
                    max_abs=float(error.max()),
                    mean_abs=float(error.mean()),
                )
            )

        return hook

    kinds = (torch.nn.Linear, torch.nn.MultiheadAttention, torch.nn.GELU, torch.nn.LayerNorm)
    hooks = [
        op.register_forward_hook(replay(name), with_kwargs=True)
        for name, op in model.named_modules()
        if isinstance(op, kinds) and not name.endswith("attention.out_proj")
    ]
    model.decode_policy_tokens(model.encode_policy_tokens(anchors(0, 32)))
    for handle in hooks:
        handle.remove()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sorted(result["operators"], key=lambda x: -x["max_abs"])[:3])


if __name__ == "__main__":
    main()
