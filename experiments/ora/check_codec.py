"""Cross-device decode on identical local FSQ codes, paired with CPU FP32."""

import argparse
import contextlib
import copy
import hashlib
import json
from pathlib import Path

import torch
from bench_ora import CODE, WEIGHTS, anchors, load_codec

from pulsespec.precision import explicit_gelu


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "npu", "cpu"], required=True)
    parser.add_argument("--cache", type=Path, default=Path(".scratch/ora"))
    parser.add_argument("--keep-dtype", action="store_true")
    parser.add_argument("--erf", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = dict(
        torch=torch.__version__, backend=args.device, source=CODE, weights=WEIGHTS, runs=[]
    )
    if args.device == "npu":
        import torch_npu

        if args.keep_dtype:
            torch.npu.set_option({"ACL_PRECISION_MODE": "must_keep_origin_dtype"})
            torch.npu.matmul.allow_hf32 = False
            torch.npu.conv.allow_hf32 = False
        result.update(
            keep_dtype=args.keep_dtype,
            extension=torch_npu.__version__,
            device=torch.npu.get_device_name(0),
        )
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        result.update(cuda=torch.version.cuda, device=torch.cuda.get_device_name(0))
    cpu = load_codec(args.cache, False)
    model = copy.deepcopy(cpu).to(args.device)
    with explicit_gelu(model) if args.erf else contextlib.nullcontext(0) as replaced:
        result["erf_modules"] = replaced
        run(cpu, model, args, result)


def run(cpu, model, args, result):
    for seed in range(3):
        data = anchors(seed, 32)
        ids = cpu.encode_policy_tokens(data)
        device_ids = model.encode_policy_tokens(data.to(args.device)).cpu()
        expected = cpu.decode_policy_tokens(ids)
        actual = model.decode_policy_tokens(ids.to(args.device)).cpu()
        error = (actual - expected).abs()
        result["runs"].append(
            dict(
                seed=seed,
                codes=ids.tolist(),
                inputs=hashlib.sha256(data.numpy().tobytes()).hexdigest(),
                device_codes=device_ids.tolist(),
                encode_disagreements=int((ids != device_ids).sum()),
                code_count=ids.numel(),
                max_abs=error.max().item(),
                mean_abs=error.mean().item(),
                cosine=torch.nn.functional.cosine_similarity(
                    expected.flatten(), actual.flatten(), dim=0
                ).item(),
            )
        )
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print([(r["encode_disagreements"], r["max_abs"]) for r in result["runs"]])


if __name__ == "__main__":
    main()
