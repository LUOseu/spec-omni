"""Cross GDN implementation with serial vs supplied-block execution on Ora."""

import argparse
import copy
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import transformers
from bench_policy import DIGEST, diff, file_hash, forward
from transformers import Qwen3_5ForConditionalGeneration

from pulsespec.hybrid import Trial, prepare_cache_, triton_decode


def run(net, head, base, ids, mode, cut=5):
    cache = copy.deepcopy(base)
    serial_mode = mode in ("ar", "ar_triton")
    context = triton_decode(net) if mode in ("ar_triton", "block_triton") else nullcontext()
    with context:
        torch.cuda.synchronize()
        start = time.perf_counter()
        if mode == "replay":
            trial = Trial(net, cache)
            logits = head(trial.verify(ids))
            trial.commit_(cut)
        elif serial_mode:
            logits = torch.cat(
                [head(forward(net, x, cache)) for x in ids[:, :cut].split(1, dim=1)], 1
            )
        else:
            logits = head(forward(net, ids[:, :cut], cache))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
    return ms, logits, cache


def serial_vs_block(net, head, base, ids):
    # For every layer record the earliest shape-dependent deviation before
    # and after projecting the same captured activations.
    projections = {}
    hooks = []
    for i, layer in enumerate(net.layers):
        if not hasattr(layer, "linear_attn"):
            continue

        def remember(module, args, out, i=i):
            projections[i] = (module, args[0].detach(), out.detach())

        hooks.append(layer.linear_attn.in_proj_qkv.register_forward_hook(remember))
    try:
        _, _, full = run(net, head, base, ids, "block_triton")
    finally:
        for h in hooks:
            h.remove()
    _, _, token = run(net, head, base, ids, "ar_triton")
    _, _, trial = run(net, head, base, ids, "replay")
    details = []
    for i, (module, x, y) in projections.items():
        one = torch.cat([module(t) for t in x.split(1, dim=1)], 1)
        row = dict(
            layer=i,
            projection_differences=int((one != y).sum()),
            projection_max=float((one - y).abs().max()),
        )
        for field in ("conv_states", "recurrent_states"):
            a = getattr(full.layers[i], field)
            row[field] = dict(
                serial=float((a - getattr(token.layers[i], field)).abs().max()),
                replay=float((a - getattr(trial.layers[i], field)).abs().max()),
            )
        details.append(row)
    return details


def partial_control(net, head, base, ids, cut=2):
    """Compare committed *tensors*, not merely errors relative to a third path."""
    _, _, serial_cache = run(net, head, base, ids, "ar_triton", cut=cut)
    control = None
    checks = {}
    for mode in ("snapshots", "replay", "journal"):
        cache = copy.deepcopy(base)
        trial = Trial(net, cache, mode=mode)
        trial.verify(ids)
        trial.commit_(cut)
        if control is None:
            control = cache
        checks[mode] = dict(vs_serial=diff(cache, serial_cache), vs_snapshot=diff(cache, control))
    return dict(cut=cut, variants=checks)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, default=Path("results/ora.json"))
    args = parser.parse_args()
    if file_hash(args.model / "model.safetensors") != DIGEST:
        raise ValueError("unexpected policy")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    net = model.model.language_model
    head = model.lm_head
    out = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        weights=DIGEST,
        runs=[],
    )
    for probe in json.loads(args.anchors.read_text())["probes"]:
        tokens = torch.tensor(probe["tokens"][:10], device="cuda").view(1, -1) + 248077
        pre, ids = tokens[:, :40], tokens[:, 40:45]
        base = prepare_cache_(net(input_ids=pre, use_cache=True).past_key_values)
        data = dict(
            seed=probe["seed"],
            ids=tokens[0, :45].tolist(),
            measurements=[],
            diagnostic=serial_vs_block(net, head, base, ids),
            partial=partial_control(net, head, base, ids),
        )
        modes = ["ar", "ar_triton", "stock", "block_triton", "replay"]
        for rep in range(-1, 5):
            row = {}
            for mode in modes[rep % 5 :] + modes[: rep % 5]:
                ms, logits, _ = run(net, head, base, ids, mode)
                row[mode] = dict(
                    ms=ms,
                    top=logits.argmax(-1)[0].tolist(),
                    action_top=(logits[..., 248077:252173].argmax(-1)[0] + 248077).tolist(),
                )
            if rep >= 0:
                data["measurements"].append(row)
        print(probe["seed"], {k: round(v["ms"], 3) for k, v in row.items()}, flush=True)
        out["runs"].append(data)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
