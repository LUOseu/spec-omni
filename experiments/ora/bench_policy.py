"""Offline Ora 9B hybrid-cache laboratory. No robot interface.

A synthetic history of codec IDs fixes a reproducible decoder workload. All
branches consume identical teacher-forced inputs. Timing excludes prefill,
cache fixture setup, cameras, drafting, sampling and action decoding.
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import Qwen3_5ForConditionalGeneration

from pulsespec.hybrid import Trial, prepare_cache_

DIGEST = "0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884"


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(8 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def forward(net, ids, cache):
    return net(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state


def serial(net, ids, cache):
    return torch.cat([forward(net, tok, cache) for tok in ids.split(1, dim=1)], dim=1)


def diff(cache, control):
    errors = {"conv": [], "state": [], "k": [], "v": []}
    if cache.get_seq_length() != control.get_seq_length():
        raise ValueError("KV length mismatch")
    for a, b in zip(cache.layers, control.layers, strict=True):
        for field, key in [
            ("conv_states", "conv"),
            ("recurrent_states", "state"),
            ("keys", "k"),
            ("values", "v"),
        ]:
            x = getattr(a, field, None)
            if x is not None:
                errors[key].append((x.float() - getattr(b, field).float()).abs().max())
    return {k: float(torch.stack(v).max()) for k, v in errors.items()}


def cut_test(net, head, base, ids, correction, cut):
    control = copy.deepcopy(base)
    if cut:
        serial(net, ids[:, :cut], control)
    gold = copy.deepcopy(control)
    next_logits = head(forward(net, correction, control)).float()
    rows = {}
    for mode in ["stock_crop", "crop_only", "snapshots", "replay", "journal"]:
        branch = copy.deepcopy(base)
        if mode == "stock_crop":
            forward(net, ids, branch)
            branch.crop(base.get_seq_length() + cut)
        else:
            trial = Trial(net, branch, mode="replay" if mode == "crop_only" else mode)
            trial.verify(ids)
            trial.commit_(ids.size(1) if mode == "crop_only" else cut)
            if mode == "crop_only":
                branch.crop(base.get_seq_length() + cut)
        errors = diff(branch, gold)
        logits = head(forward(net, correction, branch)).float()
        rows[mode] = dict(
            errors=errors,
            after_token=int(logits.argmax()),
            ar_token=int(next_logits.argmax()),
            max_logit_delta=float((logits - next_logits).abs().max()),
            tv=float((logits.softmax(-1) - next_logits.softmax(-1)).abs().sum() / 2),
        )
    return dict(cut=cut, variants=rows)


def time_block(net, head, base, ids, mode):
    cache = copy.deepcopy(base)
    torch.cuda.synchronize()
    start = time.perf_counter()
    if mode == "ar":
        logits = torch.cat([head(forward(net, tok, cache)) for tok in ids.split(1, dim=1)], dim=1)
    elif mode == "stock":
        logits = head(forward(net, ids, cache))
    else:
        trial = Trial(net, cache, mode=mode)
        logits = head(trial.verify(ids))
        trial.commit_(ids.size(1))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    return ms, logits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, default=Path("results/ora.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one repeat required")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    layout = json.loads((args.model / "action_config.json").read_text())["token_layout"]
    offset = layout["action_token_offset"]
    if (offset, layout["action_token_count"]) != (248077, 4096):
        raise ValueError("incompatible action vocab")
    result = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        transformers=transformers.__version__,
        weights=file_hash(args.model / "model.safetensors"),
        mode="teacher_forced_action_ids",
        offset=offset,
        repeats=args.repeats,
        runs=[],
    )
    if result["weights"] != DIGEST:
        raise ValueError("expected pinned Ora-BF16 weight digest")
    print("load", result, flush=True)
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(k):
            raise ValueError(f"{k}: {str(loading[k])[:400]}")
    model.eval()
    net = model.model.language_model
    head = model.lm_head
    anchors = json.loads(args.anchors.read_text())
    for example in anchors["probes"]:
        tokens = torch.tensor(example["tokens"][:10], device="cuda").view(1, -1) + offset
        pre, ids, repair = tokens[:, :40], tokens[:, 40:45], tokens[:, 45:46]
        base = prepare_cache_(net(input_ids=pre, use_cache=True).past_key_values)
        run = dict(seed=example["seed"], ids=tokens[0, :46].tolist(), cuts=[], measurements=[])
        for n in range(6):
            run["cuts"].append(cut_test(net, head, base, ids, repair, n))
        modes = ["ar", "stock", "snapshots", "replay", "journal"]
        for rep in range(-1, args.repeats):
            values = {}
            for mode in modes[rep % 5 :] + modes[: rep % 5]:
                ms, logits = time_block(net, head, base, ids, mode)
                values[mode] = dict(
                    ms=ms,
                    top=logits.argmax(-1)[0].tolist(),
                    action_top=(
                        logits[..., offset : offset + 4096].argmax(-1)[0] + offset
                    ).tolist(),
                )
            if rep >= 0:
                run["measurements"].append(values)
        result["runs"].append(run)
        print(example["seed"], {k: round(v["ms"], 2) for k, v in values.items()}, flush=True)
    result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
