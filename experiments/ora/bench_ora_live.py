"""Offline, generated continuations on original held-out Ora observation tensors.

Each phase is explicitly selected. An action-only call predicts five FSQ IDs
and decodes the normalized chunk. A reasoning probe starts at <think>. No
physical robot, policy service, trajectory simulator or camera I/O is involved.
"""

import argparse
import io
import json
import tarfile
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from bench_ora import load_codec
from bench_policy import DIGEST, file_hash
from transformers import Qwen3_5ForConditionalGeneration

from pulsespec.hybrid import Trial, prepare_cache_, scan_prefill, triton_decode
from pulsespec.ora import ACTION_END, ACTION_START, END, THINK, DFlash2, FeatureTap

DF = "5f5f71de9230ce36c118901fe0cbced08dd535298cc0ab296a1bd5fd44d27b68"
PROBES = "d1bfca3c2631f7448e3a4198acba4f60b04721c4a99bd9e00b2ee6d726de7271"


def mark():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() * 1000


def vision(model, data):
    ids = data["input_ids"][None]
    embeds = model.get_input_embeddings()(ids)
    features = model.get_image_features(
        data["pixel_values"], data["image_grid_thw"], return_dict=True
    )
    pixels = torch.cat(features.pooler_output, dim=0).to(embeds)
    mask, _ = model.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=pixels)
    return embeds.masked_scatter(mask, pixels)


def project(head, x, action, sliced):
    if not action:
        return head(x)[..., :ACTION_START].argmax(-1)
    if sliced:
        scores = F.linear(x, head.weight[ACTION_START:ACTION_END])
    else:
        scores = head(x)[..., ACTION_START:ACTION_END]
    return scores.argmax(-1) + ACTION_START


def generate(model, proposal, codec, data, phase, mode, limit, width):
    """Output token count includes a sampled first action, excludes forced think."""
    net = model.model.language_model
    use_scan = mode.startswith("scan_")
    head = model.lm_head
    action = phase == "action"
    sliced = mode.endswith("_slice")
    speculative = mode.startswith(("crop", "replay"))
    rounds = []
    proposal.reset()
    with FeatureTap(net) if speculative else nullcontext() as tap:
        start = mark()
        embeds = vision(model.model, data)
        after_vision = mark()
        with scan_prefill(net) if use_scan else nullcontext():
            pre = net(inputs_embeds=embeds, position_ids=data["position_ids"], use_cache=True)
        cache = prepare_cache_(pre.past_key_values)
        anchor = (
            project(head, pre.last_hidden_state[:, -1:], True, sliced)
            if action
            else embeds.new_full((1, 1), THINK, dtype=torch.long)
        )
        after_pre = mark()
        if speculative:
            proposal.ingest(tap.take())
        after_ingest = mark()
        generated = [anchor] if action else []
        # Decoder positions are multimodal coordinates. The drafter instead
        # counts rows in the retained feature stream.
        position = data["position_ids"][..., -1:] + 1
        remaining = limit - int(action)
        with triton_decode(net) if embeds.is_cuda else nullcontext():
            while remaining:
                n = min(width, remaining) if speculative else 1
                block = anchor
                if n > 1:
                    draft = proposal.propose(anchor, n - 1, action=action)
                    block = torch.cat([anchor, draft[None]], 1)
                positions = position + torch.arange(n, device=embeds.device)
                if n == 1:
                    hidden = net(
                        input_ids=block,
                        position_ids=positions,
                        past_key_values=cache,
                        use_cache=True,
                    ).last_hidden_state
                else:
                    trial = Trial(net, cache, mode="replay" if embeds.is_cuda else "portable")
                    hidden = trial.verify(block, position_ids=positions)
                predictions = project(head, hidden, action, sliced)
                count = n
                if n > 1:
                    count = 1 + int((predictions[:, :-1] == block[:, 1:]).int().cumprod(1).sum())
                stop = False
                if not action:
                    stops = (predictions[0, :count] == END).nonzero()
                    if len(stops):
                        stop = True
                        count = int(stops[0, 0]) + 1
                if n > 1:
                    if mode.startswith("crop"):
                        old = cache.get_seq_length()
                        trial.commit_(n)
                        cache.crop(old + count)
                    else:
                        trial.commit_(count)
                generated.append(predictions[:, :count])
                rounds.append((n, count, block))
                remaining -= count
                if stop or remaining == 0:
                    break
                if speculative:
                    proposal.ingest(tap.take(count))
                anchor = predictions[:, count - 1 : count]
                position = position + count
        codes = torch.cat(generated, dim=1)
        after_decode = mark()
        if action:
            chunk = codec.decode_policy_tokens(codes - ACTION_START)
        finish = mark()
    return dict(
        phase=phase,
        mode=mode,
        ids=codes[0].tolist(),
        stop=("chunk" if action else "eos" if stop else "limit"),
        actions=chunk.cpu().tolist() if action else None,
        rounds=[dict(width=n, committed=count, inputs=b[0].tolist()) for n, count, b in rounds],
        ms=dict(
            vision=after_vision - start,
            prefill=after_pre - after_vision,
            ingest=after_ingest - after_pre,
            decode=after_decode - after_ingest,
            fsq=finish - after_decode,
            total=finish - start,
        ),
    )


def head_bench(head, hidden):
    data = []
    for n in (1, 4, 5):
        x = hidden[:, -n:]
        full = head(x)[..., ACTION_START:ACTION_END]
        small = F.linear(x, head.weight[ACTION_START:ACTION_END])
        row = dict(
            rows=n,
            max_abs=float((full - small).abs().max()),
            mismatches=int((full.argmax(-1) != small.argmax(-1)).sum()),
            full=[],
            sliced=[],
        )
        for r in range(10):
            for name in ["full", "sliced"] if r % 2 == 0 else ["sliced", "full"]:
                t = mark()
                for _ in range(10):
                    project(head, x, True, name == "sliced")
                row[name].append((mark() - t) / 10)
        data.append(row)
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cpu-smoke",
        action="store_true",
        help="functional single observation only, no timing claims",
    )
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help="exercise both prefill paths at every observed length",
    )
    parser.add_argument("--prefill-ablation", action="store_true")
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    if not (1 <= args.count <= 82 and 2 <= args.width <= 16 and 1 <= args.tokens <= 512):
        parser.error("invalid test sizes")
    tar = args.draft / "calibrations/heldout-probes.tar"
    for f, sha in [
        (args.model / "model.safetensors", DIGEST),
        (args.draft / "model.safetensors", DF),
        (tar, PROBES),
    ]:
        if file_hash(f) != sha:
            raise ValueError(f"wrong artifact {f.name}")
    device = "cpu" if args.cpu_smoke else "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(args.model),
        dtype=torch.bfloat16,
        device_map=device,
        attn_implementation="sdpa",
        local_files_only=True,
        output_loading_info=True,
    )
    if any(
        loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError("incomplete target load")
    model.eval()
    net = model.model.language_model
    proposal = DFlash2(args.draft, net.embed_tokens.weight, model.lm_head.weight)
    codec = load_codec(args.codec, False).to(device)
    report = dict(
        weights=DIGEST,
        draft=DF,
        probes=PROBES,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=transformers.__version__,
        device="cpu" if args.cpu_smoke else torch.cuda.get_device_name(),
        width=args.width,
        text_budget=8 if args.cpu_smoke else args.tokens,
        records=[],
        prewarm=args.prewarm,
    )
    with tarfile.open(tar, "r") as archive:
        names = sorted(archive.getnames())
        # Spread observations across the archive and keep one per episode for small runs.
        selected = [names[i * len(names) // args.count] for i in range(args.count)]
        warmed = set()
        for idx, name in enumerate(selected):
            obs = torch.load(
                io.BytesIO(archive.extractfile(name).read()), map_location="cpu", weights_only=True
            )
            data = {
                k: obs[k].to(device)
                for k in ["input_ids", "pixel_values", "image_grid_thw", "position_ids"]
            }
            if len(data["image_grid_thw"]) != 3:
                raise ValueError("expected three cameras")
            if args.cpu_smoke:
                report["observation"] = name
                print("CPU functional test", name, flush=True)
                for phase in ["action", "reason"]:
                    row = generate(
                        model,
                        proposal,
                        codec,
                        data,
                        phase,
                        "replay_slice",
                        5 if phase == "action" else 8,
                        args.width,
                    )
                    row.pop("ms")
                    report["records"].append(row)
                    print(row["ids"], flush=True)
                args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                return
            pre = net(
                inputs_embeds=vision(model.model, data),
                position_ids=data["position_ids"],
                use_cache=False,
            )
            first_logits = model.lm_head(pre.last_hidden_state[:, -1])[0]
            options = torch.cat(
                [
                    torch.arange(ACTION_START, ACTION_END + 1, device=device),
                    torch.tensor([THINK], device=device),
                ]
            )
            route = int(options[first_logits[options].argmax()])
            row = dict(
                name=name,
                prompt_length=len(data["input_ids"]),
                grid=data["image_grid_thw"].tolist(),
                first_unforced=route,
                reference_actions=obs["action_ids"].tolist(),
                runs=[],
            )
            if idx == 0:
                report["head"] = head_bench(model.lm_head, pre.last_hidden_state)
                for phase in ["action", "reason"]:
                    for mode in (
                        ["ar_slice", "scan_ar_slice"]
                        if args.prefill_ablation
                        else ["ar", "replay_slice"]
                    ):
                        generate(
                            model,
                            proposal,
                            codec,
                            data,
                            phase,
                            mode,
                            5 if phase == "action" else 16,
                            args.width,
                        )
            if args.prewarm and row["prompt_length"] not in warmed:
                for method in ("ar_slice", "scan_ar_slice"):
                    generate(model, proposal, codec, data, "action", method, 5, args.width)
                warmed.add(row["prompt_length"])
            for phase, modes in [
                ("action", ["ar", "ar_slice", "replay", "replay_slice", "crop_slice"]),
                ("reason", ["ar", "replay", "crop"]),
            ]:
                if args.prefill_ablation:
                    modes = (
                        ["ar_slice", "scan_ar_slice"] if phase == "action" else ["ar", "scan_ar"]
                    )
                for mode in modes[idx % len(modes) :] + modes[: idx % len(modes)]:
                    item = generate(
                        model,
                        proposal,
                        codec,
                        data,
                        phase,
                        mode,
                        5 if phase == "action" else args.tokens,
                        args.width,
                    )
                    row["runs"].append(item)
                    print(
                        idx,
                        phase,
                        mode,
                        len(item["ids"]),
                        len(item["rounds"]),
                        round(item["ms"]["total"], 1),
                        flush=True,
                    )
            report["records"].append(row)
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            tmp = args.out.with_suffix(".partial")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
