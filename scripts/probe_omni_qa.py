"""Small CPU-only Qwen3-Omni multiple-choice check with one decoder layer resident.

Evaluate the first-token choice for each question. Shared audio prefixes are
causal. Every question attends to that prefix and its own suffix only. This
is a quality diagnostic, not a serving latency or free-generation benchmark.
"""

import argparse
import hashlib
import json
import string
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers
from probe_omni_audio import load_encoder, waveform
from safetensors import safe_open
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeTextRMSNorm,
    Qwen3OmniMoeThinkerTextDecoderLayer,
    Qwen3OmniMoeThinkerTextRotaryEmbedding,
)

from pulsespec.audio_bench import read_manifest
from pulsespec.audio_budget import METHODS, compress, keep_count, load_prior, transition_indices
from pulsespec.sglang_audio import encode_clip


def branch_layout(prefix, lengths):
    """Build a dense SDPA mask for a short diagnostic, never for a production batch."""
    if prefix < 0 or not lengths or min(lengths) < 1:
        raise ValueError("empty or negative span")
    n = prefix + sum(lengths)
    if n > 5000:
        raise ValueError("use a smaller set of questions per recording")
    positions = torch.arange(n)
    mask = torch.zeros(n, n, dtype=torch.bool)
    mask[:, :prefix] = True
    ends = []
    offset = prefix
    for length in lengths:
        end = offset + length
        mask[offset:end, offset:end] = True
        positions[offset:end] -= offset - prefix
        ends.append(end - 1)
        offset = end
    return mask.tril_()[None, None], positions[None, None], ends


def load_decoder_layer(config, i, read):
    """Pack the checkpoint's separate gate/up/down projections for HF eager MoE."""
    prefix = f"thinker.model.layers.{i}."
    with torch.device("meta"):
        layer = Qwen3OmniMoeThinkerTextDecoderLayer(config, i)
    state = {}
    for key, param in layer.named_parameters():
        if key.startswith("mlp.experts."):
            tensor = torch.empty(param.shape, dtype=torch.float32)
            parts = ("gate", "up") if key.endswith("gate_up_proj") else ("down",)
            for expert, output in enumerate(tensor):
                for part, dest in zip(parts, output.chunk(len(parts)), strict=True):
                    src = read(f"{prefix}mlp.experts.{expert}.{part}_proj.weight")
                    if src.shape != dest.shape:
                        raise ValueError(f"unexpected expert shape for {key}")
                    dest.copy_(src)
            state[key] = tensor
        else:
            state[key] = read(prefix + key).float()
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.eval()


def make_sequences(processor, cfg, rows, audio, embedding, rotary):
    """Use the tokenizer's chat template and splice projected features before the question."""
    tokenizer = processor.tokenizer
    prefix = None
    suffixes = []
    for row in rows:
        parts = [{"type": "audio"}] if audio is not None else []
        parts.append({"type": "text", "text": row["prompt"]})
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if audio is None:
            prefix = []
            suffixes.append(ids)
        else:
            if ids.count(cfg.audio_token_id) != 1:
                raise ValueError("expected one audio placeholder")
            idx = ids.index(cfg.audio_token_id)
            if prefix is not None and prefix != ids[:idx]:
                raise ValueError("different pre-audio prefixes")
            prefix = ids[:idx]
            suffixes.append(ids[idx + 1 :])
    text = embedding[torch.tensor(prefix + sum(suffixes, []))].float()
    length = len(prefix)
    if audio is not None:
        text = torch.cat((text[:length], audio, text[length:]))
        length += len(audio)
    mask, pos, ends = branch_layout(length, [len(x) for x in suffixes])
    hidden = text.unsqueeze(0)
    return dict(hidden=hidden, mask=mask, rotary=rotary(hidden, pos), ends=ends, rows=rows)


def prepare(args, cfg, processor, read):
    grouped = defaultdict(list)
    for row in read_manifest(args.manifest):
        if row["task"] != "qa":
            raise ValueError("expected multiple-choice questions")
        grouped[row["audio_id"]].append(row)
    if not 1 <= len(grouped) <= 8:
        raise ValueError("use 1–8 recordings for the CPU probe")
    tower, _ = load_encoder(args.model, "cpu")
    clips = {}
    middle = {}
    for name, rows in grouped.items():
        samples = waveform(rows[0]["audio"])
        batch = processor.feature_extractor(
            samples,
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_tensors="pt",
            return_attention_mask=True,
        )
        mel = batch.input_features[0]
        if abs(mel.size(1) - len(samples) / 160) >= 1:
            raise ValueError("unexpected frame count or truncated audio")
        encoded, middle[name] = encode_clip(
            tower, mel, torch.tensor([mel.size(1)]), capture_middle=args.tetris
        )
        if args.tetris and (
            len(middle[name]) != len(encoded) or not torch.isfinite(middle[name]).all()
        ):
            raise ValueError("invalid intermediate states")
        if not torch.isfinite(encoded).all():
            raise ValueError("nonfinite audio embedding")
        clips[name] = encoded
        print("encoded", name[:10], encoded.shape, flush=True)
    del tower
    prior = load_prior(args.prior)
    embed = read("thinker.model.embed_tokens.weight")
    rotary = Qwen3OmniMoeThinkerTextRotaryEmbedding(cfg.text_config)
    groups = []
    names = list(grouped)
    for j, (name, rows) in enumerate(grouped.items()):
        encoded = clips[name]
        inputs = [("full", encoded), ("text_only", None)]
        for method in METHODS:
            for r in args.ratios:
                values, _ = compress(encoded, keep_count(len(encoded), r), method, prior)
                inputs.append((f"{method}_{int(r * 100)}", values))
        if args.tetris:
            for r in args.ratios:
                indices = transition_indices(middle[name], keep_count(len(encoded), r))
                inputs.append((f"tetris_{int(r * 100)}", encoded.index_select(0, indices)))
        if args.wrong_audio:
            if len(grouped) == 1:
                raise ValueError("need a second recording for the wrong-audio control")
            inputs.append(("wrong_audio", clips[names[(j + 1) % len(names)]]))
        if args.check_serial:
            # One control per recording, using only the ordinary triangular causal path.
            inputs.append(("single_question", encoded))
        for mode, audio in inputs:
            rs = rows[:1] if mode == "single_question" else rows
            group = make_sequences(processor, cfg, rs, audio, embed, rotary)
            if mode == "single_question":
                group["mask"] = None
            group.update(mode=mode, audio_tokens=len(audio) if audio is not None else 0)
            groups.append(group)
    return groups


def score_groups(groups, tokenizer, norm, head):
    answers = {}
    for group in groups:
        end_states = norm(group["hidden"][0, group["ends"]])
        logits = torch.nn.functional.linear(end_states, head)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite answer logits")
        for row, scores in zip(group["rows"], logits, strict=True):
            labels = string.ascii_uppercase[: len(row["choices"])]
            codes = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
            if any(len(x) != 1 for x in codes):
                raise ValueError("choice labels must be single tokens")
            choices = scores[[ids[0] for ids in codes]]
            answer = labels[int(choices.argmax())]
            raw = int(scores.argmax())
            item = answers.setdefault(
                row["id"],
                dict(
                    id=row["id"],
                    audio_id=row["audio_id"],
                    reference=row["answer"],
                    prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                    audio_sha256=hashlib.sha256(row["audio"].read_bytes()).hexdigest(),
                    arms={},
                ),
            )
            item["arms"][group["mode"]] = dict(
                audio_tokens=group["audio_tokens"],
                predicted=answer,
                correct=answer == row["answer"],
                raw_token=raw,
                raw_matches_choice=raw == codes[labels.index(answer)][0],
                choice_logits=choices.tolist(),
            )
    return list(answers.values())


@torch.inference_mode()
def run(args):
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True).thinker_config
    tc = cfg.text_config
    tc._attn_implementation = "sdpa"
    tc._experts_implementation = "eager"
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {}

        def read(name):
            file = index[name]
            if file not in shards:
                shards[file] = stack.enter_context(
                    safe_open(args.model / file, framework="pt", device="cpu")
                )
            return shards[file].get_tensor(name)

        groups = prepare(args, cfg, processor, read)
        start = time.monotonic()
        for i in range(tc.num_hidden_layers):
            layer = load_decoder_layer(tc, i, read)
            for g in groups:
                g["hidden"] = layer(
                    g["hidden"], attention_mask=g["mask"], position_embeddings=g["rotary"]
                )
            del layer
            if i == 0 or (i + 1) % 4 == 0:
                print(
                    f"{i + 1}/{tc.num_hidden_layers} layers · {time.monotonic() - start:.1f} s",
                    flush=True,
                )
        norm = Qwen3OmniMoeTextRMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
        norm.load_state_dict({"weight": read("thinker.model.norm.weight")})
        answers = score_groups(
            groups, processor.tokenizer, norm, read("thinker.lm_head.weight").float()
        )
    return dict(
        model="Qwen3-Omni-30B-A3B-Instruct",
        layers=tc.num_hidden_layers,
        backend="Transformers SDPA CPU FP32, one layer at a time",
        evaluation="first-token choice rankings",
        torch=torch.__version__,
        transformers=transformers.__version__,
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        prior_sha256=hashlib.sha256(args.prior.read_bytes()).hexdigest(),
        questions=answers,
        **(
            {"transition_layer_index": (cfg.audio_config.encoder_layers - 1) // 2}
            if args.tetris
            else {}
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["model", "manifest", "prior", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--tetris", action="store_true", help="also rank by mid-encoder transition scores"
    )
    parser.add_argument("--wrong-audio", action="store_true")
    parser.add_argument("--check-serial", action="store_true")
    parser.add_argument("--ratios", nargs="+", type=float, choices=(0.25, 0.5, 0.75), default=[0.5])
    args = parser.parse_args()
    if args.out.exists() or len(set(args.ratios)) != len(args.ratios):
        parser.error("use a fresh output and distinct ratios")
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    for q in report["questions"]:
        print(q["id"], q["reference"], {k: v["predicted"] for k, v in q["arms"].items()})


if __name__ == "__main__":
    main()
