"""Warm paired timing for upstream, residual-only and segmented speech paths."""

import argparse
import hashlib
import importlib.metadata
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from bench_wave import synthesize
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import residual_graph
from pulsespec.talker import talker_graph


def checkpoint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("examples/prompts.json"))
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--count", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text())[: args.count]
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Qwen3TTSModel.from_pretrained(
        str(args.model), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    engine.model.eval()
    talker = engine.model.talker
    report = dict(
        weights=checkpoint(args.model / "model.safetensors"),
        codec_weights=checkpoint(args.model / "speech_tokenizer/model.safetensors"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        model=engine.model.tts_model_size,
        qwen_tts=importlib.metadata.version("qwen-tts"),
        transformers=importlib.metadata.version("transformers"),
        limit=args.limit,
        pairs=[],
        warmup=[],
    )
    outer = talker.model.forward
    inner = talker.code_predictor.generate
    with residual_graph(talker, sample=True, strict=True) as graphs, talker_graph(talker) as stats:

        def run(mode, prompt, seed):
            a = graphs.get("calls", 0)
            b = stats["steps"]
            with ExitStack() as stack:
                if mode == "upstream":
                    stack.enter_context(patch.object(talker.code_predictor, "generate", inner))
                if mode != "segmented":
                    stack.enter_context(patch.object(talker.model, "forward", outer))
                values = synthesize(engine, prompt, seed, args.limit)
            values.update(outer_graph=stats["steps"] - b, residual_graph=graphs.get("calls", 0) - a)
            if values["residual_graph"] != values["frames"] * int(mode != "upstream") or values[
                "outer_graph"
            ] != values["frames"] * int(mode == "segmented"):
                raise RuntimeError("execution path not exercised")
            return values

        modes = ["upstream", "residual", "segmented"]
        for mode in modes:
            report["warmup"].append(dict(mode=mode, **run(mode, prompts[0], 43)))
        for seed in args.seeds:
            for i, prompt in enumerate(prompts):
                k = (seed + i) % 3
                row = dict(seed=seed, prompt=prompt)
                for mode in modes[k:] + modes[:k]:
                    row[mode] = run(mode, prompt, seed)
                report["pairs"].append(row)
                print(
                    seed,
                    i,
                    [round(row[m]["ms"]) for m in modes],
                    [row[m]["waveform"] == row["upstream"]["waveform"] for m in modes],
                    flush=True,
                )
                tmp = args.out.with_suffix(".partial")
                tmp.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
                )
                tmp.replace(args.out)


if __name__ == "__main__":
    main()
