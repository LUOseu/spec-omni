"""Preset coverage and outer Talker ablation under matched sampling."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from bench_wave import synthesize
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import residual_graph
from pulsespec.talker import talker_graph

PRESETS = [
    (0.9, 50, 1.0),
    (0.7, 20, 0.85),
    (1.0, 0, 1.0),
    (1.15, 0, 0.92),
    (0.5, 1, 1.0),
    (0.7, 20, 0.85),
]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--limit", type=int, default=48)
    parser.add_argument("--presets", type=int, default=len(PRESETS))
    parser.add_argument(
        "--modes", nargs="+", default=["upstream", "residual", "segmented", "static"]
    )
    args = parser.parse_args()
    prompts = json.loads(Path("examples/prompts.json").read_text())[: args.count]
    engine = Qwen3TTSModel.from_pretrained(
        args.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    engine.model.eval()
    talker = engine.model.talker
    report = dict(
        torch=torch.__version__,
        device=torch.cuda.get_device_name(),
        model=engine.model.tts_model_size,
        cuda=torch.version.cuda,
        prompts=prompts,
        limit=args.limit,
        runs={},
    )
    for mode in args.modes:
        print(mode, flush=True)
        record = {"rows": [], "setup": []}
        report["runs"][mode] = record
        with ExitStack() as stack:
            stats = {}
            outer = {}
            if mode != "upstream":
                stats = stack.enter_context(
                    residual_graph(talker, sample=True, max_graphs=5, strict=True)
                )
            if mode in ["segmented", "static"]:
                outer = stack.enter_context(talker_graph(talker, mode=mode))
            for j, settings in enumerate(PRESETS[: args.presets]):
                torch.cuda.synchronize()
                start = time.perf_counter()
                synthesize(engine, prompts[0], 42, 4, settings)
                torch.cuda.synchronize()
                record["setup"].append(
                    dict(ms=(time.perf_counter() - start) * 1000, captures=stats.get("captures", 0))
                )
                for i, prompt in enumerate(prompts):
                    before = stats.get("calls", 0)
                    steps = outer.get("steps", 0)
                    row = synthesize(engine, prompt, j, args.limit, settings)
                    row.update(
                        prompt=i,
                        seed=j,
                        settings=settings,
                        replays=stats.get("calls", 0) - before,
                        outer_steps=outer.get("steps", 0) - steps,
                    )
                    if mode != "upstream" and row["replays"] != row["frames"]:
                        raise ValueError("missing residual graph")
                    if mode in ("segmented", "static") and row["outer_steps"] != row["frames"]:
                        raise ValueError("missing outer graph")
                    if mode != "upstream":
                        ref = report["runs"]["upstream"]["rows"][len(record["rows"])]
                        row["match"] = all(
                            row[k] == ref[k]
                            for k in (
                                "codes",
                                "rng",
                                "waveform",
                                "stop",
                                "last_id",
                                "samples",
                                "rate",
                            )
                        )
                    record["rows"].append(row)
                    print(j, i, row["frames"], round(row["ms"]), row.get("match"), flush=True)
                    tmp = args.out.with_suffix(".partial")
                    tmp.write_text(
                        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
                    )
                    tmp.replace(args.out)


if __name__ == "__main__":
    main()
