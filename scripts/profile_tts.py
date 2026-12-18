"""Warm full synthesis profile. Stream event intervals include host dispatch gaps."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from bench_wave import synthesize
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import residual_graph


def instrument(stack, obj, method, key, events):
    fn = getattr(obj, method)

    def measured(*a, **kw):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn(*a, **kw)
        end.record()
        label = key
        if key == "talker" and kw["inputs_embeds"].shape[1] > 1:
            label = "prefill"
        events.append((label, start, end))
        return out

    stack.enter_context(patch.object(obj, method, measured))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    prompts = json.loads(Path("examples/prompts.json").read_text())[: args.count]
    engine = Qwen3TTSModel.from_pretrained(
        args.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    engine.model.eval()
    talker = engine.model.talker
    report = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        model=engine.model.tts_model_size,
        rows=[],
    )
    with residual_graph(talker, sample=True) as graph:
        synthesize(engine, prompts[0], 42, 5)
        synthesize(engine, prompts[0], 43, 96)
        for i, prompt in enumerate(prompts):
            events = []
            before = graph["calls"]
            with ExitStack() as stack:
                instrument(stack, talker.model, "forward", "talker", events)
                instrument(stack, talker.code_predictor, "generate", "predictor", events)
                instrument(stack, engine.model.speech_tokenizer, "decode", "wave", events)
                row = synthesize(engine, prompt, 0, 96)
            spans = {
                k: [a.elapsed_time(b) for name, a, b in events if name == k]
                for k in ("prefill", "talker", "predictor", "wave")
            }
            if (
                len(spans["predictor"]) != graph["calls"] - before
                or len(spans["talker"]) != row["frames"]
            ):
                raise ValueError("incomplete profile")
            row.update(
                prompt=prompt,
                seed=0,
                spans=spans,
                other_ms=row["ms"] - sum(map(sum, spans.values())),
            )
            report["rows"].append(row)
            print(i, round(row["ms"]), {k: round(sum(v)) for k, v in spans.items()}, flush=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
