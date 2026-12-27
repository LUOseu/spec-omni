"""Replay all residual verification widths on identical Qwen3-TTS frame inputs."""

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch
from bench_tts import collect, prepare, sha, valid_logits
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import CodebookMismatch, serial, verify_heads
from pulsespec.talker import accelerate


def integrated(engine, kwargs, reference):
    """Run independent utterances. Each check starts at its own frame zero."""
    records = []
    for width in [None, *range(2, 9)]:
        entry = dict(width=width, exact=False)
        with accelerate(engine, segmented=True, sample=False, verify_width=width) as stats:
            try:
                codes = engine.model.generate(**kwargs)[0][0]
            except CodebookMismatch as error:
                entry["blocked"] = error.detail
            else:
                if stats["outer"]["steps"] != len(codes) or stats["residual"]["calls"] != len(
                    codes
                ):
                    raise ValueError("incomplete graph or residual verification coverage")
                entry.update(codes=codes.tolist(), exact=torch.equal(codes, reference))
            # The serial context owns a live CUDA graph under "decode".
            entry["stats"] = {
                name: {key: value for key, value in counts.items() if key != "decode"}
                for name, counts in stats.items()
            }
        records.append(entry)
    return records


def replay(predictor, inputs, codes):
    rows = []
    for frame, (x, ref) in enumerate(zip(inputs, codes, strict=True)):
        control = serial(predictor, x)
        windows = []
        for width in range(2, 9):
            candidate, counts = verify_heads(predictor, x, width)
            windows.append(dict(width=width, codes=candidate[0].tolist(), **counts))
        rows.append(
            dict(
                frame=frame,
                cb0=int(ref[0]),
                reference=ref[1:].tolist(),
                serial=control[0].tolist(),
                windows=windows,
            )
        )
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("examples/prompts.json"))
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--segmented-check", action="store_true", help="also decode end to end on CUDA"
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if args.out.exists() or not 1 <= args.count <= len(prompts) or args.frames < 1:
        parser.error("use a new file, available prompts and a positive frame cap")
    if args.segmented_check and args.device != "cuda":
        parser.error("--segmented-check requires --device cuda")
    torch.manual_seed(17)
    engine = Qwen3TTSModel.from_pretrained(
        str(args.model),
        device_map=args.device,
        dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model = engine.model.eval()
    if model.tts_model_type != "custom_voice" or model.talker.config.num_code_groups != 16:
        parser.error("use a 16-book CustomVoice model")
    report = dict(
        weights=sha(args.model / "model.safetensors"),
        prompts=sha(args.prompts),
        device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        dtype=args.dtype,
        torch=torch.__version__,
        transformers=importlib.metadata.version("transformers"),
        qwen_tts=importlib.metadata.version("qwen-tts"),
        limit=args.frames,
        scope="greedy residual replay on common upstream frame inputs",
        runs=[],
    )
    failed = False
    for i, prompt in enumerate(prompts[: args.count]):
        codes, inputs, _, logits, _ = collect(model, prepare(engine, prompt, args.frames))
        if not inputs:
            raise ValueError(f"prompt {i} yielded no usable frames")
        stop = int(valid_logits(model.talker, logits[-1]).argmax())
        rows = replay(model.talker.code_predictor, inputs, codes)
        report["runs"].append(
            dict(
                prompt_index=i,
                language=prompt[0],
                frames=rows,
                last_id=stop,
                capped=stop != model.talker.config.codec_eos_token_id,
            )
        )
        failed |= any(
            r["serial"] != r["reference"] or any(w["codes"] != r["reference"] for w in r["windows"])
            for r in rows
        )
        if args.segmented_check:
            checks = integrated(engine, prepare(engine, prompt, args.frames), codes)
            report["runs"][-1]["segmented"] = checks
            failed |= any(not check["exact"] for check in checks)
        print(i, prompt[0], len(rows), "frames", flush=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
