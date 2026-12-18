"""Public faster-qwen3-tts entry point, isolated from the upstream 4.x environment."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from faster_qwen3_tts import FasterQwen3TTS
from faster_qwen3_tts import generate as generation


def digest(b):
    return hashlib.sha256(b).hexdigest()


def run(engine, prompt, seed, limit):
    language, speaker, text = prompt
    tokens = []
    original = generation.fast_generate

    def track(*args, **kw):
        ids, timing = original(*args, **kw)
        tokens.append(ids)
        return ids, timing

    torch.manual_seed(seed)
    with patch.object(generation, "fast_generate", track):
        torch.cuda.synchronize()
        start = time.perf_counter()
        waves, rate = engine.generate_custom_voice(
            text=text,
            language=language,
            speaker=speaker,
            non_streaming_mode=True,
            do_sample=True,
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            repetition_penalty=1.05,
            max_new_tokens=limit,
            min_new_tokens=2,
        )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
    if len(tokens) != 1 or tokens[0] is None or not len(waves[0]):
        raise RuntimeError("empty output")
    audio = waves[0]
    ids = tokens[0].long().cpu()
    return dict(
        prompt=prompt,
        seed=seed,
        ms=ms,
        samples=len(audio),
        rate=rate,
        frames=len(ids),
        capped=len(ids) >= limit,
        codes=digest(ids.numpy().tobytes()),
        waveform=digest(audio.tobytes()),
        rng=digest(torch.cuda.get_rng_state().numpy().tobytes()),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--reference", action="store_true", help="unaccelerated qwen-tts-hf control"
    )
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    prompts = json.loads(Path("examples/prompts.json").read_text())[: args.count]
    engine = FasterQwen3TTS.from_pretrained(
        args.model, device="cuda", dtype=torch.bfloat16, attn_implementation="sdpa", backend="torch"
    )
    from bench_routes import checkpoint

    result = dict(
        weights=checkpoint(Path(args.model) / "model.safetensors"),
        codec_weights=checkpoint(Path(args.model) / "speech_tokenizer/model.safetensors"),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        versions={
            n: importlib.metadata.version(n)
            for n in ("qwen-tts-hf", "faster-qwen3-tts", "transformers")
        },
        rows=[],
    )
    if args.reference:
        from bench_wave import synthesize

        def execute(prompt, seed, limit):
            return dict(seed=seed, prompt=prompt, **synthesize(engine.model, prompt, seed, limit))
    else:

        def execute(prompt, seed, limit):
            return run(engine, prompt, seed, limit)

    result["reference"] = args.reference
    execute(prompts[0], 42, 5)
    execute(prompts[0], 43, 96)
    for seed in args.seeds:
        for i, prompt in enumerate(prompts):
            row = execute(prompt, seed, 96)
            result["rows"].append(row)
            print(seed, i, row["frames"], round(row["ms"], 1), flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
