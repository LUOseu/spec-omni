"""Warm full CustomVoice synthesis. Includes text processing and waveform decode."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import residual_graph


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def synthesize(engine, prompt, seed, limit, settings=(0.9, 50, 1.0)):
    torch.manual_seed(seed)
    language, speaker, text = prompt
    frames = []
    stopping = []
    generate = engine.model.talker.generate

    def track_stop(*args, **kwargs):
        result = generate(*args, **kwargs)
        stopping.append(result.sequences[:, -1].detach())
        return result

    def record(module, args, out):
        ids = out.hidden_states[1]
        if ids is not None:
            frames.append(ids.detach())

    with (
        patch.object(engine.model.talker, "generate", track_stop),
        engine.model.talker.register_forward_hook(record),
    ):
        torch.cuda.synchronize()
        start = time.perf_counter()
        waves, rate = engine.generate_custom_voice(
            text=text,
            language=language,
            speaker=speaker,
            non_streaming_mode=True,
            do_sample=True,
            top_k=50,
            top_p=1.0,
            temperature=0.9,
            repetition_penalty=1.05,
            subtalker_dosample=True,
            subtalker_temperature=settings[0],
            subtalker_top_k=settings[1],
            subtalker_top_p=settings[2],
            max_new_tokens=limit + 1,
        )
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
    codes = torch.cat(frames, 0).cpu()
    audio = waves[0]
    if not len(audio) or not torch.isfinite(torch.as_tensor(audio)).all():
        raise ValueError("invalid waveform")
    return dict(
        ms=ms,
        frames=len(codes),
        samples=len(audio),
        rate=rate,
        capped=len(codes) >= limit,
        last_id=int(stopping[0].item()),
        stop="eos"
        if stopping[0].item() == engine.model.talker.config.codec_eos_token_id
        else "limit",
        codes=digest(codes.numpy().tobytes()),
        waveform=digest(audio.tobytes()),
        rng=digest(torch.cuda.get_rng_state().numpy().tobytes()),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("examples/prompts.json"))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    if min(args.limit - 1, args.count) < 1:
        parser.error("limit>=2 and count>=1 required")
    prompts = json.loads(args.prompts.read_text())[: args.count]
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Qwen3TTSModel.from_pretrained(
        str(args.model), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    engine.model.eval()
    talker = engine.model.talker

    def file_digest(name):
        h = hashlib.sha256()
        with (args.model / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    report = dict(
        weights=file_digest("model.safetensors"),
        codec_weights=file_digest("speech_tokenizer/model.safetensors"),
        transformers=importlib.metadata.version("transformers"),
        qwen_tts=importlib.metadata.version("qwen-tts"),
        eos=talker.config.codec_eos_token_id,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        model=engine.model.tts_model_size,
        dtype="bfloat16",
        limit=args.limit,
        pairs=[],
    )
    synthesize(engine, prompts[0], 42, 5)
    with residual_graph(talker, sample=True) as cache:
        synthesize(engine, prompts[0], 42, 5)
    if not cache.get("calls"):
        raise RuntimeError("pinned sample preset was not intercepted")
    # Exercise longer variable shapes on both paths before timing.
    synthesize(engine, prompts[0], 43, args.limit)
    with residual_graph(talker, sample=True) as warm:
        warm["decode"] = cache["decode"]
        synthesize(engine, prompts[0], 43, args.limit)
    for seed in args.seeds:
        for i, prompt in enumerate(prompts):
            row = dict(seed=seed, prompt=prompt)
            for mode in ["upstream", "graph"] if (seed + i) % 2 == 0 else ["graph", "upstream"]:
                if mode == "graph":
                    with residual_graph(talker, sample=True) as current:
                        current["decode"] = cache["decode"]
                        row[mode] = synthesize(engine, prompt, seed, args.limit)
                        if current["calls"] != row[mode]["frames"]:
                            raise RuntimeError("missing replay")
                else:
                    row[mode] = synthesize(engine, prompt, seed, args.limit)
            for key in ["codes", "waveform", "rng"]:
                row[key + "_equal"] = row["upstream"][key] == row["graph"][key]
            print(
                seed,
                i,
                row["upstream"]["frames"],
                row["codes_equal"],
                row["waveform_equal"],
                row["rng_equal"],
                flush=True,
            )
            report["pairs"].append(row)
            temp = args.out.with_suffix(".partial")
            temp.write_text(
                json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            )
            temp.replace(args.out)


if __name__ == "__main__":
    main()
