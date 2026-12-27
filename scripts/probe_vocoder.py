"""Re-run a fixed sequence of codec IDs through SGLang-Omni's non-streaming vocoder."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
from pathlib import Path


def repeats(waves):
    import numpy as np

    if len(waves) < 2 or any(
        w.ndim != 1 or not w.size or w.shape != waves[0].shape or not np.isfinite(w).all()
        for w in waves
    ):
        raise ValueError("need at least two finite mono waveforms of equal length")
    pcm = [np.clip(w * 32768, -32768, 32767).astype("<i2") for w in waves]
    hashes = [hashlib.sha256(w.tobytes()).hexdigest() for w in pcm]
    first = pcm[0].astype(np.int32)
    return dict(
        runs=len(waves),
        samples=len(first),
        distinct_pcm=len(set(hashes)),
        pcm16=hashes,
        max_delta_pcm16=max(int(np.abs(w - first).max()) for w in pcm),
    )


def factory_options(model):
    return dict(
        model_path=str(model),
        device="cuda",
        gpu_id=0,
        dtype="bfloat16",
        attn_implementation="sdpa",
        enable_deterministic_inference=True,
        initial_cuda_graph=False,
        followup_cuda_graph=False,
        codec_state_slots=None,
        max_in_flight=None,
        shares_engine_speech_tokenizer=False,
    )


async def measure(args):
    import numpy as np
    import torch
    from sglang_omni.models.qwen3_tts.payload_types import Qwen3TTSState
    from sglang_omni.models.qwen3_tts.stages import (
        create_vocoder_executor,
        load_qwen3_tts_tokenizer,
    )
    from sglang_omni.models.qwen3_tts.streaming_vocoder import Qwen3TTSStreamingVocoderScheduler
    from sglang_omni.proto.request import OmniRequest, StagePayload

    codes = json.loads(args.codes.read_text())["runs"][0]["codes"]
    if args.factory:
        scheduler = create_vocoder_executor(**factory_options(args.model))
    else:
        tokenizer = load_qwen3_tts_tokenizer(
            str(args.model),
            device="cuda:0",
            dtype="bfloat16",
            attn_implementation="sdpa",
            float32_encoder=False,
        )
        scheduler = Qwen3TTSStreamingVocoderScheduler(
            tokenizer,
            device="cuda:0",
            enable_deterministic_inference=True,
            initial_cuda_graph=False,
            followup_cuda_graph=False,
        )
    results = []
    for frames in args.frames:
        if not 1 <= frames <= len(codes):
            raise ValueError("frame length unavailable")
        waves = []
        for i in range(args.repeats):
            payload = StagePayload(
                request_id=f"{frames}-{i}",
                request=OmniRequest(inputs=""),
                data=Qwen3TTSState(audio_codes=torch.tensor(codes[:frames])).to_dict(),
            )
            (result,) = await scheduler.vocode_payloads([payload])
            if result.data["sample_rate"] != 24000:
                raise ValueError("expected 24 kHz")
            waves.append(np.frombuffer(result.data["audio_waveform"], dtype=np.float32).copy())
        results.append(dict(frames=frames, **repeats(waves)))
        print(frames, results[-1]["distinct_pcm"], results[-1]["max_delta_pcm16"], flush=True)
    return dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cudnn=torch.backends.cudnn.version(),
        deterministic=torch.backends.cudnn.deterministic,
        sglang=importlib.metadata.version("sglang"),
        transformers=importlib.metadata.version("transformers"),
        qwen_tts=importlib.metadata.version("qwen-tts"),
        dtype="bfloat16",
        sample_rate=24000,
        source_sha256=hashlib.sha256(args.codes.read_bytes()).hexdigest(),
        results=results,
        **({"via_factory": True} if args.factory else {}),
    )


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--factory", action="store_true", help="exercise the stage factory and warmup"
    )
    parser.add_argument("--codes", type=Path, default=Path("results/tts-06-bf16.json"))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--frames", nargs="+", type=int, default=[8, 13, 16, 24, 64, 96])
    args = parser.parse_args()
    if args.repeats < 2 or args.out.exists():
        parser.error("use at least two repeats and a new output file")
    with torch.inference_mode():
        report = asyncio.run(measure(args))
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return int(any(r["distinct_pcm"] > 1 for r in report["results"]))


if __name__ == "__main__":
    raise SystemExit(main())
