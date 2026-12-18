"""Generate one sample with the standard Qwen3-TTS CustomVoice distribution."""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from pulsespec.talker import accelerate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", default="The last train leaves at nine.")
    parser.add_argument("--language", default="English")
    parser.add_argument("--speaker", default="Ryan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--residual-only", action="store_true")
    parser.add_argument("--sub-temperature", type=float, default=0.9)
    parser.add_argument("--sub-top-k", type=int, default=50)
    parser.add_argument("--sub-top-p", type=float, default=1.0)
    args = parser.parse_args()
    engine = Qwen3TTSModel.from_pretrained(
        args.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    engine.model.eval()
    torch.manual_seed(args.seed)
    with accelerate(engine, segmented=not args.residual_only) as stats:
        waves, rate = engine.generate_custom_voice(
            text=args.text,
            speaker=args.speaker,
            language=args.language,
            non_streaming_mode=True,
            do_sample=True,
            subtalker_dosample=True,
            subtalker_top_k=args.sub_top_k,
            subtalker_top_p=args.sub_top_p,
            subtalker_temperature=args.sub_temperature,
            max_new_tokens=512,
        )
    sf.write(args.out, waves[0], rate)
    print(
        f"{len(waves[0]) / rate:.2f} seconds, {stats['residual'].get('calls', 0)} residual replays, {stats['outer'].get('steps', 0)} outer steps"
    )


if __name__ == "__main__":
    main()
