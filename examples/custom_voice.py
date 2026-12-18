"""Generate one sample with the standard Qwen3-TTS CustomVoice distribution."""

import argparse
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import residual_graph


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", default="The last train leaves at nine.")
    parser.add_argument("--language", default="English")
    parser.add_argument("--speaker", default="Ryan")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    engine = Qwen3TTSModel.from_pretrained(
        args.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    engine.model.eval()
    torch.manual_seed(args.seed)
    with residual_graph(engine.model.talker, sample=True) as cache:
        waves, rate = engine.generate_custom_voice(
            text=args.text,
            speaker=args.speaker,
            language=args.language,
            non_streaming_mode=True,
            do_sample=True,
            subtalker_dosample=True,
            subtalker_top_k=50,
            subtalker_top_p=1.0,
            subtalker_temperature=0.9,
            max_new_tokens=512,
        )
    sf.write(args.out, waves[0], rate)
    print(f"{len(waves[0]) / rate:.2f} seconds, {cache.get('calls', 0)} residual graph replays")


if __name__ == "__main__":
    main()
