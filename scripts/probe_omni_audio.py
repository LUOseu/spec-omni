"""Probe the frozen Qwen3-Omni audio tower with real waveforms, without loading the LLM."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers import WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

from pulsespec.audio_budget import budget_features, compress, keep_count, load_prior


def load_encoder(model, device):
    cfg = json.loads((model / "config.json").read_text())
    audio = cfg["thinker_config"]["audio_config"]
    if cfg["model_type"] != "qwen3_omni_moe":
        raise ValueError("use Qwen3-Omni")
    cfg = Qwen3OmniMoeAudioEncoderConfig(**audio)
    cfg._attn_implementation = "sdpa"
    weight_map = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "thinker.audio_tower."
    by_file = {}
    for key, file in weight_map.items():
        if key.startswith(prefix):
            by_file.setdefault(file, []).append(key)
    weights = {}
    for file, keys in by_file.items():
        with safe_open(model / file, framework="pt", device="cpu") as f:
            for key in keys:
                weights[key[len(prefix) :]] = f.get_tensor(key)
    tower = Qwen3OmniMoeAudioEncoder(cfg).eval()
    tower.load_state_dict(weights, strict=True)
    return tower.to(device), len(weights)


def waveform(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected 16 kHz mono PCM16")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768


def probe(mel, tower, prior):
    encoded = tower(
        mel, feature_lens=torch.tensor([mel.size(-1)], device=mel.device)
    ).last_hidden_state
    n, d = encoded.shape
    frames = mel.size(1)
    if n != frames // 100 * 13 + (frames % 100 + 7) // 8 or d != 2048:
        raise ValueError("unexpected encoder output dimensions")
    if not torch.isfinite(encoded).all():
        raise ValueError("nonfinite encoder output")
    # The encoder starts a new convolution window every 100 frames.
    energy = torch.cat(
        [
            torch.nn.functional.avg_pool1d(x.mean(0).view(1, 1, -1), 8, 8, ceil_mode=True).flatten()
            for x in mel.split(100, dim=1)
        ]
    )
    record = dict(
        source_tokens=n,
        frames=frames,
        energy=energy.tolist(),
        features=budget_features(mel),
        selections=[],
    )
    for method in ["uniform", "merge"] + (["triage"] if prior is not None else []):
        for ratio in (0.25, 0.5, 0.75, 1.0):
            k = keep_count(n, ratio)
            x, idx = compress(encoded, k, method, prior)
            if (
                x.shape != (k, d)
                or not torch.isfinite(x).all()
                or idx.shape != (k,)
                or not (idx.diff() > 0).all()
                or idx[0] < 0
                or idx[-1] >= n
                or (k == n and not torch.equal(encoded, x))
            ):
                raise ValueError("selection invariant failed")
            record["selections"].append(dict(method=method, ratio=ratio, indices=idx.tolist()))
    return record


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args()
    prior = load_prior(args.prior) if args.prior else None
    tower, count = load_encoder(args.model, args.device)
    extractor = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, chunk_length=300)
    report = dict(
        model="Qwen3-Omni-30B-A3B-Instruct",
        backend=f"Transformers {transformers.__version__} · PyTorch {torch.__version__} · {args.device.upper()} FP32",
        tensors=count,
        prior_sha256=hashlib.sha256(args.prior.read_bytes()).hexdigest()
        if prior is not None
        else None,
        clips=[],
    )
    seen = set()
    for line in args.manifest.read_text().splitlines():
        row = json.loads(line)
        if row["audio_id"] in seen:
            continue
        seen.add(row["audio_id"])
        path = args.manifest.parent / row["audio"]
        samples = waveform(path)
        if not len(samples) or len(samples) > extractor.n_samples:
            raise ValueError("empty audio or implicit truncation")
        batch = extractor(
            samples,
            sampling_rate=16000,
            padding="longest",
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        width = batch.input_features.shape[-1]
        if abs(width - len(samples) / extractor.hop_length) >= 1:
            raise ValueError("unexpected frame count or audio truncation")
        mel = batch.input_features[0, :, batch.attention_mask[0, :width].bool()].to(args.device)
        clip = probe(mel, tower, prior)
        clip.update(
            audio_id=row["audio_id"],
            seconds=len(samples) / 16000,
            audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        report["clips"].append(clip)
        print(f"{row['id']} {clip['seconds']} s, {clip['source_tokens']} tokens", flush=True)
        if len(seen) >= args.limit:
            break
    if not seen:
        parser.error("empty manifest")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
