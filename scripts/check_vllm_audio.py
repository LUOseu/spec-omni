"""Load the installed vLLM-Omni processor and replay two real clips twice on CPU."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

from pulsespec.audio_bench import read_manifest
from pulsespec.audio_budget import keep_count

CONFIG = "PULSESPEC_VLLM_AUDIO_CONFIG"


def validate(rows, ratio):
    if len(rows) != 4 or len({r["audio_id"] for r in rows}) != 2:
        raise ValueError("use two distinct clips and repeat them in the original order")
    for i, row in enumerate(rows):
        if (
            row["kept"] != keep_count(row["source"], ratio)
            or row["positions"] != row["prompt"]
            or row["delta"] != 0
            or row["hits"] != max(0, i - 1)
            or row["total"] != i + 1
            or any(
                row[k] != rows[i % 2][k]
                for k in ("audio_id", "source", "kept", "media_hash", "prompt")
            )
            or rows[0]["media_hash"] == rows[1]["media_hash"]
        ):
            raise ValueError("placeholder, M-RoPE, identity or cache hit mismatch")
    return [r["kept"] for r in rows[:2]]


def run(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["VLLM_PLUGINS"] = "pulsespec_omni_audio,vllm_omni_register_models"
    if args.method == "native":
        os.environ.pop(CONFIG, None)
    else:
        os.environ[CONFIG] = json.dumps(
            dict(
                method=args.method, ratio=args.ratio, prior=str(args.prior) if args.prior else None
            )
        )

    import soundfile as sf
    import torch
    from transformers import AutoTokenizer
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm.config import ModelConfig
    from vllm.multimodal.cache.base import MultiModalProcessorOnlyCache
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.multimodal.processing import InputProcessingContext, ProcessorInputs
    from vllm.multimodal.processing.context import TimingContext
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerDummyInputsBuilder as Dummy,
    )
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration as Thinker,
    )
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerMultiModalProcessor as Processor,
    )
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerProcessingInfo as Info,
    )

    config = ModelConfig(
        model=str(args.model),
        tokenizer=str(args.model),
        max_model_len=16384,
        dtype="bfloat16",
        enforce_eager=True,
        hf_overrides={"architectures": [Thinker.__name__]},
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    info = Info(InputProcessingContext(config, tokenizer))
    hf = info.get_hf_processor()
    processor = Processor(info, Dummy(info))
    namespace = getattr(Processor, "_pulsespec_namespace", None)
    if (args.method == "native") != (namespace is None):
        raise RuntimeError("vLLM entry point activation mismatch")

    # These four methods require only the Thinker configuration. Bind the installed
    # position logic without initializing a distributed language model or audio tower.
    class Positions:
        config = info.get_hf_config()
        _compute_audio_token_count = Thinker._compute_audio_token_count
        _get_audio_for_video_mapping = Thinker._get_audio_for_video_mapping
        iter_mm_features = Thinker.iter_mm_features
        get_mrope_input_positions = Thinker.get_mrope_input_positions

    cache = MultiModalProcessorOnlyCache(config)
    prompt = tokenizer.encode(
        "<|audio_start|>" + hf.audio_token + "<|audio_end|> Hi!", add_special_tokens=False
    )
    clips = {row["audio_id"]: row["audio"] for row in read_manifest(args.manifest)}
    if len(clips) != 2:
        raise ValueError("expected the two-recording integration manifest")
    rows = []
    for digest, path in list(clips.items()) * 2:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("input recording checksum mismatch")
        data, rate = sf.read(path, dtype="float32")
        items = info.get_data_parser().parse_mm_data({"audio": [(data, rate)]})
        inputs = ProcessorInputs(
            prompt=prompt.copy(),
            mm_data_items=items,
            mm_uuid_items={"audio": [digest]},
            cache=cache,
        )
        result = processor.apply(inputs, TimingContext())
        span = result["mm_placeholders"]["audio"][0]
        key = result["mm_hashes"]["audio"][0]
        expected_key = (
            digest
            if namespace is None
            else hashlib.sha256(json.dumps([namespace, digest]).encode()).hexdigest()
        )
        if key != expected_key or not cache.is_cached_item(expected_key):
            raise RuntimeError("processor or downstream hash bypassed the selected audio budget")
        tokens = result["prompt_token_ids"]
        features = result["mm_kwargs"]["audio"][0]
        feature = MultiModalFeatureSpec(features, "audio", key, span, mm_hash=key)
        pos, delta = Positions().get_mrope_input_positions(tokens, [feature])
        n = int(features["audio_feature_lengths"].data)
        stats = cache.make_stats()
        if (
            len(tokens) != len(prompt) - 1 + span.length
            or tokens[span.offset : span.offset + span.length]
            != [tokenizer.convert_tokens_to_ids(hf.audio_token)] * span.length
            or not torch.equal(pos, torch.arange(len(tokens)).expand(3, -1))
        ):
            raise RuntimeError("incorrect positions or audio token range")
        rows.append(
            dict(
                audio_id=digest,
                mel_frames=n,
                source=n // 100 * 13 + (n % 100 + 7) // 8,
                kept=span.length,
                prompt=len(tokens),
                positions=pos.shape[1],
                delta=delta,
                media_hash=key,
                hits=stats.hits,
                total=stats.total,
            )
        )
    validate(rows, args.ratio or 1.0)
    return dict(
        engine=version("vllm"),
        omni=version("vllm-omni"),
        torch=torch.__version__,
        transformers=version("transformers"),
        device="cpu",
        method=args.method,
        ratio=args.ratio or 1.0,
        namespace=namespace,
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--method", choices=("native", "full", "uniform", "triage", "tetris"), required=True
    )
    parser.add_argument("--ratio", type=float, choices=(0.25, 0.5))
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.out.exists()
        or (args.method == "triage") != bool(args.prior)
        or (args.method in ("native", "full")) == bool(args.ratio)
    ):
        parser.error("check ratio, prior or existing output file")
    record = run(args)
    with args.out.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
