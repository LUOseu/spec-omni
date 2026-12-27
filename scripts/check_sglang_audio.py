"""Cross-check a real audio tower, SGLang input spans, selection and chunked CPU cache.

No LLM weights, scheduler process or GPU. The patched Thinker method is called with
the Transformers audio tower to isolate feature handling from TP and attention kernels.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import sglang
import torch
from probe_omni_audio import load_encoder, waveform
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req_types import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeThinkerForConditionalGeneration
from sglang.srt.multimodal.mrope_rope_index import get_rope_index_qwen3_omni
from sglang_audio import engine_root, patched
from transformers import AutoConfig, AutoProcessor

from pulsespec.audio_budget import compress, keep_count, load_prior
from pulsespec.sglang_audio import CONFIG, prepare_request, runtime


def prepare_clip(row, root, processor, cfg):
    a = waveform(root / row["audio"])
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "audio"}, {"type": "text", "text": row["question"]}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    x = processor(text=[prompt], audio=[a], return_tensors="pt")
    ids = x.input_ids[0].tolist()
    lo = ids.index(cfg.audio_token_id)
    hi = len(ids) - 1 - ids[::-1].index(cfg.audio_token_id)
    item = MultimodalDataItem(
        modality=Modality.AUDIO,
        feature=x.input_features,
        offsets=[(lo, hi)],
        model_specific_data={"feature_attention_mask": x.feature_attention_mask},
    )
    pos, delta = get_rope_index_qwen3_omni(
        cfg.vision_config.spatial_merge_size,
        cfg.image_token_id,
        cfg.video_token_id,
        cfg.vision_start_token_id,
        input_ids=x.input_ids,
        audio_token_id=cfg.audio_token_id,
        audio_start_token_id=cfg.audio_start_token_id,
        position_id_per_seconds=cfg.position_id_per_seconds,
        audio_seqlens=x.feature_attention_mask.sum(-1),
    )
    return MultimodalProcessorOutput(
        mm_items=[item],
        input_ids=ids,
        audio_token_id=cfg.audio_token_id,
        mrope_positions=pos.squeeze(1),
        mrope_position_delta=delta,
    )


def prefill(request, embed):
    item = request.mm_items[0]

    def chunk(start, end):
        return mm_schedule._get_chunked_prefill_embedding(
            embed,
            [item],
            [0, 1],
            [start],
            [end - start],
            [item.offsets],
            torch.tensor(request.padded_input_ids[start:end]),
        )[0]

    lo, hi = item.offsets[0]
    cut = (lo + hi + 1) // 2
    first = chunk(0, cut)
    second = chunk(cut, len(request.input_ids))
    return torch.cat((first, second))


def check_mixed_width(manifest, processor, cfg, tower):
    """Run the standalone upstream regression with two real clips."""
    items = []
    with manifest.open() as stream:
        for line in stream:
            row = json.loads(line)
            x = prepare_clip(row, manifest.parent, processor, cfg).mm_items[0]
            if not items or x.feature.size(-1) != items[0].feature.size(-1):
                items.append(x)
            if len(items) == 2:
                break
    if len(items) != 2:
        raise ValueError("expected two different clip widths")
    frames = [i.feature[0, :, i.feature_attention_mask[0].bool()] for i in items]
    lengths = [m.size(1) for m in frames]
    calls = []

    def verify_inputs(module, args, kwargs):
        calls.append(kwargs["feature_lens"].tolist())
        if not torch.equal(args[0], torch.cat(frames, 1)):
            raise ValueError("packed frames differ from independent clips")

    with tower.register_forward_pre_hook(verify_inputs, with_kwargs=True):
        encoded = Qwen3OmniMoeThinkerForConditionalGeneration.get_audio_feature(
            SimpleNamespace(audio_tower=tower), items
        )
    expected = sum(i.offsets[0][1] - i.offsets[0][0] + 1 for i in items)
    if calls != [lengths] or encoded.shape != (expected, 2048) or not torch.isfinite(encoded).all():
        raise ValueError("invalid batch lengths or encoder output")
    return dict(
        sglang=sglang.__version__,
        encoder="Qwen3-Omni Transformers CPU FP32",
        frames=lengths,
        packed_equal=True,
        output_shape=list(encoded.shape),
        finite=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prior", type=Path)
    group.add_argument("--mixed-width", action="store_true", help="test standalone upstream patch")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.mixed_width and not patched(engine_root()):
        parser.error("install the PulseSpec hooks first")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    os.environ.pop(CONFIG, None)
    tower, count = load_encoder(args.model, "cpu")
    if args.mixed_width:
        result = check_mixed_width(args.manifest, processor, config.thinker_config, tower)
        with args.out.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(result)
        return
    row = json.loads(args.manifest.read_text().splitlines()[0])
    x = prepare_clip(row, args.manifest.parent, processor, config.thinker_config)
    proxy = SimpleNamespace(audio_tower=tower)
    method = Qwen3OmniMoeThinkerForConditionalGeneration.get_audio_feature
    full = method(proxy, x.mm_items)
    options = dict(method="triage", ratio=0.5, prior=str(args.prior))
    os.environ[CONFIG] = json.dumps(options)
    runtime.cache_clear()
    y = prepare_request(x, row["id"], config.model_type)
    expected, idx = compress(full, keep_count(len(full), 0.5), "triage", load_prior(args.prior))
    mm_schedule.init_mm_embedding_cache(128 << 20)
    calls = []

    def embed(items):
        calls.append(len(items))
        return method(proxy, items)

    combined = prefill(y, embed)
    repeated = prefill(y, embed)
    if calls != [1]:
        raise ValueError(f"unexpected audio encoder calls {calls}")
    mm_schedule.clear_mm_embedding_cache()
    reloaded = prefill(y, embed)
    if calls != [1, 1] or not all(torch.equal(expected, c) for c in (combined, repeated, reloaded)):
        raise ValueError("chunk reconstruction or eviction replay mismatch")
    if x.mm_items[0].cache_key == y.mm_items[0].cache_key:
        raise ValueError("cache namespace collision")
    result = dict(
        sglang=sglang.__version__,
        backend="Transformers audio tower, SGLang chunked embedding cache, CPU FP32",
        tensors=count,
        audio_id=row["audio_id"],
        source_tokens=len(full),
        kept_tokens=len(expected),
        original_prompt=len(x.input_ids),
        compressed_prompt=len(y.input_ids),
        selector="triage",
        selection_sha256=hashlib.sha256(idx.numpy().astype("<i8").tobytes()).hexdigest(),
        requests=3,
        chunks_per_request=2,
        encoder_batches=calls,
        eviction_before_request=3,
        exact_vs_reference=3,
    )
    print(result)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
