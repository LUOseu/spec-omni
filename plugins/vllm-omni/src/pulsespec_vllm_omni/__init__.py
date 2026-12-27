"""Opt-in adapters for the 0.34.0 Qwen3-Omni processor and native Thinker."""

import hashlib
import json
import os
from dataclasses import replace
from functools import wraps
from importlib.metadata import version

from pulsespec.audio_budget import compress, keep_count, transition_indices
from pulsespec.sglang_audio import AudioBudget, encode_clip

CONFIG = "PULSESPEC_VLLM_AUDIO_CONFIG"
_RELEASE = "0.34.0"


def salt_hashes(hashes, budget):
    """Key the processor cache before vLLM builds its per-media KV identifiers."""
    if not hashes.get("audio"):
        return hashes
    salted = []
    for key in hashes["audio"]:
        if not isinstance(key, str) or not key:
            raise ValueError("missing media identity")
        salted.append(hashlib.sha256(json.dumps([budget.namespace, key]).encode()).hexdigest())
    return dict(hashes, audio=salted)


def shorten(output, budget):
    positions = output["mm_placeholders"]
    audio = positions.get("audio", [])
    if not audio or budget.ratio == 1:
        return output
    if len(audio) != 1 or any(v for k, v in positions.items() if k != "audio"):
        raise ValueError("expected one clip without image or video placeholders")
    span = audio[0]
    ids = output["prompt_token_ids"]
    start, n = span.offset, span.length
    if (
        span.is_embed is not None
        and not span.is_embed.all().item()
        or not 0 <= start < start + n <= len(ids)
        or len(set(ids[start : start + n])) != 1
    ):
        raise ValueError("expected a contiguous audio placeholder")
    k = keep_count(n, budget.ratio)
    # Keep raw features intact. Only the scheduler-facing token range shrinks.
    return dict(
        output,
        prompt_token_ids=ids[: start + k] + ids[start + n :],
        mm_placeholders=dict(positions, audio=[replace(span, length=k, is_embed=None)]),
    )


def reduce_audio(tower, audio_input, budget):
    features = audio_input["input_features"]
    lens = audio_input["audio_feature_lengths"]
    lengths = lens.tolist()
    if (
        features.ndim != 2
        or features.size(0) != 128
        or not lengths
        or any(type(t) is not int or t < 1 for t in lengths)
        or sum(lengths) != features.size(-1)
    ):
        raise ValueError("expected packed log-Mel features and CPU lengths")
    result = []
    for i, clip in enumerate(features.split(lengths, dim=-1)):
        encoded, middle = encode_clip(
            tower, clip.to(tower.dtype), lens[i : i + 1], capture_middle=budget.selector == "tetris"
        )
        n = lengths[i] // 100 * 13 + (lengths[i] % 100 + 7) // 8
        if encoded.ndim != 2 or len(encoded) != n:
            raise ValueError("audio encoder length disagrees with the scheduler")
        k = keep_count(n, budget.ratio)
        if k == n:
            result.append(encoded)
        elif middle is not None:
            if len(middle) != n:
                raise ValueError("unexpected transition layer length")
            result.append(encoded.index_select(0, transition_indices(middle, k)))
        else:
            result.append(compress(encoded, k, budget.selector, budget.prior)[0])
    return tuple(result)


def install(processor, thinker, budget):
    if budget.policy or budget.trace or budget.collect_features:
        raise ValueError("vLLM-Omni requires a fixed budget without SRT tracing")
    previous = getattr(processor, "_pulsespec_namespace", None)
    if previous is not None:
        if previous != budget.namespace:
            raise ValueError("restart all vLLM-Omni workers to change budgets")
        return
    original_apply = processor.apply
    original_count = thinker._compute_audio_token_count
    original_encode = thinker._process_audio_input

    @wraps(original_apply)
    def apply(self, inputs, timing_ctx):
        # Qwen2.5-Omni's cache path calls inputs.get_mm_hashes directly.
        # The base processor delegates to it too. Wrap that one boundary on
        # a request-local copy so neither path bypasses or doubles the salt.
        scoped = replace(inputs)
        original = inputs.get_mm_hashes

        @wraps(original)
        def hashes(*args, **kwargs):
            return salt_hashes(original(*args, **kwargs), budget)

        scoped.get_mm_hashes = hashes
        return shorten(original_apply(self, scoped, timing_ctx), budget)

    @wraps(original_count)
    def count(self, audio_feature_length):
        return keep_count(original_count(self, audio_feature_length), budget.ratio)

    @wraps(original_encode)
    def encode(self, audio_input):
        return reduce_audio(self.audio_tower, audio_input, budget)

    processor.apply = apply
    thinker._compute_audio_token_count = count
    thinker._process_audio_input = encode
    processor._pulsespec_namespace = budget.namespace


def register():
    config = os.environ.get(CONFIG)
    if not config:
        return
    for package in ("vllm", "vllm-omni"):
        if version(package).split("+")[0] != _RELEASE:
            raise ValueError(f"expected {package}=={_RELEASE}")
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
        Qwen3OmniMoeThinkerMultiModalProcessor,
    )

    install(
        Qwen3OmniMoeThinkerMultiModalProcessor,
        Qwen3OmniMoeThinkerForConditionalGeneration,
        AudioBudget(**json.loads(config)),
    )
