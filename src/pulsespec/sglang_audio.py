"""Opt-in Qwen3-Omni hooks for SGLang 1.0.1. No imports from the engine at import time."""

import hashlib
import json
import os
import time
from copy import copy
from functools import lru_cache
from pathlib import Path

from .audio_budget import (
    SERVING_METHODS,
    BanditPolicy,
    budget_features,
    compress,
    keep_count,
    load_policy,
    load_prior,
    transition_indices,
)

CONFIG = "PULSESPEC_AUDIO_CONFIG"
SPAN = "pulsespec_audio_span"


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None


class AudioBudget:
    """One immutable choice of selector/weights per server process, including TP ranks."""

    def __init__(
        self, method="full", ratio=None, prior=None, policy=None, trace=None, collect_features=False
    ):
        self.method = method
        self.trace = trace
        self.collect_features = collect_features
        self.ratio = ratio
        if collect_features and not trace:
            raise ValueError("collect_features requires a trace file")
        if method == "adaptive":
            if ratio is not None or not policy:
                raise ValueError("adaptive requires a policy and no fixed ratio")
            self.policy = load_policy(policy)
            self.selector = self.policy.method
        else:
            if policy:
                raise ValueError("policy requires adaptive mode")
            self.policy = None
            self.selector = method
            if method == "full":
                if ratio not in (None, 1):
                    raise ValueError("full requires ratio 1")
                self.ratio = 1.0
            elif method in SERVING_METHODS:
                keep_count(1, ratio)
            else:
                raise ValueError("unknown audio selector")
        if (self.selector == "triage") != bool(prior):
            raise ValueError("supply a Qwen3-Omni prior only for the triage selector")
        self.prior = load_prior(prior) if prior else None
        if self.prior is not None and self.prior.numel() != 2049:
            raise ValueError("expected Qwen3-Omni-30B prior [2049]")
        self._on_device = {}
        # Deterministic, question-independent selection. Include weights and rule
        # version, never paths, request IDs, user-provided hashes or timing data.
        payload = [
            "pulsespec-v1",
            method,
            self.selector,
            self.ratio,
            _digest(prior),
            _digest(policy),
        ]
        self.namespace = hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def prepare(self, output, rid):
        """Shorten the prompt *before* validation, prefix lookup and KV allocation."""
        import torch

        if not any(item.is_audio() for item in output.mm_items):
            return output
        start = time.perf_counter()
        if len(output.mm_items) != 1:
            raise ValueError("PulseSpec expects one audio clip and text only")
        item = output.mm_items[0]
        if (
            item.precomputed_embeddings is not None
            or not isinstance(item.feature, torch.Tensor)
            or item.feature.ndim != 3
            or item.feature.shape[:2] != (1, 128)
            or len(item.offsets or []) != 1
            or SPAN in item.model_specific_data
        ):
            raise ValueError("expected one raw Qwen3-Omni log-Mel tensor, CPU transport")
        mask = item.feature_attention_mask
        if mask.shape != (1, item.feature.shape[-1]):
            raise ValueError("inconsistent audio mask")
        frames = int(mask.bool().sum())
        # SGLang _get_feat_extract_output_lengths: each 100-frame block and
        # the final partial block are independently downsampled by three strides.
        n = (frames // 100) * 13 + (frames % 100 + 7) // 8
        lo, hi = item.offsets[0]
        ids = output.input_ids
        if (
            n == 0
            or not 0 <= lo <= hi < len(ids)
            or hi - lo + 1 != n
            or ids[lo : hi + 1] != [output.audio_token_id] * n
        ):
            raise ValueError("audio placeholder count disagrees with unpadded encoder length")
        features = None
        if self.policy or self.collect_features:
            features = budget_features(item.feature[0, :, mask[0].bool()])
        probabilities = None
        if isinstance(self.policy, BanditPolicy):
            ratio, probabilities = self.policy.decide(features)
        else:
            ratio = self.policy(features) if self.policy else self.ratio
        k = keep_count(n, ratio)
        result = output
        if k != n:
            result = self._shorten(output, lo, n, k)
        if self.trace:
            record = {
                "rid": rid,
                "method": self.method,
                "selector": self.selector,
                "ratio": ratio,
                "source_tokens": n,
                "kept_tokens": k,
                "features": features,
                "namespace": self.namespace,
                "policy_format": self.policy.format if self.policy else None,
                "action_probabilities": probabilities,
                "confidence_threshold": self.policy.threshold if probabilities else None,
                "budget_ms": (time.perf_counter() - start) * 1000,
            }
            with open(self.trace, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, allow_nan=False) + "\n")
        return result

    def _shorten(self, output, lo, n, k):
        import torch

        positions, delta = output.mrope_positions, output.mrope_position_delta
        size = len(output.input_ids)
        if positions is None or delta is None or positions.shape != (3, size):
            raise ValueError("expected unbatched Qwen3-Omni mRoPE")
        expected = torch.arange(size, device=positions.device, dtype=positions.dtype)
        if not torch.equal(positions, expected.expand_as(positions)) or torch.count_nonzero(delta):
            raise ValueError("nonlinear or shifted positions require a separate position policy")
        if output.token_type_ids is not None:
            raise ValueError("token_type_ids not supported in audio-only mode")
        result = copy(output)
        item = copy(output.mm_items[0])
        item.offsets = [(lo, lo + k - 1)]
        item.model_specific_data = {
            **item.model_specific_data,
            SPAN: [n, k, self.namespace],
        }
        # The processor might already have computed the complete media identity.
        # Recompute from the original features plus the budget metadata. SGLang
        # then applies its normal processor namespace and derives fresh sentinels.
        item.clear_identity()
        item.set_pad_value()
        result.mm_items = [item]
        result.input_ids = output.input_ids[: lo + k] + output.input_ids[lo + n :]
        result.padded_input_ids = result.build_padded_input_ids(result.input_ids, [item])
        # Audio-only prompts use consecutive positions in all three lanes. This
        # is a compact clock, not a reconstruction of selected wall-clock times.
        result.mrope_positions = positions[:, : len(result.input_ids)].contiguous()
        result.mrope_position_delta = torch.zeros_like(delta)
        return result

    def reduce(self, items, encoded, intermediate=None):
        import torch

        if not any(SPAN in x.model_specific_data for x in items):
            return encoded
        lengths, kept = [], []
        for item in items:
            lo, hi = item.offsets[0]
            default = (hi - lo + 1, hi - lo + 1, self.namespace)
            n, k, namespace = item.model_specific_data.get(SPAN, default)
            if namespace != self.namespace or hi - lo + 1 != k or not 0 < k <= n:
                raise ValueError("audio budget mismatch between tokenizer and worker")
            lengths.append(n)
            kept.append(k)
        if encoded.ndim != 2 or encoded.size(0) != sum(lengths):
            raise ValueError(
                f"expected {sum(lengths)} audio rows from encoder, got shape {tuple(encoded.shape)}"
            )
        if self.selector == "tetris":
            if intermediate is None or intermediate.ndim != 2 or len(intermediate) != len(encoded):
                raise ValueError("expected matching intermediate encoder states")
            return torch.cat(
                [
                    x.index_select(0, transition_indices(states, k))
                    for x, states, k in zip(
                        encoded.split(lengths), intermediate.split(lengths), kept, strict=True
                    )
                ]
            )
        prior = None
        if self.prior is not None:
            if encoded.device not in self._on_device:
                self._on_device[encoded.device] = self.prior.to(encoded.device)
            prior = self._on_device[encoded.device]
        # Never rank tokens across requests. Some clips may keep their full length.
        selected = [
            compress(x, k, self.selector, prior)[0]
            for x, k in zip(encoded.split(lengths), kept, strict=True)
        ]
        return torch.cat(selected) if len(selected) > 1 else selected[0]


@lru_cache(maxsize=1)
def runtime():
    return AudioBudget(**json.loads(os.environ[CONFIG]))


def prepare_request(output, rid, model_type):
    if model_type != "qwen3_omni_moe":
        raise ValueError("PulseSpec requires Qwen3-Omni")
    return runtime().prepare(output, rid)


def _packed_states(states):
    # SRT VisionAttention retains the singleton batch axis, while the
    # Transformers encoder returns a two-dimensional packed sequence.
    if states.ndim == 3 and states.size(0) == 1:
        states = states.squeeze(0)
    if states.ndim != 2:
        raise ValueError(f"expected one packed sequence, got shape {tuple(states.shape)}")
    return states


def encode_clip(tower, packed, lengths, *, capture_middle):
    """Run a single packed clip and optionally collect a transient mid-encoder tap."""
    import torch

    def project():
        output = tower(packed, feature_lens=lengths)
        states = output if isinstance(output, torch.Tensor) else output.last_hidden_state
        return _packed_states(states)

    if not capture_middle:
        return project(), None
    layers = getattr(tower, "layers", None)
    if not layers:
        raise ValueError("tetris requires an audio encoder exposing its layers")
    captured = []

    def capture(module, inputs, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    with layers[(len(layers) - 1) // 2].register_forward_hook(capture):
        encoded = project()
    if len(captured) != 1:
        raise ValueError("expected one middle encoder layer call")
    return encoded, _packed_states(captured[0])


def encode_audio(tower, items):
    """Preserve each clip's original mask even when the time dimensions differ."""
    import torch

    device = next(tower.parameters()).device
    # Keep one encoder shape per clip. Batch-dependent BF16 rounding can
    # change the winning tokens on a later cache miss, mixing incompatible
    # slices of the same clip during chunked prefill. Apply this control to
    # every instrumented arm. SGLang still batches the subsequent LLM prefill.
    budget = runtime()
    results = []
    for item in items:
        mask = item.feature_attention_mask.to(device=device, dtype=torch.bool)
        x = item.feature.to(device=device, dtype=tower.dtype)
        packed = x.transpose(1, 2)[mask].T
        with torch.autograd.profiler.record_function("pulsespec.audio_encoder"):
            encoded, intermediate = encode_clip(
                tower,
                packed,
                mask.long().sum(1),
                capture_middle=budget.selector == "tetris" and SPAN in item.model_specific_data,
            )
        with torch.autograd.profiler.record_function("pulsespec.audio_select"):
            results.append(budget.reduce([item], encoded, intermediate))
    return torch.cat(results) if len(results) > 1 else results[0]
