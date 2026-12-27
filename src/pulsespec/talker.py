"""Experimental outer Talker graphs for qwen-tts 0.1.1 and Transformers 4.57.3."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import torch

from .rvq import Captured


def _project(layer, x, cos, sin):
    from qwen_tts.core.models.modeling_qwen3_tts import apply_multimodal_rotary_pos_emb

    a = layer.self_attn
    x = layer.input_layernorm(x)
    shape = (1, 1, -1, a.head_dim)
    q = a.q_norm(a.q_proj(x).view(shape)).transpose(1, 2)
    k = a.k_norm(a.k_proj(x).view(shape)).transpose(1, 2)
    v = a.v_proj(x).view(shape).transpose(1, 2)
    q, k = apply_multimodal_rotary_pos_emb(
        q, k, cos, sin, a.rope_scaling["mrope_section"], a.rope_scaling["interleaved"]
    )
    return q, k, v


def _finish(layer, x, y):
    hidden = x + layer.self_attn.o_proj(y.reshape(1, 1, -1).contiguous())
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


class _Segmented:
    """Leave attention and KV appends at their actual prefix length."""

    def __init__(self, model):
        self.model = model
        self.graphs = {}

    def call(self, key, fn, *args):
        if key not in self.graphs:
            self.graphs[key] = Captured(fn, *args)
        return self.graphs[key](*args)

    def step(self, x, pos, index, cache):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        cos, sin = self.model.rotary_emb(x, pos)
        layers = self.model.layers
        hidden = []
        q, k, v = self.call("start", lambda h, c, s: _project(layers[0], h, c, s), x, cos, sin)
        for i, layer in enumerate(layers):
            hidden.append(x)
            a = layer.self_attn
            k, v = cache.update(k, v, i, {"cos": cos, "sin": sin, "cache_position": index})
            y, _ = sdpa_attention_forward(a, q, k, v, None, dropout=0.0, scaling=a.scaling)
            # End this layer and form the next queries in one fixed-shape
            # graph. Only the dynamically sized attention stays outside.
            if i + 1 == len(layers):
                # Captured retains its callable. Closing over self here forms
                # runner -> graphs -> callable -> runner and can defer graph
                # destruction until cyclic GC runs inside a later capture.
                norm = self.model.norm
                x = self.call(
                    i, lambda h, z, layer=layer, norm=norm: norm(_finish(layer, h, z)), x, y
                )
            else:

                def bridge(h, z, c, s, layer=layer, following=layers[i + 1]):
                    nxt = _finish(layer, h, z)
                    return (nxt, *_project(following, nxt, c, s))

                x, q, k, v = self.call(i, bridge, x, y, cos, sin)
        return (*hidden, x)


class _Static:
    """Ablation only. A fixed masked attention shape can change model outputs."""

    def __init__(self, model, forward, capacity):
        from transformers.cache_utils import StaticCache

        self.model = model
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.forward = forward
        self.capacity = capacity
        self.graph = None
        self.active = None

    @staticmethod
    def compute(forward, capacity, cache, x, pos, index):
        mask = (torch.arange(capacity, device=x.device) <= index[0]).view(1, 1, 1, -1)
        result = forward(
            inputs_embeds=x,
            position_ids=pos,
            cache_position=index,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
            output_attentions=False,
            return_dict=True,
        )
        return result.hidden_states

    def step(self, x, pos, index, cache):
        length = cache.get_seq_length()
        if length >= self.capacity:
            raise ValueError("static capacity exhausted")
        if cache is not self.active:
            for i, layer in enumerate(cache.layers):
                self.cache.update(
                    layer.keys,
                    layer.values,
                    i,
                    {"cache_position": torch.arange(length, device=x.device)},
                )
            self.active = cache
        if self.graph is None:
            compute = partial(self.compute, self.forward, self.capacity, self.cache)
            self.graph = Captured(compute, x, pos, index)
        out = self.graph(x, pos, index)
        for live, fixed in zip(cache.layers, self.cache.layers, strict=True):
            live.keys = fixed.keys[..., : length + 1, :]
            live.values = fixed.values[..., : length + 1, :]
        return out


@contextmanager
def talker_graph(talker, *, mode="segmented", capacity=256):
    """Scoped, private SDPA decoder, single unpadded CustomVoice request at a time.

    Segmented mode retains the real key length. Static mode is a numerical
    negative control. Never share the mutable model/cache across requests.
    """
    import transformers
    from transformers.cache_utils import DynamicCache
    from transformers.modeling_outputs import BaseModelOutputWithPast

    model = talker.model
    if transformers.__version__ != "4.57.3" or model.config._attn_implementation != "sdpa":
        raise ValueError("use transformers 4.57.3 with SDPA")
    if (
        mode not in ("segmented", "static")
        or model.training
        or not torch.is_inference_mode_enabled()
    ):
        raise ValueError("requires segmented or static mode, eval and inference_mode")
    if model.config.sliding_window is not None:
        raise ValueError("sliding windows are unsupported")
    original = model.forward
    runner = _Segmented(model) if mode == "segmented" else _Static(model, original, capacity)
    stats = {"steps": 0}

    def forward(*args, **kw):
        x = kw.get("inputs_embeds")
        if x is None or x.size(1) != 1:
            if mode == "static":
                runner.active = None
            return original(*args, **kw)
        cache = kw.get("past_key_values")
        mask = kw.get("attention_mask")
        index = kw.get("cache_position")
        pos = kw.get("position_ids")
        if (
            args
            or x.size(0) != 1
            or not x.is_cuda
            or type(cache) is not DynamicCache
            or not kw.get("use_cache")
            or kw.get("output_attentions")
            or pos is None
            or index is None
            or index.numel() != 1
            or int(index[0]) != cache.get_seq_length()
            or (mask is not None and (mask.ndim != 2 or not (mask == 1).all().item()))
        ):
            raise ValueError("expected cached unpadded single-sequence Talker decode")
        out = runner.step(x, pos, index, cache)
        stats["steps"] += 1
        return BaseModelOutputWithPast(
            last_hidden_state=out[-1],
            past_key_values=cache,
            hidden_states=out if kw.get("output_hidden_states") else None,
        )

    with patch.object(model, "forward", forward):
        yield stats


@contextmanager
def accelerate(engine, *, segmented=True, sample=True, max_graphs=4, verify_width=None):
    """Scoped CustomVoice optimization. Single-request, inference-only, strict.

    Enter after calling eval(). Capture is lazy. Reuse this context for multiple
    sequential utterances. No environment changes or global registrations.
    """
    from contextlib import nullcontext

    from .rvq import checked_heads, residual_graph

    if verify_width is not None and sample is not False:
        raise ValueError("the checked verification path requires sample=False")

    model = engine.model
    if model.tts_model_type != "custom_voice":
        raise ValueError("the combined adapter targets CustomVoice checkpoints")
    talker = model.talker
    residual = (
        checked_heads(talker, verify_width)
        if verify_width is not None
        else residual_graph(talker, sample=sample, max_graphs=max_graphs, strict=True)
    )
    with (
        torch.inference_mode(),
        residual as inner,
        talker_graph(talker) if segmented else nullcontext({}) as outer,
    ):
        yield {"residual": inner, "outer": outer}
