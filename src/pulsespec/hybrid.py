"""Experimental Qwen3.5 text-decoder adapter for Transformers 5.11.0.

One private decoder, one initialized DynamicCache, batch one. Verification
borrows recurrent state read-only. Commit consumes the *input* prefix, not
a count of sampled tokens. A replacement has to be processed separately.
"""

from contextlib import ExitStack, contextmanager
from copy import copy
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, l2norm

from .gdn import Block, reference, replay_


def _check(cache):
    if type(cache) is not DynamicCache or not cache.layers or cache.offloading:
        raise ValueError("use a non-offloaded DynamicCache after prefill")
    if set(map(type, cache.layers)) != {DynamicLayer, LinearAttentionLayer}:
        raise ValueError("requires alternating GDN and full dynamic attention")
    for layer in cache.layers:
        if type(layer) is DynamicLayer:
            if not layer.is_initialized or layer.keys.size(0) != 1 or not layer.get_seq_length():
                raise ValueError("need one unpadded prefilled sequence")
        elif not layer.is_recurrent_states_initialized or not layer.has_previous_state:
            raise ValueError("missing recurrent prefill")


def prepare_cache_(cache):
    """Promote future recurrence to FP32 and store [V,K] contiguously, once.

    Does not recover precision lost during prefill. The exposed HF view remains
    [B,H,K,V]. Use the same preparation for the serial control.
    """
    _check(cache)
    for layer in cache.layers:
        if type(layer) is LinearAttentionLayer:
            s = layer.recurrent_states.transpose(-2, -1)
            layer.recurrent_states = s.float().contiguous().transpose(-2, -1)
    return cache


def _layout(x):
    return x.transpose(1, 2).contiguous()


def _block(query, key, value, g, beta):
    return Block(
        _layout(l2norm(query, dim=-1, eps=1e-6)).float() * query.shape[-1] ** -0.5,
        _layout(l2norm(key, dim=-1, eps=1e-6)),
        _layout(value),
        _layout(g.float().exp()),
        _layout(beta),
    )


def _advance(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
):
    from .triton_gdn import Verifier

    if (
        initial_state is None
        or not output_final_state
        or not use_qk_l2norm_in_kernel
        or cu_seqlens is not None
    ):
        raise ValueError("use triton_decode only on a prepared cache after prefill")
    state = initial_state.transpose(-2, -1)
    data = _block(query, key, value, g, beta)
    y = Verifier(state, data).advance_()
    return _layout(y).to(query.dtype), initial_state


def _prefill(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
):
    if initial_state is not None or not output_final_state or cu_seqlens is not None:
        raise ValueError("use a new, unpadded single-sequence prefill")
    b, t, h, k = key.shape
    if b != 1 or not 1 <= t <= 4096:
        raise ValueError("expected one short prefill")
    state = torch.zeros(b, h, value.shape[-1], k, dtype=torch.float32, device=query.device)
    return _advance(
        query, key, value, g, beta, state.transpose(-2, -1), True, use_qk_l2norm_in_kernel
    )


@contextmanager
def scan_prefill(decoder):
    """Experimental alternative to the eager Torch chunk rule. Recheck parity."""
    if not torch.is_inference_mode_enabled() or decoder.training:
        raise RuntimeError("requires eval() and inference_mode()")
    with ExitStack() as stack:
        for layer in decoder.layers:
            if hasattr(layer, "linear_attn"):
                stack.enter_context(
                    patch.object(layer.linear_attn, "chunk_gated_delta_rule", _prefill)
                )
        yield


@contextmanager
def triton_decode(decoder):
    """Same GDN kernel for ordinary single-step or block continuation.

    Excludes initial prefill. Trial temporarily overrides the block hook for
    speculative work, then restores it. Only use with a private decoder.
    """
    if not torch.is_inference_mode_enabled() or decoder.training:
        raise RuntimeError("requires eval() and inference_mode()")
    with ExitStack() as stack:
        for layer in decoder.layers:
            if hasattr(layer, "linear_attn"):
                for key in ["recurrent_gated_delta_rule", "chunk_gated_delta_rule"]:
                    stack.enter_context(patch.object(layer.linear_attn, key, _advance))
        yield


class Trial:
    """An isolated multi-token continuation, committed once or simply discarded.

    The caller owns exclusive access to both decoder and cache through commit.
    No overlapping or distributed generation, no padding, and no sliding windows.
    """

    def __init__(self, decoder, cache, *, mode="replay"):
        _check(cache)
        if (
            type(decoder) is not Qwen3_5TextModel
            or decoder.training
            or len(cache.layers) != len(decoder.layers)
        ):
            raise ValueError("expected an eval-mode Qwen3_5TextModel and its own cache")
        if mode not in ("portable", "replay", "journal", "snapshots"):
            raise ValueError("unknown verifier")
        self.decoder = decoder
        self.cache = cache
        self.mode = mode
        self.start = cache.get_seq_length()
        self.blocks = {}
        self.conv = {}
        self.pending = False
        self.branch = None

    def _record(
        self,
        i,
        query,
        key,
        value,
        g,
        beta,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
    ):
        if not (use_qk_l2norm_in_kernel and output_final_state and cu_seqlens is None):
            raise ValueError("unexpected attention arguments")

        data = _block(query, key, value, g, beta)
        s = initial_state.transpose(-2, -1)
        if s.dtype != torch.float32 or not s.is_contiguous():
            raise ValueError("call prepare_cache_ once after prefill")
        if self.mode == "portable":
            y, _ = reference(s, data, self.lengths)
            self.blocks[i] = (s, data)
        else:
            from .triton_gdn import Verifier

            self.blocks[i] = Verifier(s, data, mode=self.mode)
            y = self.blocks[i].verify()
        # The branch intercepts recurrent writes. Return no speculative final state.
        return _layout(y).to(query.dtype), None

    def _capture_conv(self, i):
        def hook(module, args, out):
            self.conv[i] = out.transpose(1, 2)

        return hook

    def verify(self, ids, *, position_ids=None):
        from functools import partial

        if not torch.is_inference_mode_enabled():
            raise RuntimeError("use torch.inference_mode()")
        if hasattr(self, "size"):
            raise RuntimeError("single-use trial")
        if ids.ndim != 2 or ids.size(0) != 1 or ids.size(1) < 2:
            raise ValueError("expected [1,T] token IDs with T >= 2")
        self.size = ids.size(1)
        self.lengths = torch.zeros(1, device=ids.device, dtype=torch.int32)
        self.branch = copy(self.cache)
        self.branch.layers = [copy(layer) for layer in self.cache.layers]
        # DynamicLayer appends by torch.cat, so old K/V tensors can be shared.
        # LinearAttentionLayer normally copies into its recurrent tensor in-place.
        self.branch.update_recurrent_state = lambda *args, **kwargs: None
        with ExitStack() as stack:
            for i, layer in enumerate(self.branch.layers):
                if type(layer) is not LinearAttentionLayer:
                    continue
                layer.conv_states = layer.conv_states.clone()
                mixer = self.decoder.layers[i].linear_attn
                stack.enter_context(
                    patch.object(mixer, "chunk_gated_delta_rule", partial(self._record, i))
                )
                stack.enter_context(mixer.in_proj_qkv.register_forward_hook(self._capture_conv(i)))
            result = self.decoder(
                input_ids=ids,
                position_ids=position_ids,
                past_key_values=self.branch,
                use_cache=True,
            )
        expected = {
            i for i, layer in enumerate(self.cache.layers) if type(layer) is LinearAttentionLayer
        }
        if set(self.blocks) != expected or set(self.conv) != expected:
            raise RuntimeError("not all hybrid layers were intercepted")
        self.pending = True
        return result.last_hidden_state

    def commit_(self, n):
        if not self.pending or self.cache.get_seq_length() != self.start:
            raise RuntimeError("no valid pending block")
        if type(n) is not int or not 0 <= n <= self.size:
            raise ValueError("invalid accepted input count")
        self.pending = False
        if n > 0:
            self.lengths.fill_(n)
            for i, layer in enumerate(self.cache.layers):
                if type(layer) is DynamicLayer:
                    new = self.branch.layers[i]
                    new.crop(self.start + n)
                    layer.keys, layer.values = new.keys, new.values
                else:
                    layer.update_conv_state(self.conv[i][..., :n])
                    if self.mode == "portable":
                        replay_(*self.blocks[i], self.lengths)
                    else:
                        self.blocks[i]._commit_validated(self.lengths)
        self.blocks.clear()
        self.conv.clear()
        self.branch = None
        return self.cache


def greedy_round(decoder, head, cache, first, proposals, *, mode="replay", eos=None):
    """Verify one chain and commit only the matching inputs, batch one.

    first: [1,1] target token already chosen from prefill or a previous round.
    proposals: [1,T] guesses *after* first. head maps all hidden states to
    next-token logits. Returns (committed_inputs, next_unconsumed_target).
    EOS is consumed once and leaves no pending token. Equality here is with
    block logits. Reduced precision can change these relative to a serial run.
    """
    if (
        first.shape != (1, 1)
        or proposals.ndim != 2
        or proposals.size(0) != 1
        or not proposals.size(1)
    ):
        raise ValueError("need first [1,1] and proposals [1,T] with T >= 1")
    if eos is not None and (type(eos) is not int or eos < 0):
        raise ValueError("expected an unsigned EOS id")
    ids = torch.cat((first, proposals), dim=1)
    trial = Trial(decoder, cache, mode=mode)
    logits = head(trial.verify(ids))
    if logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("need logits [1,T+1,vocab]")
    predicted = logits.argmax(-1)
    matches = predicted[:, :-1].eq(proposals)
    if eos is not None:
        matches &= ids[:, :-1].ne(eos)
    n = 1 + int(matches.int().cumprod(1).sum())
    trial.commit_(n)
    next_id = None if eos is not None and ids[0, n - 1].item() == eos else predicted[:, n - 1 : n]
    return ids[:, :n], next_id
