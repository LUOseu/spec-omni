"""Portable, differentiable reference for gated delta-rule prefix transactions.

S: [batch, head, value, key]. q/k/v: [batch, head, step, channel].
alpha is multiplicative decay (not log decay). q includes any desired scale.
No implicit normalization or convolution. A corrected token is a new input.
"""

from typing import NamedTuple

import torch


class Block(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor


def validate(state, block, lengths=None):
    if state.ndim != 4 or state.dtype != torch.float32 or min(state.shape) < 1:
        raise ValueError("state must be nonempty FP32 [B,H,V,K]")
    batch, heads, values, keys = state.shape
    if block.q.ndim != 4 or block.q.shape[2] == 0:
        raise ValueError("expected at least one query step")
    prefix = (batch, heads, block.q.shape[2])
    shapes = [(*prefix, keys), (*prefix, keys), (*prefix, values), prefix, prefix]
    for x, shape in zip(block, shapes, strict=True):
        if x.shape != shape or x.device != state.device or not x.is_floating_point():
            raise ValueError(f"expected floating {shape} on {state.device}")
    if lengths is not None:
        if (
            lengths.shape != (batch,)
            or lengths.dtype not in (torch.int32, torch.int64)
            or lengths.device != state.device
        ):
            raise ValueError("expected one integer prefix length per row on the same device")
        if ((lengths < 0) | (lengths > prefix[-1])).any().item():
            raise ValueError("prefix length outside block")


def reference(state, block, lengths):
    """Emit every verification output and return state at each accepted prefix.

    Out-of-place oracle. Keeps a separate committed tensor for clarity.
    """
    validate(state, block, lengths)
    q, k, v, alpha, beta = (x.float() for x in block)
    committed = state
    outputs = []
    for t in range(q.shape[2]):
        key = k[:, :, t, :, None]
        decayed = state * alpha[:, :, t, None, None]
        residual = v[:, :, t, :, None] - decayed @ key
        state = decayed + (beta[:, :, t, None, None] * residual) @ key.transpose(-2, -1)
        outputs.append((state @ q[:, :, t, :, None]).squeeze(-1))
        committed = torch.where((lengths > t)[:, None, None, None], state, committed)
    return torch.stack(outputs, dim=2), committed


def replay_(state, block, lengths):
    """Portable prefix-only replay. Call after verification, once, on inference state."""
    validate(state, block, lengths)
    for t in range(block.q.shape[2]):
        key = block.k[:, :, t, None, :].float()
        decayed = state * block.alpha[:, :, t, None, None].float()
        error = block.v[:, :, t, :, None].float() - (key * decayed).sum(-1, keepdim=True)
        update = decayed + (error * block.beta[:, :, t, None, None].float()) * key
        state.copy_(torch.where((lengths > t)[:, None, None, None], update, state))
    return state
