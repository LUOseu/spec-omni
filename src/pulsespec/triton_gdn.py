"""Inference-only GDN verifier. Each program owns a disjoint strip of state."""

import torch
import triton
import triton.language as tl

from .gdn import validate


@triton.jit
def _scan(
    S,
    Q,
    K,
    V,
    A,
    B,
    Y,
    Snap,
    Lengths,
    H: tl.constexpr,
    T: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    STORE: tl.constexpr,
    REPLAY: tl.constexpr,
    JOURNAL: tl.constexpr,
    ADVANCE: tl.constexpr = False,
):
    bh = tl.program_id(0)
    row = tl.program_id(1) * BV + tl.arange(0, BV)
    col = tl.arange(0, BK)
    cells = row[:, None] * DK + col[None, :]
    valid = (row[:, None] < DV) & (col[None, :] < DK)
    base = bh * DV * DK + cells
    s = tl.load(S + base, valid, other=0.0).to(tl.float32)
    stop = T
    if REPLAY:
        stop = tl.load(Lengths + bh // H)
    for t in range(0, stop):
        i = bh * T + t
        k = tl.load(K + i * DK + col, col < DK, other=0.0).to(tl.float32)
        s *= tl.load(A + i).to(tl.float32)
        if JOURNAL and REPLAY:
            delta = tl.load(Snap + i * DV + row, row < DV, other=0.0)
        else:
            v = tl.load(V + i * DV + row, row < DV, other=0.0).to(tl.float32)
            delta = (v - tl.sum(s * k[None, :], axis=1)) * tl.load(B + i).to(tl.float32)
            if JOURNAL:
                tl.store(Snap + i * DV + row, delta, row < DV)
        s += delta[:, None] * k[None, :]
        if not REPLAY:
            q = tl.load(Q + i * DK + col, col < DK, other=0.0).to(tl.float32)
            tl.store(Y + i * DV + row, tl.sum(s * q[None, :], axis=1), row < DV)
        if STORE:
            tl.store(Snap + i * DV * DK + cells, s, valid)
    if REPLAY or ADVANCE:
        tl.store(S + base, s, valid)


@triton.jit
def _select(S, Snap, Lengths, H: tl.constexpr, T: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(0)
    off = tl.program_id(1) * 256 + tl.arange(0, 256)
    n = tl.load(Lengths + bh // H)
    if n > 0:
        x = tl.load(Snap + (bh * T + n - 1) * N + off, off < N, other=0.0)
        tl.store(S + bh * N + off, x, off < N)


class Verifier:
    """Preallocated workspace. Verify once then commit once, same stream and inputs.

    Keep state and block immutable between calls. Output belongs to the workspace.
    A workspace cannot be shared across overlapping requests. No KV or conv rollback.
    """

    def __init__(self, state, block, *, mode="replay", allow_fusion=False):
        validate(state, block)
        if not state.is_cuda or any(
            not x.is_contiguous() or x.requires_grad for x in (state, *block)
        ):
            raise ValueError("use contiguous CUDA inference tensors")
        b, h, v, k = state.shape
        if k > 256:
            raise ValueError("key width exceeds 256")
        t = block.q.shape[2]
        if b * h * t * v * k >= 2**31:
            raise ValueError("block exceeds kernel indexing limit")
        self.state, self.block = state, block
        if mode not in ("snapshots", "replay", "journal"):
            raise ValueError("unknown commit strategy")
        # Different dataflow (especially a stored delta) can change which
        # operations the compiler contracts. Apply the same rule to both scans.
        self.allow_fusion = allow_fusion
        self.mode = mode
        self.output = torch.empty_like(block.v, dtype=torch.float32)
        self.snap = state.new_empty(
            {"snapshots": (b, h, t, v, k), "journal": (b, h, t, v), "replay": (0,)}[mode]
        )
        self.grid = (b * h, triton.cdiv(v, 16))
        self.shape = (h, t, v, k, 16, triton.next_power_of_2(k))
        self._pending = False

    def advance_(self):
        """Non-speculative scan. Emit outputs and write the final state once."""
        if self._pending:
            raise RuntimeError("pending speculative block")
        with torch.cuda.device(self.state.device):
            _scan[self.grid](
                self.state,
                *self.block,
                self.output,
                None,
                None,
                *self.shape,
                False,
                False,
                False,
                True,
                num_warps=4,
                enable_fp_fusion=self.allow_fusion,
            )
        return self.output

    def verify(self):
        if self._pending:
            raise RuntimeError("commit or discard the previous block first")
        with torch.cuda.device(self.state.device):
            _scan[self.grid](
                self.state,
                *self.block,
                self.output,
                self.snap,
                None,
                *self.shape,
                self.mode == "snapshots",
                False,
                self.mode == "journal",
                num_warps=4,
                enable_fp_fusion=self.allow_fusion,
            )
        self._pending = True
        return self.output

    def discard(self):
        self._pending = False

    def commit_(self, lengths):
        validate(self.state, self.block, lengths)
        if not lengths.is_contiguous():
            raise ValueError("lengths must be contiguous")
        self._commit_validated(lengths)

    def _commit_validated(self, lengths):
        # Internal capture path. Caller guarantees shape, stride and range on every replay.
        if not self._pending:
            raise RuntimeError("verify before commit")
        h, t, v, k, *_ = self.shape
        with torch.cuda.device(self.state.device):
            if self.mode == "snapshots":
                _select[(self.grid[0], triton.cdiv(v * k, 256))](
                    self.state, self.snap, lengths, h, t, v * k
                )
            else:
                _scan[self.grid](
                    self.state,
                    *self.block,
                    self.output,
                    self.snap,
                    lengths,
                    *self.shape,
                    False,
                    True,
                    self.mode == "journal",
                    num_warps=4,
                    enable_fp_fusion=self.allow_fusion,
                )
        self._pending = False
