"""Dense PyTorch inference for the released BF16 Ora DFlash2 proposal model.

Single request, unpadded short contexts only. All target outputs must still
be verified. Positions here count kept rows, independently of target MRoPE.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ACTION_START = 248077
ACTION_END = 252173
THINK = 248068
END = 248046
TAPS = (1, 5, 9, 13, 17, 21, 25, 29)


class DFlash2:
    def __init__(self, root, embedding, head):
        root = Path(root)
        cfg = json.loads((root / "config.json").read_text())
        if (
            cfg.get("ora_precision") != "bf16"
            or tuple(cfg["dflash_config"]["target_layer_ids"]) != TAPS
        ):
            raise ValueError("use the released Ora BF16 drafter")
        self.device = embedding.device
        self.embedding = embedding
        self.weights = load_file(root / "model.safetensors", device=str(self.device))
        self.vocab = load_file(root / "draft_vocab.safetensors", device=str(self.device))[
            "ids"
        ].long()
        if (
            self.vocab.numel() != 16384
            or ((self.vocab >= ACTION_START) & (self.vocab < ACTION_END)).any()
        ):
            raise ValueError("unexpected proposal vocabulary")
        self.text_head = head.index_select(0, self.vocab)
        self.action_head = head[ACTION_START:ACTION_END]
        self.freq = 1.0 / (1e7 ** (torch.arange(0, 128, 2, device=self.device).float() / 128))
        self.eps = cfg["rms_norm_eps"]
        self.cache = []
        self.rows = 0
        self.limit = cfg["sliding_window"]
        self.block = cfg["dflash_config"]["block_size"]
        self.layers = cfg["layer_types"]
        if self.block != 16 or len(self.layers) != 6 or self.limit != 4096:
            raise ValueError("unexpected block or attention layout")
        for i in range(len(self.layers)):
            for kind, names, key in [
                ("self_attn", ("k", "v"), "kv"),
                ("mlp", ("gate", "up"), "gate_up"),
            ]:
                base = f"layers.{i}.{kind}."
                self.weights[base + key + "_proj.weight"] = torch.cat(
                    [self.weights.pop(base + name + "_proj.weight") for name in names]
                )
        self.hidden = None

    def _norm(self, x, name):
        return F.rms_norm(x, (x.size(-1),), self.weights[name + ".weight"], self.eps)

    def _rope(self, n):
        positions = torch.arange(self.rows, self.rows + n, device=self.device).float()
        theta = (positions[:, None] * self.freq[None, :]).repeat(1, 2)[:, None, :]
        return theta.cos().to(self.embedding.dtype), theta.sin().to(self.embedding.dtype)

    def _rotate(self, x, name, rope):
        x = self._norm(x, name)
        a, b = x.chunk(2, -1)
        return x * rope[0] + torch.cat((-b, a), dim=-1) * rope[1]

    def _linear(self, x, name):
        return F.linear(x, self.weights[name + ".weight"])

    def _kv(self, x, prefix, rope):
        k, v = self._linear(x, prefix + "kv_proj").view(len(x), 2, 8, 128).unbind(1)
        return self._rotate(k, prefix + "k_norm", rope).transpose(0, 1), v.transpose(0, 1)

    def reset(self):
        self.rows = 0
        self.cache.clear()
        self.hidden = None

    def ingest(self, features):
        if features.ndim != 3 or features.shape[1:] != (8, 4096) or not len(features):
            raise ValueError("expect [rows,8,4096] post-layer features")
        if self.rows + len(features) + self.block > self.limit:
            raise ValueError("short-context adapter limit reached")
        x = self._norm(self._linear(features.flatten(1), "fc"), "hidden_norm")
        rope = self._rope(len(x))
        for i in range(6):
            kv = self._kv(x, f"layers.{i}.self_attn.", rope)
            if self.rows:
                self.cache[i] = tuple(
                    torch.cat((old, new), dim=1) for old, new in zip(self.cache[i], kv, strict=True)
                )
            else:
                self.cache.append(kv)
        self.rows += len(x)

    def _conv(self, x, taps, prefix, index):
        # Two causal taps. Base weights vary per channel, corrections per group of 16.
        coef = (
            self.weights[prefix + "base_kernel"][index].float()
            + taps[:, index].repeat_interleave(16, -1).float()
        )
        delayed = F.pad(x[:-1].float(), (0, 0, 1, 0))
        return (coef[:, 0] * x.float() + coef[:, 1] * delayed).to(x.dtype)

    def _attend(self, x, prefix, rope, i, visible):
        q = self._linear(x, prefix + "q_proj").view(16, 32, 128)
        q = self._rotate(q, prefix + "q_norm", rope)
        k, v = (
            torch.cat((a, b), dim=1)
            for a, b in zip(self.cache[i], self._kv(x, prefix, rope), strict=True)
        )
        # Fold 4 query heads per KV head to avoid expanding the context.
        q = q.view(16, 8, 4, 128).permute(1, 2, 0, 3).reshape(8, 64, 128)
        scores = torch.bmm(q.float(), k.float().transpose(1, 2)).view(8, 4, 16, -1) * (128**-0.5)
        if self.layers[i] == "sliding_attention":
            scores = scores.masked_fill(~visible, -torch.inf)
        mix = scores.flatten(1, 2).softmax(-1).to(v.dtype) @ v
        return self._linear(
            mix.view(8, 4, 16, 128).permute(2, 0, 1, 3).reshape(16, -1), prefix + "o_proj"
        )

    def scores(self, anchor, *, action=False):
        if not self.rows:
            raise ValueError("ingest before proposing")
        x = torch.cat(
            [
                self.embedding.index_select(0, anchor.reshape(1)),
                self.weights["mask_embedding"].reshape(1, -1).expand(15, -1),
            ]
        )
        rope = self._rope(self.block)
        visible = (
            torch.arange(self.rows + 16, device=x.device)[None, :]
            <= self.rows + torch.arange(16, device=x.device)[:, None]
        )
        for i in range(6):
            p = f"layers.{i}."
            for sub, norm in [
                ("attention", "input_layernorm"),
                ("mlp", "post_attention_layernorm"),
            ]:
                h = self._norm(x, p + norm)
                prefix = p + sub + "_conv."
                taps = self._linear(h, prefix + "kernel_projection").view(16, 2, 2, 256)
                h = self._conv(h, taps, prefix, 0)
                if sub == "attention":
                    value = self._attend(h, p + "self_attn.", rope, i, visible)
                else:
                    gate, up = self._linear(h, p + "mlp.gate_up_proj").chunk(2, -1)
                    value = self._linear(F.silu(gate) * up, p + "mlp.down_proj")
                x = x + self._conv(value, taps, prefix, 1)
        self.hidden = self._norm(x, "norm")[1:]
        return F.linear(self.hidden, self.action_head if action else self.text_head)

    def propose(self, anchor, n, *, action=False):
        if not 1 <= n < self.block:
            raise ValueError("proposal length outside block")
        logits = self.scores(anchor, action=action)
        values, ids = logits[:n].float().topk(16, dim=-1)
        ids = ids + ACTION_START if action else self.vocab[ids]
        # Selector follows a greedy path through per-slot top-16 candidates.
        proj = self._linear(self.hidden, "candidate_selector.hidden_projection").float()
        left = self.weights["candidate_selector.predecessor_codebook.weight"]
        right = self.weights["candidate_selector.successor_codebook.weight"]
        prev = anchor.reshape(1)
        out = []
        for i in range(n):
            gate = left.index_select(0, prev).float()[0] * proj[i]
            scores = values[i] + right.index_select(0, ids[i]).float() @ gate
            prev = ids[i].gather(0, scores.argmax().reshape(1))
            out.append(prev)
        return torch.cat(out)


class FeatureTap:
    """Capture target block outputs for exactly the requested decoder layers."""

    def __init__(self, decoder):
        self.decoder = decoder
        self.values = {}
        self.handles = []

    def __enter__(self):
        for i in TAPS:

            def save(module, args, out, i=i):
                self.values[i] = out[0]

            self.handles.append(self.decoder.layers[i].register_forward_hook(save))
        return self

    def take(self, n=None):
        rows = torch.stack([self.values[i][:n] for i in TAPS], dim=1)
        self.values.clear()
        return rows

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.values.clear()
