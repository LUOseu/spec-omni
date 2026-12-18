"""Scoped diagnostic ablation for models containing exact nn.GELU layers."""

import math
from contextlib import contextmanager

import torch


class ErfGELU(torch.nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))


@contextmanager
def explicit_gelu(model):
    """Replace only exact GELU modules temporarily. Requires exclusive model use."""
    changes = []
    try:
        for parent in list(model.modules()):
            for name, layer in list(parent._modules.items()):
                if type(layer) is torch.nn.GELU and layer.approximate == "none":
                    changes.append((parent, name, layer))
                    parent._modules[name] = ErfGELU().train(layer.training)
        yield len(changes)
    finally:
        for parent, name, original in reversed(changes):
            parent._modules[name] = original
