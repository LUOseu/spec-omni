"""Small algebra and lifecycle checks without downloading any model."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from pulsespec.ora import TAPS, DFlash2, FeatureTap  # noqa: E402


def test_two_tap_convolution():
    model = object.__new__(DFlash2)
    model.weights = {"conv.base_kernel": torch.ones(2, 2, 32)}
    x = torch.arange(3 * 32, dtype=torch.float).view(3, 32)
    taps = torch.zeros(3, 2, 2, 2)
    taps[1, 0, 1, 1] = 0.5
    output = model._conv(x, taps, "conv.", 0)
    expected = x.clone()
    expected[1:] += x[:-1]
    expected[1, 16:] += 0.5 * x[0, 16:]
    assert torch.equal(output, expected)
    assert torch.equal(output[0], x[0])


def test_post_layer_features_and_rejected_tail():
    decoder = torch.nn.Module()
    decoder.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(32)])
    with FeatureTap(decoder) as tap:
        for i, layer in enumerate(decoder.layers):
            layer(torch.full((1, 5, 3), float(i)))
        values = tap.take(2)
        assert values.shape == (2, 8, 3)
        assert values[0, :, 0].tolist() == list(TAPS)
        assert not tap.values
    assert not any(m._forward_hooks for m in decoder.layers)
