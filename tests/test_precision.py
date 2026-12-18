import pytest

torch = pytest.importorskip("torch")

from pulsespec.precision import ErfGELU, explicit_gelu  # noqa: E402


def test_scoped_gelu():
    model = torch.nn.Sequential(
        torch.nn.GELU(), torch.nn.Sequential(torch.nn.GELU(approximate="tanh"))
    )
    original = model[0]
    approx = model[1][0]
    x = torch.linspace(-6, 6, 12289)
    with pytest.raises(RuntimeError), explicit_gelu(model) as n:
        assert n == 1 and isinstance(model[0], ErfGELU) and model[1][0] is approx
        torch.testing.assert_close(model[0](x), original(x), rtol=0, atol=2e-6)
        raise RuntimeError
    assert model[0] is original
