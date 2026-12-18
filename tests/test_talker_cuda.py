"""Small CUDA regression tests that require neither TTS code nor weights."""

import pytest

torch = pytest.importorskip("torch")

from pulsespec.rvq import Captured, residual_graph  # noqa: E402


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_capture_multi_output_no_alias():
    x = torch.ones((1, 2), device="cuda")
    with torch.inference_mode():
        graph = Captured(lambda t: (2 * t, 3 * t), x)
        first = graph(x)
        second = graph(10 * x)
        assert torch.equal(first[0], x * 2)
        assert torch.equal(second[1], x * 30)
        with pytest.raises(ValueError):
            graph(x.repeat(2, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_lru_replay_rng(monkeypatch):
    from types import SimpleNamespace

    from pulsespec import rvq

    class Predictor:
        training = False
        lm_head = [None] * 15

        def generate(self, **kw):
            return "fallback"

    # Drive capture and eviction with a small deterministic stand-in for the
    # logits. The integration logs separately exercise both real checkpoints.
    def sample(_, x, *, sample, temperature, top_k, top_p):
        logits = rvq.filter_logits(x[:, 0], temperature, top_k, top_p)
        return torch.multinomial(logits.softmax(-1), 1)

    monkeypatch.setattr(rvq, "serial", sample)
    predictor = Predictor()
    talker = SimpleNamespace(code_predictor=predictor)
    x = torch.linspace(-1, 1, 128, device="cuda").view(1, 2, 64)
    with (
        torch.inference_mode(),
        residual_graph(talker, sample=True, max_graphs=2, strict=True) as stats,
    ):
        for t in (0.8, 1.0, 0.8, 0.7, 1.0):
            torch.cuda.manual_seed(17)
            expected = sample(None, x, sample=True, temperature=t, top_k=32, top_p=0.9)
            rng = torch.cuda.get_rng_state()
            torch.cuda.manual_seed(17)
            out = predictor.generate(
                inputs_embeds=x,
                temperature=t,
                top_k=32,
                top_p=0.9,
                max_new_tokens=15,
                do_sample=True,
                return_dict_in_generate=True,
                output_hidden_states=True,
            )
            assert torch.equal(out.sequences, expected)
            assert torch.equal(torch.cuda.get_rng_state(), rng)
        assert (stats["calls"], stats["captures"], stats["active"], stats["evictions"]) == (
            5,
            4,
            2,
            2,
        )
        with pytest.raises(ValueError):
            predictor.generate(do_sample=False)
    assert predictor.generate() == "fallback"
