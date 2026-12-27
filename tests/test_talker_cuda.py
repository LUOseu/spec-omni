"""Graph lifetime and CUDA replay tests without model weights."""

from types import SimpleNamespace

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


def test_segment_graph_lifetime_does_not_depend_on_cyclic_gc(monkeypatch):
    import gc
    import weakref

    sdpa_attention = pytest.importorskip("transformers.integrations.sdpa_attention")

    from pulsespec import talker

    class FakeGraph:
        def __init__(self, fn, *example):
            self.fn = fn

        def __call__(self, *args):
            return self.fn(*args)

    # Model one complete layer including the final normalized graph. Keep the
    # callable alive just as Captured does to own the referenced parameters.
    monkeypatch.setattr(talker, "Captured", FakeGraph)
    monkeypatch.setattr(talker, "_project", lambda layer, x, c, s: (x, x, x))
    monkeypatch.setattr(talker, "_finish", lambda layer, x, z: x + z)
    monkeypatch.setattr(
        sdpa_attention, "sdpa_attention_forward", lambda a, q, k, v, *args, **kw: (v, None)
    )
    model = SimpleNamespace(
        rotary_emb=lambda x, pos: (0, 0),
        norm=lambda x: x,
        layers=[SimpleNamespace(self_attn=SimpleNamespace(scaling=1))],
    )
    cache = SimpleNamespace(update=lambda k, v, *args: (k, v))
    enabled = gc.isenabled()
    gc.disable()
    try:
        runner = talker._Segmented(model)
        assert runner.step(1, 0, 0, cache)[-1] == 2
        graphs = [weakref.ref(item) for item in runner.graphs.values()]
        del runner
        assert all(g() is None for g in graphs)
    finally:
        if enabled:
            gc.enable()


def test_static_reference_graph_does_not_own_its_runner(monkeypatch):
    import gc
    import weakref

    from pulsespec import talker

    caches = pytest.importorskip("transformers.cache_utils")

    class FakeGraph:
        def __init__(self, fn, *example):
            self.fn = fn

        def __call__(self, *args):
            return 7

    monkeypatch.setattr(caches, "StaticCache", lambda **kwargs: SimpleNamespace(layers=[]))
    monkeypatch.setattr(talker, "Captured", FakeGraph)
    cache = SimpleNamespace(get_seq_length=lambda: 1, layers=[])
    enabled = gc.isenabled()
    gc.disable()
    try:
        runner = talker._Static(SimpleNamespace(config=None), None, 8)
        assert runner.step(None, None, None, cache) == 7
        graph = weakref.ref(runner.graph)
        del runner
        assert graph() is None
    finally:
        if enabled:
            gc.enable()
