"""Small independent checks. Optional on a standard-library installation."""

import itertools

import pytest

torch = pytest.importorskip("torch")

from pulsespec.gdn import Block, reference, replay_  # noqa: E402
from pulsespec.rvq import greedy_graph, refine  # noqa: E402


def inputs():
    torch.manual_seed(4)
    state = torch.randn(5, 2, 7, 9)
    q, k, v = [torch.randn(5, 2, 4, n) for n in (9, 9, 7)]
    data = Block(
        q, torch.nn.functional.normalize(k, dim=-1), v, torch.rand(5, 2, 4), torch.rand(5, 2, 4)
    )
    return state, data, torch.arange(5)


def test_matrix_form():
    state, data, cuts = inputs()
    untouched = state.clone()
    out, final = reference(state, data, cuts)
    assert torch.equal(state, untouched)
    # Independent form alpha*S*(I - beta*k*k^T) + beta*v*k^T
    for b, h in itertools.product(range(5), range(2)):
        s = state[b, h].double()
        for i in range(4):
            if i == b:
                torch.testing.assert_close(final[b, h], s.float(), atol=1e-6, rtol=1e-6)
            q, k, v, a, beta = (x[b, h, i].double() for x in data)
            s = a * s @ (torch.eye(9) - beta * torch.outer(k, k)) + beta * torch.outer(v, k)
            torch.testing.assert_close(out[b, h, i], (s @ q).float(), atol=1e-6, rtol=1e-6)
        if b == 4:
            torch.testing.assert_close(final[b, h], s.float(), atol=1e-6, rtol=1e-6)
    assert replay_(state, data, cuts) is state
    torch.testing.assert_close(final, state)
    assert torch.equal(untouched[0], state[0])


def test_rejected_suffix_cannot_leak():
    s, d, c = inputs()
    y, end = reference(s, d, c)
    poisoned = Block(*(x.clone() for x in d))
    for b, n in enumerate(c):
        poisoned.v[b, :, n:] += 5
    y2, end2 = reference(s, poisoned, c)
    assert torch.equal(end, end2)
    assert not torch.equal(y, y2)
    for b, n in enumerate(c):
        assert torch.equal(y[b, :, :n], y2[b, :, :n])


@pytest.mark.parametrize("bad", [[-1, 0, 1, 1, 1], [0, 1, 2, 3, 5], [1], [1.0] * 5])
def test_bad_prefix(bad):
    s, d, _ = inputs()
    before = s.clone()
    with pytest.raises(ValueError):
        replay_(s, d, torch.tensor(bad))
    assert torch.equal(s, before)


def test_jacobi():
    # Exhaust binary drafts for a chain whose first flip propagates all the way.
    draft = torch.tensor(list(itertools.product([0, 1], repeat=6)))

    def step(x):
        return torch.cat([torch.ones_like(x[:, :1]), 1 - x[:, :-1]], 1)

    final, n = refine(step, draft)
    assert n == 6 and torch.equal(final, step(final))
    assert refine(step, final)[1] == 1
    with pytest.raises(ValueError):
        refine(step, draft[:, :0])
    with pytest.raises(ValueError):
        refine(lambda x: x[:, :1], draft)


def test_scope_and_fallback():
    class Fake:
        training = False

        def generate(self, **kw):
            return kw

    class Talker:
        code_predictor = Fake()

    with pytest.raises(RuntimeError), greedy_graph(Talker):
        pass
    with torch.inference_mode(), pytest.raises(LookupError), greedy_graph(Talker):
        assert Talker.code_predictor.generate(do_sample=True) == {"do_sample": True}
        raise LookupError
    assert "generate" not in vars(Talker.code_predictor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("mode", ["snapshots", "replay", "journal"])
def test_cuda(mode):
    from pulsespec.triton_gdn import Verifier

    s, d, c = inputs()
    y, end = reference(s, d, c)
    v = Verifier(s.cuda(), Block(*(x.cuda() for x in d)), mode=mode)
    with pytest.raises(RuntimeError):
        v.commit_(c.cuda())
    torch.testing.assert_close(v.verify().cpu(), y)
    with pytest.raises(RuntimeError):
        v.verify()
    v.discard()
    assert torch.equal(v.state.cpu(), s)
    v.verify()
    v.commit_(c.cuda())
    torch.testing.assert_close(v.state.cpu(), end)


def test_cpu_delegation_is_observable():
    from pulsespec.rvq import residual_graph

    class Predictor:
        training = False
        lm_head = [None] * 15

        def generate(self, **kwargs):
            return kwargs["temperature"]

    class Talker:
        code_predictor = Predictor()

    with torch.inference_mode(), residual_graph(Talker, sample=True) as calls:
        value = Talker.code_predictor.generate(
            inputs_embeds=torch.zeros(1, 2, 8),
            max_new_tokens=15,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=1.0,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        assert value == 0.7 and calls["fallbacks"] == 1


def test_nonfinite_second_comparison():
    import runpy
    from pathlib import Path

    err = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/bench_gdn.py"))["err"]
    clean = torch.zeros(1)
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="nonfinite"):
            max(err(clean, clean), err(clean, torch.tensor([value])))


@pytest.mark.parametrize(
    "params", [(0.7, 20, 0.85), (1.0, 0, 1.0), (1.15, 0, 0.92), (0.5, 1, 1.0), (0.9, 3000, 0.0)]
)
def test_sampling_filters_match_transformers(params):
    pytest.importorskip("transformers")
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

    from pulsespec.rvq import filter_logits

    t, k, p = params
    # Ties near the top-k boundary expose rank-based clipping bugs.
    logits = torch.randint(-5, 5, (2, 2048)).bfloat16()
    gold = TemperatureLogitsWarper(t)(None, logits.float())
    if k:
        gold = TopKLogitsWarper(k)(None, gold)
    if p < 1:
        gold = TopPLogitsWarper(p)(None, gold)
    assert torch.equal(gold, filter_logits(logits, t, k, p))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_triton_advance():
    from pulsespec.triton_gdn import Verifier

    s, d, c = inputs()
    golden, final = reference(s, d, c.fill_(4))
    worker = Verifier(s.cuda(), Block(*(x.cuda() for x in d)))
    y = worker.advance_()
    torch.testing.assert_close(y.cpu(), golden)
    torch.testing.assert_close(worker.state.cpu(), final)
