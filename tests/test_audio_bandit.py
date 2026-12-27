"""One-step budget control, including an independent policy-gradient check."""

import itertools
import json
import math
from pathlib import Path

import pytest

from pulsespec.audio_budget import BanditPolicy, load_policy

torch = pytest.importorskip("torch")


@pytest.fixture
def bandit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "bandit"))
    import train_bandit

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield train_bandit
    torch.set_num_threads(old)


def test_weighted_cost_from_rounded_source_lengths(bandit):
    x = torch.tensor([[math.log(101)], [math.log(100)], [math.log(1)], [0]])
    counts = bandit.token_counts(x, {"d": 7, "c": None, "b": None, "a": None})
    assert counts.tolist() == [[7, 11, 14], [7, 10, 13], [1, 1, 1], [4, 6, 7]]
    result = bandit.evaluate([0.5, 1, 0.75, 0.75], [[True, True, True]] * 4, counts.tolist(), 0.0)
    assert result["actual_keep_ratio"] == pytest.approx((7 + 13 + 1 + 6) / 35)
    with pytest.raises(ValueError):
        bandit.token_counts(torch.tensor([[math.log(2.5)]]), {})


def test_exact_and_reinforce_gradients(bandit):
    # Enumerate every joint action on two contexts. Including entropy, the
    # expected REINFORCE update should match the gradient computed in closed form.
    logits = torch.tensor(
        [[0.5, -0.5, 0.3], [0.7, 0.1, 1.0]], dtype=torch.float64, requires_grad=True
    )
    costs = torch.tensor([[0.2, 0.3, 0.4], [0.8, 1.2, 1.6]], dtype=torch.float64)
    lost = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float64)
    dual, bonus = 0.71, 0.025
    p = logits.detach().softmax(1)
    adjusted = costs + dual * lost + bonus * p.log()
    analytic = p * (adjusted - (p * adjusted).sum(1, keepdim=True)) / len(costs)
    loss, _, expected_loss, _ = bandit.objective(logits, costs, lost, dual, 0.02, bonus)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0], analytic)
    averaged = torch.zeros_like(logits)
    regression = 0.0
    for a, b in itertools.product(range(3), repeat=2):
        objective, observed = bandit.reinforce(
            logits, costs, lost, dual, bonus, torch.tensor([a, b])
        )
        averaged += p[0, a] * p[1, b] * torch.autograd.grad(objective, logits)[0]
        regression += p[0, a] * p[1, b] * observed
    torch.testing.assert_close(averaged, analytic, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(regression, expected_loss)


def test_threshold_honors_ties_and_full_fallback(bandit):
    probs = [[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.05, 0.9, 0.05]]
    answers = [[False, True, True], [True, True, True], [True, True, True]]
    counts = [[5, 8, 10]] * 3
    assert 0.8 < bandit.confidence_threshold(probs, answers, counts, 0) <= 0.9
    assert bandit.confidence_threshold(probs, answers, counts, 1 / 3) <= 0.8
    assert bandit.confidence_threshold(probs[:2], answers[:2], counts[:2], 0) > 1


def write_traces(path):
    records = [
        dict(
            audio_id=f"clip-{i}",
            id=f"q-{i}-{j}",
            features=[math.log(300 + i), i % 2, i % 3, 0, 0, 0, 0, 0],
            ratio=r,
            correct=bool(i % 2 or r == 1),
            method="full" if r == 1 else "uniform",
        )
        for i in range(20)
        for j in [0, 1]
        for r in (0.5, 0.75, 1.0)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    return records


@pytest.mark.parametrize("estimator", ["exact", "reinforce"])
def test_grouped_fit_and_greedy_serving(bandit, tmp_path, estimator):
    path = tmp_path / "feedback.jsonl"
    rows = write_traces(path)
    kwargs = dict(method="uniform", epochs=12, max_loss=0.0, estimator=estimator)
    policy, report = bandit.train([path], **kwargs)
    assert (policy, report) == bandit.train([path], **kwargs)
    assert report["estimator"] == estimator
    assert report["calibration_questions"] == 8
    assert report["bandit"]["constraint_met"]
    assert report["controls"]["supervised"]["constraint_met"]
    assert report["training"][-1]["dual"] > 1
    assert {r["seed"] for r in report["training"]} == {17, 23, 42}
    out = tmp_path / "actor.json"
    out.write_text(json.dumps(policy))
    actor = load_policy(out)
    assert isinstance(actor, BanditPolicy)
    held = [row for row in rows if row["audio_id"] in report["calibration_audio_ids"]]
    selected = [r for r in held if actor(r["features"]) == r["ratio"]]
    assert len(selected) == 8 and all(row["correct"] for row in selected)
    assert all(sum(actor.probabilities(r["features"])) == pytest.approx(1) for r in selected)
    assert sum(r["ratio"] for r in selected) / 8 == report["bandit"]["mean_nominal_ratio"]
    policy["threshold"] = 1.01
    assert BanditPolicy(policy)(rows[0]["features"]) == 1
    policy["threshold"] = 0.0
    policy["w2"] = torch.zeros(3, 3, 16).tolist()
    policy["b2"] = torch.zeros(3, 3).tolist()
    assert BanditPolicy(policy)(rows[0]["features"]) == 0.5
    policy["threshold"] = -0.01
    with pytest.raises(ValueError):
        BanditPolicy(policy)


def test_mixed_lengths_and_invalid_hyperparameters(bandit, tmp_path):
    path = tmp_path / "feedback.jsonl"
    records = write_traces(path)
    records[0]["trace"] = {"source_tokens": 40}
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="unpaired source"):
        bandit.train([path], "uniform")
    for args in (
        {"max_loss": -1},
        {"dual_lr": 0},
        {"entropy_bonus": float("nan")},
        {"estimator": "none"},
    ):
        with pytest.raises(ValueError):
            bandit.train([path], "uniform", **args)
