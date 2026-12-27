"""Audio compression and calibration, with no external model or dataset."""

import importlib.util
import json
import math
import random
from pathlib import Path

import pytest

from pulsespec.audio_budget import (
    METHODS,
    budget_features,
    choose_ratio,
    compress,
    keep_count,
    load_policy,
    load_prior,
)

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "train_budget", ROOT / "experiments/bandit/train_budget.py"
)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def test_lengths():
    assert [keep_count(7, r) for r in (0.25, 0.5, 0.75, 1)] == [2, 4, 6, 7]
    assert keep_count(1, 0.25) == 1
    for pair in ((True, 1), (0, 1), (2, True), (2, -1), (2, 0.4), (2, float("nan"))):
        with pytest.raises(ValueError):
            keep_count(*pair)


@pytest.mark.parametrize("method", METHODS)
def test_all_boundaries(method):
    features = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6).t()
    before = features.clone()
    for k in range(1, len(features) + 1):
        values, idx = compress(features, k, method, torch.ones(5))
        assert values.shape == (k, 4) and values.dtype == features.dtype
        assert idx.shape == (k,) and idx.dtype == torch.long
        assert int(idx[0]) >= 0 and int(idx[-1]) < len(features)
        assert torch.all(idx[1:] > idx[:-1])
        if method != "merge":
            assert torch.equal(values, features[idx])
        if k == len(features):
            assert values is features
    assert torch.equal(features, before)


def test_compression_math():
    x = torch.tensor([[2, 0], [4, 0], [0, 3], [0, 1], [-3, 0]], dtype=torch.float32)
    values, idx = compress(x, 3, "merge")
    assert idx.tolist() == [0, 2, 4]
    assert values.tolist() == [[3, 0], [0, 2], [-3, 0]]
    torch.testing.assert_close(compress(x, 1, "merge")[0], x.mean(0, keepdim=True))
    assert compress(x, 2, "uniform")[1].tolist() == [1, 3]
    assert compress(x, 2, "triage", torch.tensor([1, 1, 4]))[1].tolist() == [1, 2]
    assert compress(x, 3, "triage", torch.zeros(3))[1].tolist() == [0, 1, 2]
    assert compress(torch.zeros_like(x), 2, "merge")[1].tolist() == [0, 2]
    with pytest.raises(ValueError):
        compress(x, 0, "merge")
    with pytest.raises(ValueError):
        compress(x, len(x) + 1, "uniform")
    with pytest.raises(ValueError):
        compress(x, 2, "triage", torch.zeros(4))
    with pytest.raises(ValueError):
        compress(x, 2, "unknown")


def test_prior(tmp_path):
    path = tmp_path / "weights.npy"
    np.save(path, np.array([3, 9.5, 2]))
    assert torch.equal(load_prior(path), torch.tensor([3, 9.5, 2]))
    for invalid in (np.array([{}]), np.array([1.0, np.inf]), np.ones((3, 1)), np.arange(3)):
        np.save(path, invalid)
        with pytest.raises(ValueError):
            load_prior(path)


def test_pre_encoder_features():
    assert budget_features(torch.ones(80, 1)) == [0, 1, 0, 0, 1, 0, 0, 0]
    x = torch.tensor([[0.0, 2.0], [0.0, 2.0]])
    assert budget_features(x) == [math.log(2), 1, 1, 2, 0.5, 2, 0, 2]
    for bad in (torch.empty(2, 0), torch.full((2, 1), float("nan")), torch.ones(3)):
        with pytest.raises(ValueError):
            budget_features(bad)


def test_threshold_sweep_vs_exhaustive():
    rng = random.Random(26)
    for _ in range(30):
        risks = [[rng.randrange(4) / 3 for _ in range(2)] for _ in range(12)]
        answers = [[rng.choice((False, True)) for _ in range(3)] for _ in risks]
        result = trainer.calibrate(risks, answers, 0.1)
        controls = [
            trainer.metrics([choose_ratio(r, t) for r in risks], answers)
            for t in (-1, 0, 1 / 3, 2 / 3, 1)
        ]
        assert result["lost_correct_fraction"] <= 0.1
        assert result["mean_nominal_ratio"] == min(
            c["mean_nominal_ratio"] for c in controls if c["lost_correct_fraction"] <= 0.1
        )


def examples():
    for i in range(12):
        for j in range(2):
            for r in (0.5, 0.75, 1.0):
                yield dict(
                    audio_id=f"clip{i}",
                    id=f"q{i}.{j}",
                    features=budget_features(torch.full((3, i + 1), float(i % 2))),
                    ratio=r,
                    method="triage" if r < 1 else "full",
                    correct=bool(i % 2 or r == 1),
                )


def test_train_roundtrip(tmp_path):
    trace = tmp_path / "paired.jsonl"
    rows = list(examples())
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    policies, report = trainer.train([trace], "triage", epochs=4, max_loss=0)
    policy = policies["adaptive"]
    assert not torch.tensor(policies["length_only"]["w1"])[:, :, 1:].any()
    assert report["recordings"] == 12 and report["questions"] == 24
    assert report["calibration_questions"] == 6 and len(report["calibration_audio_ids"]) == 3
    assert report["length_only"]["lost_correct_fraction"] == 0
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    rng = torch.get_rng_state()
    select = load_policy(path)
    assert torch.equal(rng, torch.get_rng_state())
    assert select.method == "triage"
    held = [row for row in rows if row["audio_id"] in report["calibration_audio_ids"]]
    chosen = [row for row in held if row["ratio"] == select(row["features"])]
    assert len(chosen) == 6 and all(row["correct"] for row in chosen)
    assert sum(row["ratio"] for row in chosen) / 6 == report["adaptive"]["mean_nominal_ratio"]
    policy["scale"][0] = 0
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError):
        load_policy(path)


def test_training_rejects_bad_pairs(tmp_path):
    trace = tmp_path / "invalid.jsonl"
    rows = list(examples())
    for bad in (
        rows[:-1],
        [rows[0], *rows],
        [dict(rows[0], method="uniform"), *rows[1:]],
        [dict(rows[0], correct=1), *rows[1:]],
        [dict(rows[0], features=[0] * 8), *rows[1:]],
        [dict(rows[0], error="timeout"), *rows[1:]],
        [dict(rows[0], model="wrong"), *rows[1:]],
    ):
        trace.write_text("".join(json.dumps(row) + "\n" for row in bad))
        with pytest.raises(ValueError):
            trainer.paired([trace], "triage")


def test_scored_runs_recheck_qa_answers(tmp_path):
    traces = []
    for r in trainer.BUDGETS:
        rows = [row for row in examples() if row["ratio"] == r]
        for i, row in enumerate(rows):
            row.update(
                task="qa",
                answer="A",
                response="A" if row["correct"] else "B",
                run_id=f"run-{r}",
                rid=f"run-{r}-{i}",
                manifest_index=i,
                run_size=len(rows),
                ordinal=i,
                model="fixture",
                concurrency=1,
                order="grouped",
                finish_reason="stop",
                usage=None,
                prompt_tokens=None,
                audio_tokens=None,
                completion_tokens=None,
                cached_tokens=None,
                start_ms=i,
                e2e_ms=2,
                ttft_ms=1,
            )
        path = tmp_path / f"{r}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        traces.append(path)
    assert trainer.paired(traces, "triage")[-1] == 12
    traces[-1].write_text(traces[-1].read_text().replace('"correct": true', '"correct": false'))
    with pytest.raises(ValueError, match="correct"):
        trainer.paired(traces, "triage")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_gpu():
    x = torch.tensor([[0, -3], [0, -2], [4, 0], [5, 0]], dtype=torch.bfloat16)
    for method in METHODS:
        prior = torch.zeros(3)
        expected = compress(x, 2, method, prior)
        actual = compress(x.cuda(), 2, method, prior.cuda())
        for got, ref in zip(actual, expected, strict=True):
            assert got.is_cuda and torch.equal(got.cpu(), ref)
