"""Partial-acceptance evidence depends on proposal lengths, not just accepted IDs."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from pulsespec.audit_ssm import CONTINUATION, LURES, ids


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1] / "scripts/bench_ssm_vllm.py"
    spec = importlib.util.spec_from_file_location("bench_ssm_vllm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(rounds, proposed, accepted):
    values = dict(num_drafts=rounds, num_draft_tokens=proposed, num_accepted_tokens=sum(accepted))
    return [
        *[SimpleNamespace(name="vllm:spec_decode_" + k, value=v) for k, v in values.items()],
        SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=accepted),
    ]


def test_vllm_counters_distinguish_partial_and_short_proposals(runner):
    a = runner.metrics(metrics(3, 5, [2, 1]))
    b = runner.metrics(metrics(6, 11, [4, 2]))
    c = runner.metrics(metrics(6, 10, [4, 2]))
    exact = runner.delta(a, b)
    assert exact == dict(rounds=3, proposed=6, accepted=3, per_position=[2, 1], partial_min=1)
    assert runner.delta(a, c)["partial_min"] == 0
    assert runner.delta(runner.metrics([]), runner.metrics([]))["rounds"] == 0
    for bad in (
        metrics(1, 2, [1, 1]),
        metrics(5, 11, [3, 1]),
        metrics(7, 9, [2, 3]),
        metrics(10, 12, [3]),
    ):
        with pytest.raises(ValueError):
            runner.delta(a, runner.metrics(bad))
    with pytest.raises(ValueError):
        runner.metrics([*metrics(3, 5, [2, 1]), metrics(3, 5, [2, 1])[0]])


def test_partial_evidence_required_and_disagreement_replays(runner):
    delta = runner.delta(runner.metrics([]), runner.metrics(metrics(3, 6, [2, 1])))
    row = dict(output_ids=ids(CONTINUATION), finish_reason="length", counts=delta)
    rows = [dict(row, prompt=p) for p in LURES]
    assert runner.assess(rows, "ngram")["verdict"] == "MATCHES_CORRECT"
    rows[0]["output_ids"] = ids("PXYRbTcE")
    bad = runner.assess(rows, "ngram")
    assert bad["verdict"] == "DEFECT_CONFIRMED" and bad["traces"][0]["first_wrong"] == 4
    with pytest.raises(ValueError):
        runner.assess(rows[:2], "ngram")
    with pytest.raises(ValueError):
        runner.assess(rows, "ar")
    short = runner.delta(runner.metrics([]), runner.metrics(metrics(1, 1, [1, 0])))
    assert (
        runner.assess([dict(row, prompt=p, counts=short) for p in LURES], "ngram")["verdict"]
        == "INCONCLUSIVE"
    )


@pytest.mark.parametrize("filename,width", [("bench_ssm_vllm.py", 16), ("bench_lut_vllm.py", 8)])
def test_vllm_limits_sizing_warmup_to_real_vocabulary(monkeypatch, tmp_path, filename, width):
    import json
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location("probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "target").mkdir()
    (tmp_path / "target/config.json").write_text(json.dumps({"vocab_size": width}))
    model_option = "--root" if width == 8 else "--model"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            filename,
            model_option,
            str(tmp_path),
            "--mode",
            "ar",
            "--out",
            str(tmp_path / "result.json"),
        ],
    )

    class Warmup(Exception):
        pass

    def constructor(**kwargs):
        assert kwargs["max_logprobs"] == width
        raise Warmup

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=constructor))
    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(Warmup):
        module.main()
