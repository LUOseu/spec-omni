"""Use actual Transformers generation, including the variably stopped cases."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
hf = pytest.importorskip("transformers")
if hf.__version__ != "5.11.0":
    pytest.skip("pinned Transformers probe", allow_module_level=True)


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_lut_hf

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield bench_lut_hf
    finally:
        torch.set_num_threads(old)


def test_native_processors_and_assisted_query_evidence(runner):
    from pulsespec.lut import build

    model, draft = build(), build(True)
    for case in runner.CASES:
        for assisted in (False, True):
            report = runner.probe(model, draft if assisted else None, case, 12, 17)
            assert report["samples"] == sum(report["counts"]) == 12
            assert report["case"] == case
            assert report["verified_starts"] == (12 if assisted else 0)
            assert report["settings"]["max_tokens"] == (3 if case == "rng" else 2)
            assert report["verdict"] == "INCONCLUSIVE"
            if case in ("thinking", "grammar", "min-tokens"):
                assert all(
                    not n or p > 0 for n, p in zip(report["counts"], report["target"], strict=True)
                )
    with pytest.raises(ValueError):
        runner.probe(model, None, "vocab", 8, 5)


def test_stopping_and_forbidden_finals_are_not_discarded(runner):
    assert runner.path("stop", [2]) == ""
    assert runner.path("stop", [0, 2]) == "A"
    assert runner.path("stop", [3, 0]) == "DA"
    assert runner.path("min-tokens", [3]) == ""
    assert runner.path("min-tokens", [1, 3]) == "B"
    for ids in ([2, 1], [4, 1], [], [1]):
        with pytest.raises(ValueError):
            runner.path("stop", ids)
