import json
from pathlib import Path

import pytest

from pulsespec.rtf import paired, summarize


def test_wall_over_duration():
    d = summarize([dict(samples=10, rate=10, ms=1000), dict(samples=3, rate=1, ms=1500)])
    assert d["rtf"] == 0.625 and d["p50"] == 0.75 and d["under_one"] == 1
    assert d["p95"] == 1


@pytest.mark.parametrize(
    "bad", [dict(rate=0), dict(samples=-1), dict(ms=float("inf")), dict(rate=True)]
)
def test_bad_row(bad):
    with pytest.raises(ValueError):
        summarize([{**dict(samples=100, rate=10, ms=7), **bad}])


def test_refuse_unmatched():
    d = json.loads((Path(__file__).parents[1] / "results/tts-06-wave-repeat.json").read_text())
    assert paired(d)["crossed"] == 24
    assert paired(d)["matched"] == 24
    d["pairs"][0]["graph"]["rng"] = "0" * 64
    assert "speedup" not in paired(d)
    d["pairs"][0]["upstream"].pop("rng")
    assert paired(d)["matched"] == 23
