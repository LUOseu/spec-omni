import json
import math

import pytest

from pulsespec.audit import compare, latency
from pulsespec.cli import main
from pulsespec.law import demo, goodness, propose


def traces(tmp_path, rows):
    file = tmp_path / f"{len(list(tmp_path.iterdir()))}.jsonl"
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return file


def row(tokens=None, **kw):
    return {"id": "a", "stop": "eos", "tokens": tokens if tokens is not None else [1, 2], **kw}


def test_book_failure(tmp_path):
    a = traces(tmp_path, [row([[1, 2], [3, 4]], ms=73), row(id="b", ms=300)])
    b = traces(tmp_path, [row(id="b", ms=35), row([[1, 8], [6, 4]], ms=50)])
    r = compare(a, b, 50)
    assert r["exact"] == 1 and r["candidate"]["misses"] == 1 and "total_speedup" not in r
    assert r["first_differences"] == [
        dict(id="a", kind="codebook", frame=0, book=1, reference=2, candidate=8)
    ]


@pytest.mark.parametrize(
    "left,right,kind",
    [
        (row(), row([1]), "length"),
        (row(), row(stop="cap"), "stop"),
        (row(), row([7, 9]), "token"),
        (row([[1]]), row([[1, 2]]), "width"),
    ],
)
def test_failure_kinds(tmp_path, left, right, kind):
    a, b = traces(tmp_path, [left]), traces(tmp_path, [right])
    assert compare(a, b)["first_differences"][0]["kind"] == kind
    assert main(["compare", str(a), str(b)]) == 1


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [row(), row()],
        [{}],
        [row(id=" ")],
        [row(stop="")],
        [row([])],
        [row([True])],
        [row([1.0, 2])],
        [row([1, -1])],
        [row([[2], [1, 2]])],
        [row([[]])],
        [row(ms=math.inf)],
        [row(ms=True)],
        [row(ms=-0.1)],
        [row(ms=0)],
        [row([1, [2]])],
    ],
)
def test_invalid(tmp_path, bad):
    a = traces(tmp_path, bad)
    assert main(["compare", str(a), str(a)]) == 2


def test_pairing(tmp_path):
    a = traces(tmp_path, [row(ms=30)])
    for other in (row(), row(id="b"), row([[1], [2]])):
        with pytest.raises(ValueError):
            compare(a, traces(tmp_path, [other]))
    b = traces(tmp_path, [row(ms=15)])
    assert compare(a, b)["total_speedup"] == 2
    assert main(["compare", str(a), str(b), "--deadline-ms", "15"]) == 1
    assert main(["compare", str(a), str(b), "--deadline-ms", "16"]) == 0
    assert latency(list(range(1, 21))) == dict(p50_ms=10.5, p95_ms=19)


def test_laws():
    assert goodness([0, 1], [0, 2])["verdict"] == "ON_SINGLETON_SUPPORT"
    assert goodness([0.9, 0.1], [6, 1])["verdict"] == "INSUFFICIENT_COUNTS"
    assert goodness([1, 0], [1, 1])["verdict"] == "OFF_SUPPORT"
    assert goodness([0.25] * 4, [25] * 4)["p_value"] == 1.0
    # Pearson chi-square with df=1, X^2=4, and df=2, X^2=20.
    assert goodness([0.5, 0.5], [60, 40])["p_value"] == pytest.approx(0.04550026389636)
    assert goodness([1 / 3] * 3, [20, 0, 10])["p_value"] == pytest.approx(math.exp(-10))
    assert main(["demo"]) == 0
    assert demo(seed=42)["correct"]["verdict"] == "NOT_REJECTED"


@pytest.mark.parametrize(
    "p,n",
    [
        ([1], [True]),
        ([0, 1], [2]),
        ([0.5, 0.5], [0, 0]),
        ([0, 1], [1, -1]),
        ([math.nan], [1]),
        ([True], [1]),
        ([0.5], [1]),
        ([], []),
    ],
)
def test_reject_invalid_law(p, n):
    with pytest.raises(ValueError):
        goodness(p, n)


def test_forced_rejection():
    import random

    assert propose(random.Random(1), [0, 1], [1, 0]) == 1
