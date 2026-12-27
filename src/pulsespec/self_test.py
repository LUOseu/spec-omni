"""Portable controls. A PASS means the auditor recognized the fixtures."""

from importlib.resources import as_file, files

from .audit import compare
from .audit_ssm import _simulate, fixture
from .law import demo


def run():
    data = files("pulsespec").joinpath("fixtures")
    with (
        as_file(data.joinpath("upstream.jsonl")) as reference,
        as_file(data.joinpath("graph.jsonl")) as control,
        as_file(data.joinpath("jacobi.jsonl")) as candidate,
    ):
        good = compare(reference, control)
        bad = compare(reference, candidate)
    diffs = bad["first_differences"]
    speech = dict(
        control=good["verdict"], fault=bad["verdict"], first_difference=diffs[0] if diffs else None
    )
    tests = demo()
    sampling = dict(
        control=tests["correct"]["verdict"], fault=tests["resample_target_on_reject"]["verdict"]
    )
    steps = fixture()["steps"]
    expected = {s["id"]: s["expected"] for s in steps}
    observed = dict(_simulate(steps, None))
    detected = sum(
        dict(_simulate(steps, fault)) != expected
        for fault in ("drop-last", "leak-tail", "stale-flush")
    )
    state = dict(
        checks=len(steps),
        matched=sum(observed.get(k) == v for k, v in expected.items()),
        injected_faults_detected=detected,
    )
    passed = (
        good["verdict"] == "IDENTICAL"
        and bad["verdict"] == "DIVERGED"
        and diffs
        == [dict(id="prompt-0", kind="codebook", frame=2, book=9, reference=38, candidate=1974)]
        and sampling == dict(control="NOT_REJECTED", fault="REJECT")
        and detected == 3
        and expected == observed
    )
    return dict(
        verdict="PASS" if passed else "FAIL",
        scope="auditor controls",
        speech=speech,
        sampling=sampling,
        state=state,
    )
