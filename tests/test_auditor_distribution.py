"""Public quickstart, negative controls and preservation of the archived evidence."""

import json
import os
import subprocess
import sys
from pathlib import Path

from pulsespec.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_quickstart(capsys):
    assert main(["self-test"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["verdict"] == "PASS"
    assert data["speech"]["first_difference"] == {
        "id": "prompt-0",
        "kind": "codebook",
        "frame": 2,
        "book": 9,
        "reference": 38,
        "candidate": 1974,
    }
    assert data["sampling"]["fault"] == "REJECT" and data["sampling"]["control"] == "NOT_REJECTED"
    assert data["state"]["checks"] == 13 and data["state"]["injected_faults_detected"] == 3
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            'import sys; from pulsespec.cli import main; assert main(["self-test"])==0; '
            'assert not {"torch","transformers","numpy","sglang","websockets"} & sys.modules.keys()',
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_regression_registry():
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("registry", ROOT / "scripts/check_registry.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check() == {"measured": 4, "synthetic": 2}
    assert (ROOT / "docs/codebook-drift.svg").read_text() == mod.render()
    assert "51 / 96" in mod.render()


def test_experiment_archive():
    for path in (
        "ora/bench_ora.py",
        "ora/bench_ora_live.py",
        "bandit/train_bandit.py",
        "bandit/bandit_demo.py",
    ):
        assert (ROOT / "experiments" / path).is_file()
    assert not (ROOT / "patches/sglang-1.0.1.patch").exists()


def test_top_p_regression_record():
    for name in ("before", "after"):
        report = json.loads(
            (ROOT / "registry/known-regressions/data" / f"top-p-{name}.json").read_text()
        )
        assert sum(report["counts"]) == 4096 and report["target"] == [2 / 3, 1 / 3, 0]
        if name == "before":
            assert report["sampling_probabilities"] == [1, 0, 0]
            assert report["counts"] == [4096, 0, 0]
        else:
            assert report["counts"][1] > 1200 and report["counts"][-1] == 0


def test_greedy_counterexample_comes_from_both_public_runs():
    for stage, version in (("fast-codes", "before"), ("fast-checked", "after")):
        trace = (ROOT / "docs/audits" / stage / "fast.jsonl").read_text().splitlines()
        for row in map(json.loads, trace[:2]):
            prompt, seed = row["id"].split("/")
            assert prompt == "prompt-0"
            path = ROOT / "registry/known-regressions/data" / f"greedy-{version}-{seed}.jsonl"
            assert json.loads(path.read_text()) == dict(row, id=prompt)
