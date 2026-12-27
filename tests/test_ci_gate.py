"""Run the composite action entry point as it runs on an isolated CI worker."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def invoke(tmp_path, argv, status):
    output = tmp_path / "github_output"
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/ci_gate.py")],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_OUTPUT": str(output),
            "PULSESPEC_ARGS": json.dumps(argv),
            "RUNNER_TEMP": str(tmp_path),
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == status, result
    data = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert int(data["exit-code"]) == status
    return data


@pytest.mark.parametrize(
    "args,status,verdict",
    [
        (["self-test"], 0, "PASS"),
        (["audit-ssm", "--fault", "drop-last"], 1, "DEFECT_CONFIRMED"),
        (["audit-lut", "--samples", "1"], 1, "INCONCLUSIVE"),
        (["compare", "missing", "missing"], 2, "INVALID"),
        (["self-test", "--help"], 2, "INVALID"),
        (["arbitrary"], 2, "INVALID"),
        ("self-test", 2, "INVALID"),
    ],
)
def test_action_exit_and_report(tmp_path, args, status, verdict):
    data = invoke(tmp_path, args, status)
    assert data["verdict"] == verdict
    if status != 2:
        assert json.loads(Path(data["report"]).read_text())["verdict"] == verdict


def test_no_shell_expansion(tmp_path):
    path = "space $(touch UNEXPECTED).jsonl"
    (tmp_path / path).write_text('{"id":"ok","tokens":[[1]],"stop":"eos","ms":10}\n')
    data = invoke(tmp_path, ["audit-tts", path, path, "--deadline-ms", "10"], 1)
    assert not (tmp_path / "UNEXPECTED").exists()
    assert data["verdict"] == "IDENTICAL"
    assert json.loads(Path(data["report"]).read_text())["candidate"]["misses"] == 1
