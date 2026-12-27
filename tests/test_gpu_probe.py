"""No GPU required. These tests run only a private child or a stub."""

import json
import os
import subprocess
import sys
import time

import pytest

from pulsespec import gpu_probe as gpu


def test_idle_guard_requires_visibility_memory_and_no_occupants(monkeypatch):
    state = ["2, GPU-example, 49140, 35, 0\n", ""]
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda cmd, **kw: state[int(any("compute-apps" in part for part in cmd))],
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-example")
    assert gpu.idle(2, 46000) == "GPU-example"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(RuntimeError, match="visible"):
        gpu.idle(2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    for record in (
        "1, GPU-example, 49140, 35, 0",
        "2, GPU-example, 49140, 35, 33",
        "2, GPU-example, 49140, 305, 0",
        "2, GPU-example, 15000, 35, 0",
    ):
        state[0] = record
        with pytest.raises(RuntimeError):
            gpu.idle(2, 46000)
    state[:] = ["2, GPU-example, 49140, 35, 0", "GPU-example, 4612"]
    with pytest.raises(RuntimeError):
        gpu.idle(2)


def test_gpu_sample_detects_foreign_process_and_omits_host_identity(monkeypatch):
    monkeypatch.setattr(gpu, "status", lambda i: ("GPU-test", 49140, 42, 4, [17, 81]))
    monkeypatch.setattr(gpu, "belongs_to", lambda pid, root: pid == 81 and root == 75)
    record = gpu.sample(1, "GPU-test", 75)
    assert record == {"used_mib": 42, "util_pct": 4, "foreign": 1, "workers": 1}
    with pytest.raises(RuntimeError):
        gpu.sample(1, "GPU-different", 75)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc")
def test_parent_verification():
    assert gpu.belongs_to(os.getpid(), os.getppid())
    assert not gpu.belongs_to(os.getpid(), -1)


@pytest.mark.parametrize("foreign", [0, 1])
def test_monitor_stops_own_server_and_validates_use(monkeypatch, tmp_path, foreign):
    monkeypatch.setattr(gpu, "idle", lambda *_: "GPU-example")
    monkeypatch.setattr(
        gpu, "sample", lambda *_: dict(used_mib=555, util_pct=50, foreign=foreign, workers=1)
    )
    with pytest.raises(RuntimeError, match="shared" if foreign else "failure"):
        with gpu.server(
            [sys.executable, "-c", "import time; time.sleep(20)"], tmp_path, 0, {}
        ) as monitor:
            assert monitor.process.poll() is None
            monitor.phase = "requests"
            time.sleep(0.65)
            monitor.check()
            raise RuntimeError("failure")
    assert monitor.process.poll() is not None
    samples = [json.loads(row) for row in (tmp_path / "device.jsonl").read_text().splitlines()]
    assert len(samples) >= 1 and samples[0]["foreign"] == foreign
    assert "GPU-example" not in str(samples)
