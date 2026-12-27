"""Private PCM loopback should measure real chunk timing without overlapping a model."""

import importlib.util
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pulsespec.audit_tts import run


def test_serialized_loopback_fixture(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.delenv("PULSESPEC_TTS_API_KEY", raising=False)
    file = Path(__file__).resolve().parents[1] / "scripts/bench_faster.py"
    spec = importlib.util.spec_from_file_location("bench_faster", file)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    lock = threading.Lock()
    calls = []

    def stream(body):
        assert lock.acquire(blocking=False)
        try:
            calls.append(body["seed"])
            for _ in range(2):
                time.sleep(0.002)
                yield np.zeros(480, dtype=np.float32), 24000, {}
        finally:
            lock.release()

    with tool.serve(stream) as url:
        args = SimpleNamespace(
            input="text",
            model="test",
            voice="Ryan",
            seed=17,
            concurrency=[1, 2],
            requests=2,
            reference=None,
            candidate=None,
            ws_url=None,
            base_url=url,
            reference_url=None,
            streams=None,
            rate=24000,
            request_options=None,
            timeout=None,
            check_repeat=True,
            trace_out=None,
            deadline_ms=None,
            ttfa_ms=None,
            buffer_ms=None,
            max_stall_rate=None,
        )
        report = run(args)
    assert report["verdict"] == "IDENTICAL" and calls == [17] * 5
    assert report["curve"][1]["audio_s"] == pytest.approx(0.08)
    assert report["curve"][1]["peak_inflight"] == 2
