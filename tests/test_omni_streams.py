import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/bench_omni_streams.py"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("bench_omni_streams", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_preflight_has_no_side_effects(tmp_path):
    out = tmp_path / "out"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--model",
            "weights",
            "--candidate",
            "scoped",
            "--gpu",
            "1",
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
        env=dict(os.environ, PYTHONPATH=str(SCRIPT.parents[1] / "src")),
    )
    plan = json.loads(result.stdout)
    assert plan["builds"] == ["a1", "b1", "b2", "a2"]
    assert plan["modes"] == ["stream1", "single1", "single2", "stream2"]
    assert plan["concurrency"] == [1, 2, 4, 8, 16] and not out.exists()


def test_startup_is_measured_after_warmup(runner):
    first = "Server ready for 'model' in 77.81 s (services=0.00 s, pipeline=70.32 s, http_setup_and_warmup=7.49 s)"
    second = "Server warmup of 1 request(s) and GC freeze completed in 7.3 s"
    assert runner.ready(first) is None
    assert runner.ready(first + "\n" + second) == dict(
        ready_s=77.81, pipeline_s=70.32, warmup_s=7.3
    )


def test_modes_repeat_identical_request_fields(runner, tmp_path, monkeypatch):
    metadata = []

    def acquire(args):
        metadata.append(
            (args.voice, args.rate, args.seed, args.options, args.input, args.concurrency)
        )
        for i in range(2):
            yield dict(
                id=str(i),
                rate=24000,
                chunks=[[1, 24000]],
                ms=2,
                start_ms=i * 3,
                concurrency=1,
                pcm_sha256="b" * 64,
            )

    monkeypatch.setattr(runner.audit_tts, "_acquire", acquire)

    def primer(url, args, *unused):
        return {"mode": args.options["stream"]}

    monkeypatch.setattr(runner.audit_tts, "_request", primer)
    m = SimpleNamespace(phase="startup", check=lambda: None)
    runner.measure(tmp_path, "weights", 30008, m)
    assert [row[3]["stream"] for row in metadata] == [True, False, False, True]
    assert all(
        row[:3] == ("Ryan", 24000, 17) and row[3]["max_new_tokens"] == 96 for row in metadata
    )
    assert len(list(tmp_path.glob("*.jsonl"))) == 4
    assert all(len(path.read_text().splitlines()) == 2 for path in tmp_path.glob("*.jsonl"))
