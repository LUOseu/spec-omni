import importlib.util
import json
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sweep_audio.py"
spec = importlib.util.spec_from_file_location("sweep_audio", SCRIPT)
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def options(out, preset="smoke", *extra):
    return [
        "--gpus",
        "0,1",
        "--preset",
        preset,
        "--model",
        "weights",
        "--manifest",
        "data",
        "--out",
        str(out),
        *extra,
    ]


def test_dry_run_and_commands(tmp_path):
    out = tmp_path / "runs"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *options(out)], check=True, capture_output=True
    )
    assert not out.exists()
    assert [r["method"] for r in json.loads(result.stdout)["runs"]] == ["native", "full"]
    args = sweep.parse(options(out))
    a, b = sweep.plan(args)
    assert "--trace" not in sweep.commands(args, a, 30000)["server"]
    assert "--require-exact" in sweep.commands(args, b, 30000)["compare"]
    args = sweep.parse(options(out, "train", "--prior", "model.npy"))
    assert [r["name"] for r in sweep.plan(args)] == ["full", "r50", "r75"]
    for row in sweep.plan(args):
        server = sweep.commands(args, row, 30001)["server"]
        assert "--collect-features" in server
        assert "--collect-features" not in sweep.commands(args, row, 30001)["client"]
        assert ("model.npy" in server) == (row["method"] == "triage")
    with pytest.raises(SystemExit):
        sweep.parse(options(out, "smoke", "--gpus", "1,1"))


def test_eval_matrix(tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text('{"method":"merge"}')
    args = sweep.parse(
        options(
            tmp_path,
            "eval",
            "--methods",
            "triage",
            "adaptive",
            "--prior",
            "prior.npy",
            "--policy",
            str(policy),
            "--ratios",
            "0.5",
            "--concurrency",
            "4",
            "--cache",
            "off",
            "--orders",
            "interleaved",
        )
    )
    full, triage, adaptive = sweep.plan(args)
    assert triage["baseline"] == adaptive["baseline"] == full["name"]
    cmds = sweep.commands(args, adaptive, 30001)
    assert "--disable-radix" in cmds["server"] and "--prior" not in cmds["server"]
    assert "--disable-embedding-cache" not in cmds["server"]
    uncached = sweep.commands(args, dict(adaptive, cache="none"), 30001)["server"]
    assert {"--disable-radix", "--disable-embedding-cache"}.issubset(uncached)
    assert "--ratio" not in cmds["client"] and "interleaved" in cmds["client"]


def test_gpu_and_port_guards(tmp_path, monkeypatch):
    args = sweep.parse(options(tmp_path))
    active = ""

    def smi(cmd, **kw):
        if "--query-compute-apps=gpu_uuid" in cmd:
            return active
        return "0, GPU-0, 49140, 4, 0\n1, GPU-1, 49140, 4, 0\n"

    monkeypatch.setattr(subprocess, "check_output", smi)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert sweep.cards(args, tmp_path / "idle.csv", guard=True) == "GPU-0,GPU-1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="outside"):
        sweep.cards(args, tmp_path / "idle.csv", guard=True)
    active = "GPU-0\n"
    with pytest.raises(RuntimeError, match="unavailable"):
        sweep.cards(args, tmp_path / "idle.csv", guard=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        assert sweep.free_port(port) != port


@pytest.mark.parametrize("fail", [True, False])
def test_local_server_cleanup(tmp_path, monkeypatch, fail):
    args = sweep.parse(options(tmp_path))
    monkeypatch.setattr(sweep, "cards", lambda *a, **kw: "GPU-mock")
    monkeypatch.setattr(sweep, "get", lambda port, route: route.encode())
    child = []
    real_popen = subprocess.Popen

    def popen(*a, **kwargs):
        proc = real_popen([sys.executable, "-c", "import time;time.sleep(30)"], **kwargs)
        child.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)

    def client(*a, **kw):
        assert child[0].poll() is None
        if fail:
            raise RuntimeError("client failure")

    monkeypatch.setattr(subprocess, "run", client)
    if fail:
        with pytest.raises(RuntimeError, match="client failure"):
            sweep.execute(args, sweep.plan(args)[0])
    else:
        sweep.execute(args, sweep.plan(args)[0])
        assert (tmp_path / "native.after.prom").read_bytes() == b"/metrics"
    assert child[0].returncode == -signal.SIGTERM
    assert (tmp_path / "native.commands.json").is_file()


def test_cpu_offload_is_explicit_and_propagates(tmp_path):
    native = sweep.parse(options(tmp_path))
    command = sweep.commands(native, sweep.plan(native)[0], 30004)["server"]
    assert "--cpu-offload-gb" not in command
    args = sweep.parse(options(tmp_path, "smoke", "--gpus", "1", "--cpu-offload-gb", "28"))
    for job in sweep.plan(args):
        command = sweep.commands(args, job, 30004)["server"]
        assert command[command.index("--cpu-offload-gb") + 1] == "28"
        assert command[command.index("--tp-size") + 1] == "1"
    with pytest.raises(SystemExit):
        sweep.parse(options(tmp_path, "smoke", "--cpu-offload-gb", "-1"))
