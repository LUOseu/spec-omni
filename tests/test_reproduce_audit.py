"""The live orchestrator must be opt-in and distinguish drift from a crashed engine."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/reproduce_audit.py"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("reproduce", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_print_example_does_not_launch_or_write(tmp_path):
    out = tmp_path / "report"
    p = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--config",
            str(ROOT / "examples/live-audit.json"),
            "--out",
            str(out),
        ],
        capture_output=True,
        check=True,
    )
    jobs = json.loads(p.stdout)
    assert not out.exists()
    assert len({j["name"] for j in jobs}) == len(jobs)
    assert any("bench_lut_llama.py" in " ".join(j["argv"]) for j in jobs)
    assert sum("bench_lut_vllm.py" in " ".join(j["argv"]) for j in jobs) == 6
    assert sum("bench_lut_sglang.py" in " ".join(j["argv"]) for j in jobs) == 6
    assert all(j["gpu"] == 0 for j in jobs if j["suite"] in ["vllm", "sglang", "rvq", "faster"])
    assert sum(j["suite"] == "vllm_omni" for j in jobs) == 8


def test_profile_requires_explicit_fixture_sources_and_devices(runner, tmp_path):
    for config in (
        {},
        {"gpu": 0},
        {"hf": []},
        {"hf": dict(python="x", anything="n")},
        {"vllm": dict(python="x", gpu=0)},
        {"vllm": dict(python="x", gpu=True, lut="x")},
        {"llama": dict(python="x", server="  ")},
        {"vllm;whoami": dict(python="foo")},
    ):
        with pytest.raises(ValueError):
            runner.plan(config, tmp_path)


def test_drift_is_collected_but_crash_is_not_accepted(runner, tmp_path, monkeypatch):
    cfg = dict(hf=dict(python=sys.executable))
    jobs = runner.plan(cfg, tmp_path)
    commands = []

    def fake_run(cmd, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert not kwargs.get("shell")
        commands.append(cmd)
        kwargs["stdout"].write(
            json.dumps({"ar": {"verdict": "REJECT"}, "assisted": {"verdict": "NOT_REJECTED"}})
            + "\n"
        )
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert runner.execute(jobs[:1], tmp_path / "probe") == 1
    assert len(commands) == 1
    assert not Path(tmp_path / "probe/private-env").exists()
    with pytest.raises(FileExistsError):
        runner.execute(jobs[:1], tmp_path / "probe")

    def crash(cmd, **kwargs):
        kwargs["stderr"].write("Traceback (most recent call last):\nRuntimeError\n")
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(subprocess, "run", crash)
    assert runner.execute(jobs[:1], tmp_path / "crash") == 2
    assert json.loads((tmp_path / "crash/status.json").read_text())[0]["state"] == "ERROR"


def test_invalid_profile_does_not_create_output(tmp_path):
    config = tmp_path / "request.json"
    config.write_text(json.dumps({"hf": {"python": "no-such-exe"}}))
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(config), "--out", str(out), "--execute"],
        capture_output=True,
    )
    assert proc.returncode == 2 and not out.exists()


def test_classifier_does_not_replace_first_hf_finding_with_last_run_status(runner, tmp_path):
    cfg = {"hf": {"python": sys.executable}}
    job = runner.plan(cfg, tmp_path)[-1]
    folder = tmp_path / "hf-contracts"
    folder.mkdir()
    for seed in [17, 41, 97]:
        for case in [
            "residual",
            "presence",
            "repetition",
            "min-tokens",
            "stop",
            "grammar",
            "thinking",
            "rng",
        ]:
            for arm in ["ar", "assisted"]:
                verdict = (
                    "DEFECT_CONFIRMED"
                    if (seed, case, arm) == (17, "presence", "assisted")
                    else "MATCHES_CORRECT"
                )
                (folder / f"{case}-{arm}-{seed}.json").write_text(json.dumps({"verdict": verdict}))
    assert runner.classify(job, tmp_path, 1) == "FINDING"
    assert runner.classify(job, tmp_path, 0) == "ERROR"
    (folder / "presence-ar-17.json").unlink()
    assert runner.classify(job, tmp_path, 1) == "ERROR"


def test_invalid_or_truncated_engine_output_is_an_error(runner, tmp_path):
    job = runner.plan(dict(vllm=dict(python=sys.executable, lut="fixture", gpu=0)), tmp_path)[0]
    for status in (0, 1):
        for text in ("not json", "[]", "{}", '{"foo":"bar"}', '{"verdict":"unknown"}'):
            (tmp_path / job["record"]).write_text(text)
            assert runner.classify(job, tmp_path, status) == "ERROR"


def test_sampler_provenance_requires_a_tracked_clean_file(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    from probe_top_p import source_commit

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("installed/\n")
    root = tmp_path / "faster_qwen3_tts"
    root.mkdir()
    module = root / "sampling.py"
    module.write_text("# sample\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    assert (
        source_commit(module)
        == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    )
    module.write_text("# changed\n")
    with pytest.raises(ValueError):
        source_commit(module)
    installed = tmp_path / "installed/sampling.py"
    installed.parent.mkdir()
    installed.write_text("# ignored\n")
    with pytest.raises(ValueError):
        source_commit(installed)


def test_nucleus_and_hybrid_suites_run_without_a_full_stack(runner, tmp_path):
    profile = dict(
        top_p=dict(python=sys.executable, checkout="faster checkout"),
        vllm_slots=dict(python=sys.executable, gpu=2, slots="slots"),
    )
    jobs = runner.plan(profile, tmp_path)
    assert [r["name"] for r in jobs] == ["top-p", "top-p-law", "vllm-slots-ar", "vllm-slots-ngram"]
    assert jobs[0]["pythonpath"].endswith("faster checkout")
    assert jobs[0]["gpu"] is None and jobs[-1]["gpu"] == 2
    assert "scripts/bench_ssm_vllm.py" in jobs[-1]["argv"]
    assert "law" in jobs[1]["argv"]


def test_unsupported_python_reports_minimum_before_invoking_probes(runner, monkeypatch, capsys):
    monkeypatch.setattr(runner.sys, "version_info", (3, 9, 6))
    monkeypatch.setattr(runner.sys, "argv", ["reproduce_audit.py"])
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("launched a probe"))
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert "Python 3.10" in capsys.readouterr().err
