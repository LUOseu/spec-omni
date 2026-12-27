"""Known-law checks must reject broken samplers without claiming trace coverage."""

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from pulsespec.cli import main
from pulsespec.lut import path_law

ROOT = Path(__file__).resolve().parents[1]


def run(capsys, *args, status=0):
    assert main(["audit-lut", *args]) == status
    return json.loads(capsys.readouterr().out)


def test_reference_and_familywise_level(capsys):
    report = run(capsys)
    assert report["verdict"] == "MATCHES_CORRECT"
    assert report["source"] == "simulation"
    cases = report["cases"]
    assert set(cases) == {
        "residual",
        "presence",
        "repetition",
        "min-tokens",
        "stop",
        "grammar",
        "thinking",
        "vocab",
        "padding",
        "rng",
    }
    assert {row["contract"] for row in cases.values()} == {
        "resampling",
        "processors",
        "vocabulary",
        "independence",
    }
    for case in cases.values():
        assert case["pearson"]["alpha"] == pytest.approx(0.001 / len(cases))
        assert case["pearson"]["verdict"] == "NOT_REJECTED"
        assert case["tv_lower"] == 0
        assert sum(case["target"]) == pytest.approx(1.0)
        assert sum(case["counts"]) == 4096
    assert cases["residual"]["target"] == pytest.approx(path_law())
    assert len(cases["rng"]["paths"]) == 64
    for name in ("grammar", "min-tokens", "thinking"):
        case = cases[name]
        allowed = {k for k, p in zip(case["paths"], case["target"], strict=True) if p}
        if name == "grammar":
            assert allowed == {"AC", "AD", "BC", "BD"}
        elif name == "min-tokens":
            assert all("D" not in p for p in allowed)
        else:
            assert allowed == {"AD", "BD", "CD", "DD"}
    stop = cases["stop"]
    expected = dict(zip(stop["paths"], stop["target"], strict=True))
    assert expected[""] == pytest.approx(sum(path_law()[8:12]))
    assert expected["A"] == pytest.approx(path_law()[2])
    assert expected["AC"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "residual",
        "rng",
        "vocab",
        "padding",
        "presence",
        "repetition",
        "min-tokens",
        "grammar",
        "stop",
        "thinking",
    ],
)
def test_fault_injection(capsys, case):
    report = run(capsys, "--case", case, "--negative-control", status=1)
    assert report["verdict"] == "DEFECT_CONFIRMED"
    assert report["source"] == "negative-control"
    row = report["cases"][case]
    assert row["pearson"]["verdict"] in {"REJECT", "OFF_SUPPORT"}
    assert row["tv_lower"] > 0


def test_sparse_and_invalid(capsys):
    report = run(capsys, "--case", "residual", "--samples", "1", status=1)
    assert report["verdict"] == "INCONCLUSIVE"
    for extra in (
        ["--samples", "0"],
        ["--alpha", "nan"],
        ["--batch", "0"],
        ["--model", "lut"],
        ["--case", "rng", "--case", "rng"],
        ["--base-url", "http://localhost/v1"],
        ["--base-url", "http://localhost/v1", "--model", "lut", "--negative-control"],
    ):
        assert main(["audit-lut", *extra]) == 2


def test_measured_counts_and_bound(capsys, tmp_path):
    path = ROOT / "results/v02/lut-http.json"
    case = run(capsys, "--input", str(path))["cases"]["residual"]
    assert case["pearson"]["p_value"] == pytest.approx(0.9894967131610177)
    bad = tmp_path / "bias.json"
    bad.write_text(json.dumps({"counts": [10000] + [0] * 15}))
    case = run(capsys, "--input", str(bad), status=1)["cases"]["residual"]
    radius = math.sqrt((16 * math.log(2) - math.log(0.001)) / (2 * 10000))
    assert case["tv_lower"] == pytest.approx(1 - path_law()[0] - radius)
    for data in ([], {"counts": [True]}, {"counts": [1] * 16, "target": [1 / 16] * 16}):
        bad.write_text(json.dumps(data))
        assert main(["audit-lut", "--input", str(bad)]) == 2


def test_live_contracts_and_missing_choices(monkeypatch, capsys):
    monkeypatch.delenv("PULSESPEC_LUT_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "never-attach")
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/completions"
            assert "Authorization" not in self.headers
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            bodies.append(body)
            stop = "stop" in body
            choice = dict(
                text="" if stop else "A" * body["max_tokens"],
                finish_reason="stop" if stop else "length",
            )
            n = 0 if body["model"] == "missing" else body["n"]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [choice] * n}).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            args = ["--base-url", url, "--samples", "2048", "--batch", "1000", "--model"]
            report = run(capsys, *args, "lut", "--case", "stop", "--case", "rng", status=1)
            assert report["source"] == "http" and "not attested" in report["speculation"]
            assert report["cases"]["stop"]["verdict"] == "DEFECT_CONFIRMED"
            assert bodies[0]["stop"] == "C" and bodies[-1]["max_tokens"] == 3
            assert [b["n"] for b in bodies] == [1000, 1000, 48] * 2
            assert len({b["seed"] for b in bodies}) == len(bodies)
            assert main(["audit-lut", *args, "missing"]) == 2
        finally:
            server.shutdown()
            worker.join()


def test_narrow_draft_is_a_real_3_token_model(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    assert main(["lut", "export", "--directory", str(tmp_path), "--narrow-draft"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["draft_alphabet"] == "ABC"
    target = tf.AutoModelForCausalLM.from_pretrained(tmp_path / "target", local_files_only=True)
    draft = tf.AutoModelForCausalLM.from_pretrained(tmp_path / "draft", local_files_only=True)
    assert target.config.vocab_size == 4 and draft.config.vocab_size == 3
    assert tf.AutoTokenizer.from_pretrained(tmp_path / "draft").encode("ABC") == [0, 1, 2]
    assert draft(input_ids=torch.tensor([[0, 1, 2]])).logits.tolist()[0] == [
        [-2, -1, -1],
        [0, -2, -1],
        [-1, 0, -2],
    ]
    assert main(["lut", "http", "--narrow-draft"]) == 2


def test_input_settings_must_match_case(tmp_path):
    for extra in (
        {"samples": 15},
        {"settings": {"temperature": 3}},
        {"case": "presence", "settings": {}},
    ):
        table = tmp_path / "table.json"
        table.write_text(json.dumps(dict(counts=[400] * 16, **extra)))
        assert main(["audit-lut", "--input", str(table)]) == 2


def test_srt_capture_is_portable_without_confusing_engine_settings(capsys):
    captures = sorted((ROOT / "docs/audits/sglang").glob("srt-*.json"))
    assert len(captures) == 6
    for path in captures:
        case = run(capsys, "--input", str(path), "--alpha", "0.0005")["cases"]["residual"]
        archived = json.loads(path.read_text())
        assert case["counts"] == archived["counts"]
        assert case["pearson"]["p_value"] == pytest.approx(archived["p_value"])
        assert archived["engine_options"]["random_seed"] == archived["seed"]


def test_wide_residual_gate_checks_both_histograms_and_rebuilds_projection(tmp_path, capsys):
    path = ROOT / "docs/audits/vllm-current/vllm-ngram-17.json"
    result = run(capsys, "--input", str(path), "--alpha", "0.0005")
    assert result["verdict"] == "MATCHES_CORRECT"
    fine = result["cases"]["residual"]
    assert fine["paths"][4] == "AE" and fine["paths"][-1] == "HH"
    assert fine["pearson"]["df"] == 63 and fine["pearson"]["alpha"] == 0.00025
    assert fine["projected"]["pearson"]["df"] == 15
    assert fine["projected"]["counts"] == json.loads(path.read_text())["projected"]["counts"]

    # Redistribute mass within a pair. A comparison of the folded bins alone misses it.
    raw = json.loads(path.read_text())
    raw["counts"][0] += raw["counts"][4]
    raw["counts"][4] = 0
    data = tmp_path / "shift.json"
    data.write_text(json.dumps(raw))
    result = run(capsys, "--input", str(data), status=1)
    assert result["verdict"] == "DEFECT_CONFIRMED"
    assert result["cases"]["residual"]["projected"]["verdict"] == "MATCHES_CORRECT"
    assert result["cases"]["residual"]["tv_lower"] > 0
    raw["projected"]["counts"][0] += 1
    data.write_text(json.dumps(raw))
    assert main(["audit-lut", "--input", str(data)]) == 2


def test_wide_counts_do_not_alias_three_step_rng(tmp_path, capsys):
    data = tmp_path / "sparse.json"
    data.write_text(json.dumps({"vocab_size": 8, "counts": [1] * 64}))
    assert run(capsys, "--input", str(data), status=1)["verdict"] == "INCONCLUSIVE"
    assert main(["audit-lut", "--input", str(data), "--case", "rng"]) == 2
    for wrong in (True, 8.0, 12, "8"):
        data.write_text(json.dumps({"vocab_size": wrong, "counts": [1] * 64}))
        assert main(["audit-lut", "--input", str(data)]) == 2
