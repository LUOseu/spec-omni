"""Contract checks for the two-slot probe, independent of GPU availability."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from pulsespec.cli import main


def run(capsys, *args, status=0):
    assert main(["audit-ssm", *args]) == status
    return json.loads(capsys.readouterr().out)


def test_portable_and_closed_replay(capsys, tmp_path):
    fixture = tmp_path / "probe.json"
    result = run(capsys, "--export", str(fixture))
    assert result["verdict"] == "MATCHES_CORRECT" and result["source"] == "simulation"
    data = json.loads(fixture.read_text())
    assert data["format"] == "pulsespec.slot-table.v1"
    assert data["writes"]["X"] == [0, "a"]
    assert {s["kind"] for s in data["steps"]} >= {
        "partial",
        "correction",
        "eos",
        "rollback",
        "full",
        "flush",
    }
    partial = data["steps"][0]
    assert partial["block"] == "PXVW" and partial["accepted_inputs"] == 2
    assert partial["expected"] == "ad"
    assert result["checks"] == result["matched"] == len(data["steps"])
    assert main(["audit-ssm", "--export", str(fixture)]) == 2
    rows = [dict(id=s["id"], slots=s["expected"]) for s in data["steps"]]
    trace = tmp_path / "trace.jsonl"

    def write(records):
        trace.write_text("".join(json.dumps(row) + "\n" for row in records))

    write(reversed(rows))
    assert run(capsys, "--observations", str(trace))["matched"] == len(rows)
    rows[0]["slots"] = "bd"
    write(rows)
    bad = run(capsys, "--observations", str(trace), status=1)
    assert bad["differences"][0]["slot"] == 0
    assert bad["verdict"] == "DEFECT_CONFIRMED" and bad["matched"] == len(rows) - 1
    for invalid in [
        rows[:-1],
        rows + rows[:1],
        rows + [dict(id="extra", slots="ad")],
        [{"id": rows[0]["id"], "slots": "aa"}, *rows[1:]],
        [False],
    ]:
        write(invalid)
        assert main(["audit-ssm", "--observations", str(trace)]) == 2


@pytest.mark.parametrize("fault", ["drop-last", "leak-tail", "stale-flush"])
def test_negative_controls(capsys, fault):
    bad = run(capsys, "--fault", fault, status=1)
    assert bad["verdict"] == "DEFECT_CONFIRMED" and bad["source"] == "negative-control"
    assert bad["differences"][0]["kind"] == ("flush" if fault == "stale-flush" else "partial")
    assert bad["matched"] < bad["checks"]


def test_qwen_slot_model(capsys, tmp_path):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    if tf.__version__ != "5.11.0":
        pytest.skip("pinned hybrid backend")
    torch.set_num_threads(1)
    folder = tmp_path / "model"
    report = run(capsys, "--backend", "hf", "--export-model", str(folder))
    assert report["source"] == "transformers" and report["matched"] == report["checks"]
    assert report["version"] == tf.__version__
    assert main(["audit-ssm", "--export-model", str(folder)]) == 2
    model = tf.AutoModelForCausalLM.from_pretrained(folder, local_files_only=True)
    tokenizer = tf.AutoTokenizer.from_pretrained(folder, local_files_only=True)
    assert model.config.layer_types == ["linear_attention"] * 3 + ["full_attention"]
    with torch.inference_mode():
        for prefix, expected in (
            ("XVT", "d"),
            ("WYRT", "c"),
            ("WR", "b"),
            ("RT", "1"),
            ("XR", "a"),
        ):
            ids = torch.tensor([tokenizer.encode(prefix)])
            assert tokenizer.decode(ids[0]) == prefix
            assert tokenizer.decode([model(ids).logits[0, -1].argmax().item()]) == expected
        ids = torch.tensor([tokenizer.encode("SPXVWWVS")])
        generated = model.generate(ids, max_new_tokens=8, do_sample=False)
        assert tokenizer.decode(generated[0, -8:]) == "PXYRaTcE"


def test_live_lures_and_first_wrong_token(capsys, monkeypatch):
    monkeypatch.delenv("PULSESPEC_SSM_API_KEY", raising=False)
    monkeypatch.setenv("PULSESPEC_LUT_API_KEY", "wrong_key")
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert "Authorization" not in self.headers
            row = json.loads(self.rfile.read(int(self.headers["content-length"])))
            bodies.append(row)
            path = "PXYRaTcE" if row["model"] == "good" else "PXYRbTcE"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                json.dumps({"choices": [dict(text=path, finish_reason="length")]}).encode()
            )

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            args = ["--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--model"]
            report = run(capsys, *args, "good")
            assert "not attested" in report["speculation"] and report["checks"] >= 3
            assert all(b["temperature"] == 0 and b["max_tokens"] == 8 for b in bodies)
            assert len({tuple(b["prompt"]) for b in bodies}) == len(bodies)
            assert run(capsys, *args, "bad", status=1)["differences"][0]["index"] == 4
        finally:
            server.shutdown()
            worker.join()


def test_sglang_conditional_export(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    if tf.__version__ != "5.11.0":
        pytest.skip("pinned hybrid backend")
    torch.set_num_threads(1)
    directory = tmp_path / "probe"
    result = run(capsys, "--export-model", str(directory), "--conditional")
    assert result["architecture"] == "Qwen3_5ForConditionalGeneration"
    assert (
        json.loads((directory / "config.json").read_text())["text_config"][
            "full_attention_interval"
        ]
        == 4
    )
    model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(directory, local_files_only=True)
    tokenizer = tf.AutoTokenizer.from_pretrained(directory, local_files_only=True)
    ids = torch.tensor([tokenizer.encode("SPXVWWVS")])
    with torch.inference_mode():
        output = model.generate(ids, max_new_tokens=8, do_sample=False)
    assert tokenizer.decode(output[0, -8:]) == "PXYRaTcE"
    assert main(["audit-ssm", "--conditional"]) == 2
