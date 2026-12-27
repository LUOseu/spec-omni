import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from pulsespec.lut import histogram, http, matrix, path_law


def test_law():
    p = path_law()
    assert len(p) == 16 and sum(p) == pytest.approx(1)
    assert sum(p[0:4]) == pytest.approx(0.534446645388523)
    assert matrix()[1] == [-2, 0, -1, -1]
    assert matrix(True)[0] == [-2, -1, -1, 0]
    assert histogram([[0, 1], [0, 1], [3, 3]]) == [0, 2] + [0] * 13 + [1]
    for bad in [[0], [1, 4], [True, 1]]:
        with pytest.raises(ValueError):
            histogram([bad])


def test_lookup_tensors(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pulsespec.lut import export

    export(tmp_path)
    for role in ["target", "draft"]:
        tok = AutoTokenizer.from_pretrained(tmp_path / role, local_files_only=True)
        assert tok.encode("ABCD") == [0, 1, 2, 3]
        assert tok.decode([1, 0]) == "BA"
        m = AutoModelForCausalLM.from_pretrained(tmp_path / role, local_files_only=True)
        assert torch.equal(
            m(torch.arange(4)[None]).logits[0], torch.tensor(matrix(role == "draft"))
        )
    with pytest.raises(ValueError):
        export(tmp_path)


@pytest.mark.parametrize("bad", [False, True])
def test_http(monkeypatch, bad):
    monkeypatch.delenv("PULSESPEC_LUT_API_KEY", raising=False)
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            bodies.append(body)
            assert self.path == "/v1/completions"
            assert "Authorization" not in self.headers
            answer = {
                "choices": [{"text": "AZ" if bad else "AB", "finish_reason": "length"}] * body["n"]
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:

            def check():
                return http(
                    f"http://127.0.0.1:{server.server_port}/v1", "test", 2048, 42, 0.001, 128
                )

            if bad:
                with pytest.raises(ValueError):
                    check()
            else:
                assert check()["verdict"] == "REJECT"
                assert all(b["prompt"][-1] == 0 for b in bodies)
                assert len({b["seed"] for b in bodies}) == 16
        finally:
            server.shutdown()
            worker.join()


def test_eight_symbol_paths_collapse_exactly_and_detect_hidden_drift():
    from pulsespec.lut import paired_report

    full = path_law(width=8)
    assert len(full) == 64 and min(full) * 4096 >= 5
    assert sum(full) == pytest.approx(1.0)
    for i in range(4):
        for j in range(4):
            copies = [full[8 * (i + 4 * a) + j + 4 * b] for a in range(2) for b in range(2)]
            assert copies == pytest.approx([path_law()[i * 4 + j] / 4] * 4)
    assert matrix(width=8)[5] == matrix()[1] * 2
    assert histogram([[7, 7]], width=8) == [0] * 63 + [1]
    counts = [round(65536 * p) for p in full]
    good = paired_report(counts, 0.0005)
    assert good["verdict"] == good["projected"]["verdict"] == "NOT_REJECTED"
    assert good["alpha"] == good["projected"]["alpha"] == 0.00025
    counts[0] += counts[4]
    counts[4] = 0
    bad = paired_report(counts, 0.0005)
    assert bad["verdict"] == "REJECT" and bad["projected"] == good["projected"]
    for width in (0, 5, True):
        with pytest.raises(ValueError):
            matrix(width=width)


def test_eight_token_export_is_a_real_lookup_not_unreachable_padding(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pulsespec.lut import export

    with pytest.raises(ValueError):
        export(tmp_path, width=8, narrow=True)
    metadata = export(tmp_path, width=8)
    assert metadata["alphabet"] == metadata["draft_alphabet"] == "ABCDEFGH"
    for role in ("target", "draft"):
        model = AutoModelForCausalLM.from_pretrained(tmp_path / role, local_files_only=True)
        tok = AutoTokenizer.from_pretrained(tmp_path / role, local_files_only=True)
        assert tok.encode("ABCDEFGH") == list(range(8))
        logits = model(torch.arange(8)[None]).logits[0]
        assert torch.equal(logits, torch.tensor(matrix(role == "draft", width=8)))
        assert torch.all(logits.softmax(-1) > 0)
