import importlib.util
import json
import subprocess
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audio_rollouts.py"
spec = importlib.util.spec_from_file_location("audio_rollouts", SCRIPT)
rollouts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rollouts)


@pytest.mark.parametrize("outputs", [("A", "A"), ("A", "B or A"), ("B", "B")])
def test_constant_or_invalid_mask(outputs):
    rows = [dict(response=s, finish_reason="stop", answer="A", letters="AB") for s in outputs]
    scores = rollouts.rewards(rows)
    assert all(not x["active"] and x["advantage"] == 0 for x in scores)
    if outputs[1] == "B or A":
        assert not scores[1]["valid"]


def test_rollout_roundtrip(tmp_path):
    with wave.open(str(tmp_path / "a.wav"), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        file.writeframes(b"\x00\x00" * 160)
    question = dict(
        audio="a.wav",
        audio_id="audio",
        category="sound",
        task="qa",
        question="Cat?",
        answer="A",
        choices=["yes", "no"],
    )
    manifest = tmp_path / "qa.jsonl"
    manifest.write_text("".join(json.dumps(dict(question, id=str(i))) + "\n" for i in range(2)))
    out = tmp_path / "rollouts.jsonl"
    trace = tmp_path / "server.jsonl"
    trace.touch()
    seeds = set()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.path == "/v1/chat/completions"
            assert data["n"] == 1 and data["temperature"] == 0.8
            assert data["top_k"] == -1 and data["top_p"] == 1.0 and data["stream"]
            seed = data["seed"]
            entry = dict(
                rid=data["rid"],
                method="full",
                selector="full",
                ratio=1.0,
                source_tokens=9,
                kept_tokens=9,
                budget_ms=0.1,
                namespace="mock",
            )
            with lock:
                seeds.add(seed)
                with trace.open("a") as f:
                    f.write(json.dumps(entry) + "\n")
            text = "A" if seed % 2 or seed == 24 else "B"
            reason = "length" if seed == 24 else "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": reason}],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": 3, "audio_tokens": 9},
                },
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            cmd = [
                sys.executable,
                str(SCRIPT),
                "--manifest",
                str(manifest),
                "--trace",
                str(trace),
                "--out",
                str(out),
                "--port",
                str(server.server_port),
            ]
            p = subprocess.run(cmd, capture_output=True, check=True)
        finally:
            server.shutdown()
            worker.join()
    assert seeds == set(range(17, 25))
    result = json.loads(p.stdout)
    assert result["active_groups"] == 1 and result["cached_tokens"] == 24
    assert (result["valid"], result["capped"], result["reward_mean"]) == (7, 1, 0.5)
    assert result["valid_rollouts_per_s"] == pytest.approx(7 / result["wall_s"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len({r["rid"] for r in rows}) == 8
    assert [r["advantage"] for r in rows] == [0.5, -0.5, 0.5, -0.5, 0, 0, 0, 0]
    assert rows[-1]["exact_match"] and not rows[-1]["valid"]
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", str(out)], capture_output=True, check=True
    )
    assert (
        json.loads(checked.stdout)
        == json.loads(out.with_suffix(".summary.json").read_text())
        == result
    )
    for field, value in (("reward", 0), ("seed", 18), ("cached_tokens", 0), ("ttft_ms", -1)):
        with pytest.raises(ValueError):
            rollouts.audit([dict(rows[0], **{field: value}), *rows[1:]])
    with pytest.raises(ValueError, match="incomplete"):
        rollouts.audit(rows[:-1])
