import base64
import json
import subprocess
import sys
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from pulsespec import audio_bench as bench


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def manifest(tmp_path):
    with wave.open(str(tmp_path / "short.wav"), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        file.writeframes(b"\x00\x00" * 160)
    qa = dict(
        audio="short.wav",
        audio_id="clip",
        category="speech",
        task="qa",
        question="What animal?",
        choices=["cat", "dog"],
        answer="A",
    )
    return write_jsonl(
        tmp_path / "input.jsonl",
        [
            dict(qa, id="q1"),
            dict(qa, id="q2", question="What was missing?", answer="B"),
            dict(qa, id="q3", audio_id="second"),
            dict(
                audio="short.wav",
                id="a1",
                audio_id="third",
                category="clean",
                task="asr",
                question="Transcribe.",
                answer="Hello, big world!",
            ),
        ],
    )


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.delenv("PULSESPEC_AUDIO_API_KEY", raising=False)
    trace = tmp_path / "trace.jsonl"
    requests = []
    state = {"method": "full", "ratio": 1.0, "error": False}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            assert "Authorization" not in self.headers
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                requests.append(body)
                if state["error"]:
                    self.send_error(503)
                    return
                method, ratio = state["method"], state["ratio"]
                entry = dict(
                    rid=body["rid"],
                    method=method,
                    selector="triage" if method == "adaptive" else method,
                    ratio=ratio,
                    source_tokens=20,
                    kept_tokens=int(20 * ratio),
                    features=list(range(8)),
                    budget_ms=0.1,
                    namespace="test",
                )
                if method == "adaptive":
                    entry.update(
                        policy_format=bench.BANDIT_FORMAT,
                        action_probabilities=[0.6, 0.1, 0.3],
                        confidence_threshold=0.55,
                    )
                with trace.open("a") as file:
                    file.write(json.dumps(entry) + "\n")
            text = body["messages"][0]["content"][1]["text"]
            answer = "Hello world" if text == "Transcribe." else "A"
            usage = dict(
                prompt_tokens=22 + entry["kept_tokens"],
                completion_tokens=2,
                prompt_tokens_details=dict(cached_tokens=4, audio_tokens=entry["kept_tokens"]),
            )
            chunks = [
                {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
                {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]},
                {"choices": [], "usage": usage},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        worker = threading.Thread(target=httpd.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_port}/v1", requests, trace, state
        finally:
            httpd.shutdown()
            worker.join()


def test_audio_manifest_validation(manifest):
    rows = read_jsonl(manifest)
    for invalid in (
        {"answer": "D"},
        {"id": "q2"},
        {"choices": "A B"},
        {"features": [1]},
        {"audio": "missing.wav"},
        {"features": [float("inf")] * 8},
    ):
        write_jsonl(manifest, [dict(rows[0], **invalid), rows[1]])
        with pytest.raises(ValueError):
            bench.read_manifest(manifest)
    write_jsonl(manifest, [])
    with pytest.raises(ValueError, match="empty"):
        bench.read_manifest(manifest)


def test_scoring_and_token_timing(monkeypatch):
    assert bench.score("qa", "A", " Answer: (a). ") == {"correct": True}
    assert not bench.score("qa", "A", "A or B")["correct"]
    assert bench.score("asr", "It's a cat.", "it’s dog!") == {"words": 3, "edits": 2}
    assert bench.score("asr", "cat", "one two three") == {"words": 1, "edits": 3}
    now = [0]
    monkeypatch.setattr(bench.time, "perf_counter", lambda: now[0])

    def events():
        for line in (
            b'data: {"choices":[{"delta":{"content":""}}]}',
            b"",
            b'data: {"choices":[{"delta":{"content":"A"},"finish_reason":"length"}]}',
            b"data: [DONE]",
        ):
            now[0] += 1
            yield line

    result = bench._stream(events(), 0)
    assert result["ttft_ms"] == 3000 and result["cached_tokens"] is None
    assert result["finish_reason"] == "length"
    with pytest.raises(ValueError, match="DONE"):
        bench._stream(list(events())[:-1], 0)
    with pytest.raises(ValueError, match="error"):
        bench._stream([b'data: {"error":"aborted"}'], 0)
    with pytest.raises(ValueError, match="cached_tokens"):
        bench._usage({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 11}})


def test_audio_http_pair_and_telemetry(tmp_path, manifest, server):
    base, requests, trace, state = server
    rows = bench.read_manifest(manifest)
    left, right = tmp_path / "base.jsonl", tmp_path / "adaptive.jsonl"
    summary = bench.benchmark(rows, left, base_url=base, trace=trace, concurrency=2)
    assert summary["usage"]["prompt_tokens"] == 168
    assert summary["usage"]["cached_tokens"] == 16
    assert summary["usage"]["actual_keep_ratio"] == 1
    assert summary["accuracy"] == 2 / 3 and summary["wer"] == 1 / 3
    assert summary["accuracy_ci95"] == [0.5, 1.0] and summary["wer_ci95"] is None
    assert summary["by_phase"]["first"]["requests"] == 3
    assert summary["by_phase"]["followup"]["requests"] == 1
    assert summary["correct_per_s"] == 2 / summary["wall_s"]
    assert all(r["stream_options"] == {"include_usage": True} for r in requests)
    assert {r["max_tokens"] for r in requests} == {16, 512}
    content = requests[0]["messages"][0]["content"]
    assert content[0]["type"] == "input_audio" and content[1]["type"] == "text"
    assert base64.b64decode(content[0]["input_audio"]["data"]) == rows[0]["audio"].read_bytes()
    assert len({r["rid"] for r in requests}) == 4
    records = read_jsonl(left)
    assert all(r["features"] == list(range(8)) and r["trace"]["rid"] == r["rid"] for r in records)
    assert all(0 < r["ttft_ms"] <= r["e2e_ms"] for r in records)
    state.update(method="adaptive", ratio=0.5)
    result = bench.benchmark(
        rows, right, base_url=base, trace=trace, concurrency=2, method="adaptive"
    )
    assert result["usage"]["actual_keep_ratio"] == 0.5 and result["ratio"] is None
    assert result["usage"]["budget_counts"]["0.5"] == 4
    assert result["usage"]["low_confidence_fallbacks"] == 0
    report = bench.compare_runs(left, right)
    assert report["accuracy_delta_ci95"] == [0, 0] and report["wer_delta"] == 0
    original = read_jsonl(right)

    def changed(**kw):
        write_jsonl(right, [dict(original[0], **kw), *original[1:]])

    for field in ("prompt_sha256", "audio_sha256", "model", "max_tokens"):
        changed(**{field: "tampered"})
        with pytest.raises(ValueError, match=field):
            bench.compare_runs(left, right)
    changed(completion_tokens=10)
    with pytest.raises(ValueError, match="completion_tokens"):
        bench.compare_runs(left, right)
    changed(trace={**original[0]["trace"], "confidence_threshold": 0.75})
    with pytest.raises(ValueError, match="bandit action"):
        bench.compare_runs(left, right)
    changed(trace={**original[0]["trace"], "action_probabilities": [0.2, 0.1, 0.3]})
    with pytest.raises(ValueError, match="distribution"):
        bench.compare_runs(left, right)
    changed(trace={**original[0]["trace"], "kept_tokens": 19})
    with pytest.raises(ValueError, match="count"):
        bench.compare_runs(left, right)
    changed(trace={**original[0]["trace"], "source_tokens": 22, "kept_tokens": 11})
    with pytest.raises(ValueError, match="audio usage"):
        bench.compare_runs(left, right)
    changed(prompt_tokens=31, usage={**original[0]["usage"], "prompt_tokens": 31})
    with pytest.raises(ValueError, match="text token"):
        bench.compare_runs(left, right)
    write_jsonl(right, original[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        bench.compare_runs(left, right)


def test_order_and_failure_handling(tmp_path, manifest, server):
    base, _, trace, state = server
    rows = bench.read_manifest(manifest)

    def worker(row, phase, ordinal):
        return row["id"]

    assert list(bench._schedule(rows, "grouped", 1, worker)) == ["q1", "q2", "q3", "a1"]
    assert list(bench._schedule(rows, "interleaved", 1, worker)) == ["q1", "q3", "a1", "q2"]
    out = tmp_path / "raw.jsonl"
    with pytest.raises(ValueError, match="combination"):
        bench.benchmark(rows, out, base_url=base, method="full", ratio=0.5)
    with pytest.raises(ValueError, match="method mismatch"):
        bench.benchmark(rows[:1], out, base_url=base, trace=trace, method="merge", ratio=0.5)
    assert "trace" not in read_jsonl(out)[0]
    with pytest.raises(FileExistsError):
        bench.benchmark(rows, out, base_url=base)
    with pytest.raises(ValueError, match="features conflict"):
        bench.benchmark(
            [dict(rows[0], features=[0] * 8)], tmp_path / "features", base_url=base, trace=trace
        )
    state["error"] = True
    failed = tmp_path / "failed.jsonl"
    summary = bench.benchmark(rows[:1], failed, base_url=base)
    assert summary["failed"] == 1 and summary["correct_per_s"] is None
    assert "503" in read_jsonl(failed)[0]["error"]
    with pytest.raises(ValueError, match="failed"):
        bench.compare_runs(out, failed)


def test_parallel_across_clips_but_serial_within(manifest):
    rows = bench.read_manifest(manifest)
    rendezvous = threading.Barrier(2, timeout=3)
    completed = threading.Event()

    def worker(row, phase, ordinal):
        if ordinal < 2:
            rendezvous.wait()
        if row["id"] == "q1":
            completed.set()
        if phase == "followup":
            assert row["id"] == "q2" and completed.is_set()
        return row["id"]

    assert sorted(bench._schedule(rows, "interleaved", 2, worker)) == ["a1", "q1", "q2", "q3"]


def test_native_vs_full_cli(tmp_path, manifest, server):
    base, _, trace, _ = server
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    native, full = tmp_path / "native.jsonl", tmp_path / "full.jsonl"
    command = [
        sys.executable,
        str(scripts / "bench_audio.py"),
        "--manifest",
        str(manifest),
        "--base-url",
        base,
    ]
    for method, out, extra in (("native", native, []), ("full", full, ["--trace", str(trace)])):
        run = subprocess.run(
            [*command, "--method", method, "--out", str(out), *extra],
            check=True,
            capture_output=True,
        )
        assert json.loads(run.stdout)["requests"] == 4
        assert out.with_suffix(".summary.json").exists()
    compare = [
        sys.executable,
        str(scripts / "compare_audio.py"),
        str(native),
        str(full),
        "--require-exact",
    ]
    report = json.loads(subprocess.run(compare, capture_output=True, check=True).stdout)
    assert report["matching_text_and_stop"] == 4
    rows = read_jsonl(full)
    rows[0]["finish_reason"] = "length"
    write_jsonl(full, rows)
    diff = subprocess.run(compare, capture_output=True, check=False)
    assert diff.returncode == 1
    assert json.loads(diff.stdout)["changed_ids"] == [rows[0]["id"]]
