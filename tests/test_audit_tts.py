"""Measure arrivals in samples, wall throughput in cohorts, and trace parity separately."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pulsespec.cli import main


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def run(capsys, *args, status=0):
    assert main(["audit-tts", *args]) == status
    return json.loads(capsys.readouterr().out)


def test_paired_frames_and_stop(capsys, tmp_path):
    a = dict(id="one", tokens=[[1, 2], [3, 4]], stop="eos", ms=100)
    b = dict(a, tokens=[[1, 2], [3, 5]], ms=50)
    ref = write(tmp_path / "a", [a])
    cand = write(tmp_path / "b", [b])
    report = run(capsys, ref, cand, status=1)
    assert report["verdict"] == "DIVERGED" and "total_speedup" not in report
    diff = report["first_differences"][0]
    assert (diff["frame"], diff["book"], diff["candidate"]) == (1, 1, 5)
    assert run(capsys, ref, ref)["verdict"] == "IDENTICAL"
    assert run(capsys, ref, ref, "--deadline-ms", "100", status=1)["candidate"]["misses"] == 1
    flat = write(tmp_path / "flat", [dict(a, tokens=[1])])
    for args in ([], [ref], [flat, flat], [ref, ref, "--ttfa-ms", "100"]):
        assert main(["audit-tts", *args]) == 2


def stream(**kwargs):
    return dict(
        dict(
            id="a",
            concurrency=1,
            ms=200,
            rate=1000,
            start_ms=0,
            chunks=[[10, 100], [120, 100], [180, 50]],
        ),
        **kwargs,
    )


def test_timing_contract_and_c1_throughput(capsys, tmp_path):
    rows = [
        stream(),
        stream(id="b", start_ms=200, chunks=[[20, 250]]),
        stream(concurrency=2),
        stream(concurrency=2, id="b", chunks=[[20, 250]]),
    ]
    args = ["--streams", write(tmp_path / "streams", rows)]
    report = run(capsys, *args)
    assert report["verdict"] == "MEASURED" and report["codebooks"] == "unobserved"
    a, b = report["curve"]
    assert a["ttfa_ms"] == {"p50": 15, "p95": 20, "p99": 20}
    assert a["rtf"] == pytest.approx(0.8)
    assert a["stall_rate"] == 0.5 and a["stall_ms"] == pytest.approx(10)
    assert a["requests_per_s"] == 5 and b["requests_per_s"] == 10
    assert b["throughput_vs_c1"] == 2 and b["peak_inflight"] == 2
    assert run(capsys, *args, "--ttfa-ms", "20", status=1)["verdict"] == "SLO_MISSED"
    assert run(capsys, *args, "--max-stall-rate", "0.49", status=1)["verdict"] == "SLO_MISSED"
    assert run(capsys, *args, "--max-stall-rate", "0.5", "--ttfa-ms", "21")["verdict"] == "MEASURED"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [None],
        [stream(chunks=[])],
        [stream(chunks=[[11, 5], [1, 1]])],
        [stream(chunks=[[201, 2]])],
        [stream(rate=0)],
        [stream(chunks=[[1, True]])],
        [stream(concurrency=2)],
        [stream(ms=float("nan"))],
        [stream(), stream()],
        [stream(), stream(id="b")],
        [stream(), stream(arm="reference", id="b")],
        [stream(phase="first")],
        [stream(arm="test")],
        [stream(start_ms=-1)],
        [stream(chunks=[[1, 2, 3]])],
        [stream(chunks=[[True, 3]])],
    ],
)
def test_bad_streams(bad, tmp_path):
    assert main(["audit-tts", "--streams", write(tmp_path / "x", bad)]) == 2


def test_http_pcm_abba_replay_and_credentials(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("PULSESPEC_TTS_API_KEY", "test-only")
    monkeypatch.delenv("PULSESPEC_TTS_REFERENCE_API_KEY", raising=False)
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            assert body == dict(
                model="fixture", voice="ryan", input="private", response_format="pcm", seed=42
            )
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.send_header(
                "Content-Type", "application/json" if "error" in self.path else "audio/pcm"
            )
            self.end_headers()
            self.wfile.write(b"x" * (1 if "odd" in self.path else 4 if "diff" in self.path else 20))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            args = [
                "--input",
                "private",
                "--model",
                "fixture",
                "--voice",
                "ryan",
                "--rate",
                "1000",
                "--seed",
                "42",
                "--base-url",
            ]
            out = str(tmp_path / "times.jsonl")
            report = run(
                capsys,
                *args,
                url + "/b/v1",
                "--reference-url",
                url + "/a/v1",
                "--concurrency",
                "1",
                "2",
                "--requests",
                "2",
                "--trace-out",
                out,
            )
            assert report["verdict"] == "IDENTICAL" and report["codebooks"] == "unobserved"
            assert len(report["first_requests"]) == 2 and len(report["curve"]) == 4
            assert len(seen) == 18 and "".join(s[0][1] for s in seen[2:10]) == "aabbbbaa"
            assert {a for p, a in seen if p == "/a/v1/audio/speech"} == {None}
            assert {a for p, a in seen if p == "/b/v1/audio/speech"} == {"Bearer test-only"}
            assert all(
                row["requests"] == 4 and row["baseline_spread"] >= 0 for row in report["curve"]
            )
            assert all(row["audio_s"] == pytest.approx(0.04) for row in report["curve"])
            assert all(
                s not in (tmp_path / "times.jsonl").read_text()
                for s in ("private", "test-only", url)
            )
            assert run(capsys, "--streams", out)["curve"] == report["curve"]
            bad = run(capsys, *args, url + "/diff/v1", "--reference-url", url + "/a/v1", status=1)
            assert bad["verdict"] == "DIVERGED" and bad["pcm_mismatches"] == 2
            for path in ("/odd", "/error"):
                assert main(["audit-tts", *args, url + path]) == 2
        finally:
            server.shutdown()
            worker.join()


def test_websocket_pcm(capsys, monkeypatch):
    ws = pytest.importorskip("websockets.sync.server")
    monkeypatch.delenv("PULSESPEC_TTS_API_KEY", raising=False)

    def handle(socket):
        body = json.loads(socket.recv())
        assert body["response_format"] == "pcm"
        socket.send(b"x")
        socket.send(b"x" * 7)
        socket.send(json.dumps(dict(type="done")))

    with ws.serve(handle, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            report = run(
                capsys,
                "--ws-url",
                f"ws://127.0.0.1:{server.socket.getsockname()[1]}/speech",
                "--input",
                "test",
                "--model",
                "fixture",
                "--voice",
                "ryan",
                "--rate",
                "1000",
            )
            assert report["curve"][0]["audio_s"] == pytest.approx(0.004)
        finally:
            server.shutdown()
            thread.join()


def test_self_repeat_probe_and_sglang_stream_option(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("PULSESPEC_TTS_API_KEY", raising=False)
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            bodies.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"x" * 8 if len(bodies) < 3 else b"x" * 6 + b"ab")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            path = tmp_path / "voice.json"
            path.write_text(
                json.dumps(dict(ref_audio="opaque", x_vector_only_mode=True, stream=True))
            )
            out = tmp_path / "trace.jsonl"
            args = [
                "--base-url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--input",
                "text",
                "--model",
                "fixture",
                "--request-options",
                str(path),
                "--seed",
                "10",
                "--requests",
                "2",
            ]
            report = run(
                capsys,
                *args,
                "--check-repeat",
                "--trace-out",
                str(out),
                "--rate",
                "24000",
                status=1,
            )
            assert report["verdict"] == "DIVERGED" and report["repeat_mismatches"] == 1
            assert len(bodies) == 3 and all(
                b["stream"] is True and "voice" not in b for b in bodies
            )
            assert "opaque" not in out.read_text() and "opaque" not in json.dumps(report)
            assert (
                run(capsys, "--streams", str(out), "--check-repeat", status=1)["repeat_mismatches"]
                == 1
            )
            path.write_text(json.dumps(dict(response_format="mp3")))
            assert main(["audit-tts", *args, "--voice", "Ryan", "--rate", "24000"]) == 2
            assert len(bodies) == 3
        finally:
            server.shutdown()
            worker.join()


def test_repeat_requires_measured_digests_and_repeated_rows(tmp_path):
    for rows in (
        [stream()],
        [stream(pcm_sha256="0" * 64)],
        [stream(), stream(id="b", start_ms=200)],
    ):
        assert main(["audit-tts", "--streams", write(tmp_path / "a", rows), "--check-repeat"]) == 2
    assert (
        main(
            [
                "audit-tts",
                "--base-url",
                "http://localhost/v1",
                "--reference-url",
                "http://localhost/v1",
                "--concurrency",
                "2",
                "--requests",
                "1",
            ]
        )
        == 2
    )


def test_playout_delay_moves_stalls_without_changing_transport_or_debiting_every_gap(
    capsys, tmp_path
):
    # With immediate playback there are two 10 ms gaps. Prebuffer only once.
    trace = write(
        tmp_path / "buffer.jsonl", [stream(chunks=[[10, 20], [40, 20], [70, 20]], ms=110)]
    )
    raw = run(capsys, "--streams", trace)["curve"][0]
    assert raw["stall_ms"] == 20
    buffered = run(
        capsys, "--streams", trace, "--buffer-ms", "15", "--max-stall-rate", "0", status=1
    )
    result = buffered["curve"][0]
    assert result["ttfa_ms"] == raw["ttfa_ms"] and result["requests_per_s"] == raw["requests_per_s"]
    assert result["stall_ms"] == 5 and result["stall_rate"] == 1
    assert result["playout_ms"] == dict(p50=25, p95=25, p99=25)
    assert buffered["slo"]["buffer_ms"] == 15
    enough = run(
        capsys, "--streams", trace, "--buffer-ms", "20", "--max-stall-rate", "0", "--ttfa-ms", "11"
    )
    assert enough["curve"][0]["stall_rate"] == 0 and not enough["slo"]["missed"]
    for value in ("nan", "inf", "-1"):
        assert main(["audit-tts", "--streams", trace, "--buffer-ms", value]) == 2
