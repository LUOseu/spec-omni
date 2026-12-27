"""Paired codebook traces, PCM streaming acquisition and offline SLO replay."""

import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .audit import compare_records, read_traces
from .endpoint import headers_for, post
from .stream_metrics import summarize


def _http(url, body, key, timeout):
    with post(url.rstrip("/") + "/audio/speech", body, key, timeout) as response:
        if response.headers.get_content_type() not in (
            "audio/pcm",
            "audio/raw",
            "application/octet-stream",
        ):
            raise ValueError("expected raw signed 16-bit mono PCM")
        expected = response.length
        received = 0
        while data := response.read1(65536):
            received += len(data)
            yield data
        if expected is not None and received != expected:
            raise ValueError("truncated PCM stream")


def _websocket(url, body, key, timeout):
    try:
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect
    except ImportError as e:
        raise ValueError("WebSocket transport requires the [ws] extra") from e

    headers = headers_for(url, key, websocket=True)
    try:
        with connect(
            url,
            additional_headers=headers,
            proxy=None,
            open_timeout=timeout,
            close_timeout=timeout,
            compression=None,
        ) as conn:
            conn.send(json.dumps(body))
            while True:
                data = conn.recv(timeout=timeout)
                if isinstance(data, bytes):
                    yield data
                elif json.loads(data) == {"type": "done"}:
                    return
                else:
                    raise ValueError("expected binary PCM messages and a final done event")
    except WebSocketException as e:
        raise ValueError("WebSocket stream failed or ended before done") from e


def _request(url, args, arm, concurrency, run, index, phase, origin):
    body = dict(args.options, model=args.model, input=args.input, response_format="pcm")
    if args.voice:
        body["voice"] = args.voice
    if args.seed is not None:
        body["seed"] = args.seed
    key = "PULSESPEC_TTS_API_KEY" if arm == "candidate" else "PULSESPEC_TTS_REFERENCE_API_KEY"
    transport = _websocket if url.startswith(("ws://", "wss://")) else _http
    digest = hashlib.sha256()
    chunks = []
    received = 0
    start = time.perf_counter()
    for data in transport(url, body, key, args.timeout):
        elapsed = (time.perf_counter() - start) * 1000
        whole_samples = (len(data) + received % 2) // 2
        if whole_samples:
            chunks.append([elapsed, whole_samples])
        received += len(data)
        digest.update(data)
    ms = (time.perf_counter() - start) * 1000
    if not chunks or received % 2:
        raise ValueError("empty or incomplete PCM sample")
    return dict(
        id=str(index),
        arm=arm,
        concurrency=concurrency,
        run=run,
        phase=phase,
        rate=args.rate,
        start_ms=(start - origin) * 1000,
        ms=ms,
        chunks=chunks,
        pcm_sha256=digest.hexdigest(),
    )


def _acquire(args):
    targets = {"candidate": args.ws_url or args.base_url}
    if args.reference_url:
        targets["reference"] = args.reference_url
    order = [("candidate", 0)]
    if args.reference_url:
        order = [("reference", 0), ("candidate", 0), ("candidate", 1), ("reference", 1)]
    origin = time.perf_counter()
    for arm in reversed(targets):
        yield _request(targets[arm], args, arm, 1, 0, 0, "first", origin)
    for c in args.concurrency:
        with ThreadPoolExecutor(max_workers=c) as executor:
            for arm, run in order:
                futures = [
                    executor.submit(_request, targets[arm], args, arm, c, run, i, "warm", origin)
                    for i in range(args.requests or max(args.concurrency))
                ]
                for future in futures:
                    yield future.result()


def add_parser(subs):
    parser = subs.add_parser("audit-tts", help="compare codebooks or measure streaming PCM")
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument(
        "--deadline-ms", type=float, help="strict completion budget for paired traces"
    )
    parser.add_argument("--streams", type=Path, help="replay measured stream JSONL")
    parser.add_argument("--ttfa-ms", type=float, help="strict warm time-to-first-audio budget")
    parser.add_argument(
        "--buffer-ms", type=float, help="wait this long after first audio before starting playout"
    )
    parser.add_argument(
        "--max-stall-rate", type=float, help="max fraction of warm requests with gaps"
    )
    parser.add_argument("--base-url", help="HTTP /v1 base URL for raw PCM speech")
    parser.add_argument("--ws-url", help="full WS URL for binary PCM and JSON done")
    parser.add_argument(
        "--reference-url", help="second HTTP base or WS URL for ABBA and PCM parity"
    )
    parser.add_argument("--input", help="fixed text for live requests")
    parser.add_argument(
        "--request-options", type=Path, help="extra JSON fields such as stream or ref_audio"
    )
    parser.add_argument(
        "--check-repeat",
        action="store_true",
        help="require equal PCM across all warm repeats of one fixed input",
    )
    parser.add_argument("--model")
    parser.add_argument("--voice")
    parser.add_argument("--rate", type=int, help="mono PCM sample rate in Hz")
    parser.add_argument(
        "--seed", type=int, help="fixed seed for endpoints supporting the seed extension"
    )
    parser.add_argument("--concurrency", type=int, nargs="+", help="client counts, e.g. 1 2 4 8 16")
    parser.add_argument(
        "--requests", type=int, help="requests per run, defaults to largest concurrency"
    )
    parser.add_argument("--timeout", type=float, help="socket timeout in seconds (default 120)")
    parser.add_argument("--trace-out", type=Path, help="new timings JSONL, excludes text and PCM")


def run(args):
    live = args.base_url or args.ws_url
    frames = args.reference or args.candidate
    if args.buffer_ms is not None and not 0 <= args.buffer_ms < math.inf:
        raise ValueError("use a nonnegative finite playout buffer in ms")
    if sum(map(bool, (frames, args.streams, args.base_url, args.ws_url))) != 1:
        raise ValueError("choose a trace pair, --streams, --base-url or --ws-url")
    if not live and any(
        x is not None
        for x in (
            args.input,
            args.model,
            args.voice,
            args.rate,
            args.seed,
            args.concurrency,
            args.requests,
            args.timeout,
            args.trace_out,
            args.reference_url,
            args.request_options,
        )
    ):
        raise ValueError("live options require an endpoint")
    if frames:
        if (
            not args.candidate
            or args.ttfa_ms is not None
            or args.max_stall_rate is not None
            or args.buffer_ms is not None
            or args.check_repeat
        ):
            raise ValueError("provide two codebook files without streaming budgets")
        a, b = read_traces(args.reference), read_traces(args.candidate)
        if not all(isinstance(row["tokens"][0], list) for side in (a, b) for row in side.values()):
            raise ValueError("audit-tts requires frames x codebooks")
        return compare_records(a, b, args.deadline_ms)
    if (
        args.deadline_ms is not None
        or (args.ttfa_ms is not None and not 0 < args.ttfa_ms < math.inf)
        or (args.max_stall_rate is not None and not 0 <= args.max_stall_rate <= 1)
    ):
        raise ValueError("provide a positive finite TTFA limit or a stall fraction in [0,1]")
    if args.streams:
        with args.streams.open(encoding="utf-8") as file:
            return summarize(
                (json.loads(line) for line in file),
                args.ttfa_ms,
                args.max_stall_rate,
                args.check_repeat,
                buffer_ms=args.buffer_ms,
            )
    args.options = (
        json.loads(args.request_options.read_text(encoding="utf-8")) if args.request_options else {}
    )
    if (
        not isinstance(args.options, dict)
        or {"model", "voice", "input", "seed", "response_format"} & args.options.keys()
    ):
        raise ValueError(
            "use an options object without model, voice, input, seed or response_format"
        )
    json.dumps(args.options, allow_nan=False)
    args.concurrency = args.concurrency or [1]
    args.timeout = 120 if args.timeout is None else args.timeout
    if (
        not all(x and x.strip() for x in (args.model, args.input))
        or not ((args.voice and args.voice.strip()) or args.options.get("ref_audio"))
        or not args.rate
        or args.rate < 1
        or not 0 < args.timeout < math.inf
        or not all(1 <= n <= 64 for n in args.concurrency)
        or len(set(args.concurrency)) != len(args.concurrency)
        or (args.requests is not None and args.requests < max(args.concurrency))
    ):
        raise ValueError(
            "need model, voice, input, rate, unique c1..64 and requests >= max concurrency"
        )
    if (
        args.check_repeat
        and not args.reference_url
        and (args.requests or max(args.concurrency)) < 2
    ):
        raise ValueError("--check-repeat needs at least two warm requests")
    headers_for(live, "PULSESPEC_TTS_API_KEY", websocket=bool(args.ws_url))
    if args.reference_url:
        headers_for(
            args.reference_url,
            "PULSESPEC_TTS_REFERENCE_API_KEY",
            websocket=args.reference_url.startswith(("ws://", "wss://")),
        )
    if args.trace_out and args.trace_out.exists():
        raise ValueError("use a new trace output path")
    rows = list(_acquire(args))
    report = summarize(
        rows, args.ttfa_ms, args.max_stall_rate, args.check_repeat, buffer_ms=args.buffer_ms
    )
    if args.trace_out:
        with args.trace_out.open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, allow_nan=False) + "\n")
    return report
