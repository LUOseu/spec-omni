"""One private SGLang server per policy and repetition, with cache flushes between workloads."""

import argparse
import gzip
import hashlib
import http.client
import json
import os
import signal
import socket
import sys
import time
import wave
from pathlib import Path
from tempfile import mkdtemp

from pulsespec import audio_bench, audio_matrix, gpu_probe

LAUNCHER = Path(__file__).with_name("sglang_audio.py")


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(rows):
    """Verify all exported WAV bytes and return only their hashes and sample counts."""
    clips = {}
    for path, key in {(r["audio"], r["audio_id"]) for r in rows}:
        if digest(path) != key:
            raise ValueError("recording differs from manifest")
        with wave.open(str(path), "rb") as wav:
            clips[key] = wav.getnframes()
    return dict(sorted(clips.items()))


def flush(port):
    """SRT 1.0.1 resets radix, KV pools and encoder embeddings in the scheduler."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request("POST", "/flush_cache?timeout=30")
        response = conn.getresponse()
        if response.status != 200 or not response.read().startswith(b"Cache flushed."):
            raise RuntimeError("server did not confirm an idle cache flush")
    finally:
        conn.close()


def wait_ready(port, monitor):
    while time.monotonic() - monitor.start < 1600:
        monitor.check()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return time.monotonic() - monitor.start
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(2)
    raise RuntimeError("server startup timed out")


def launch(args, run, port, trace):
    cmd = [
        sys.executable,
        str(LAUNCHER),
        "serve",
        "--model",
        str(args.model),
        "--tp-size",
        "1",
        "--port",
        str(port),
        "--method",
        run["method"],
        "--cpu-offload-gb",
        str(args.cpu_offload_gb),
        "--max-running",
        "16",
    ]
    if run["method"] != "native":
        cmd += ["--trace", str(trace)]
    if run["ratio"] is not None:
        cmd += ["--ratio", str(run["ratio"])]
    if run["method"] == "triage":
        cmd += ["--prior", str(args.prior)]
    return cmd


def cohorts(method, workloads):
    warm, curve, quality = workloads
    # Native 1.0.1 does not reliably pack heterogeneous clip widths. Check
    # admission once, then use the same per-clip encoder in all measured arms.
    groups = [("warmup", warm, 1), ("c1", curve, 1)]
    if method != "native":
        groups.extend((f"c{level}", curve, level) for level in audio_matrix.LEVELS[1:])
        groups.append(("quality", quality, 16))
    return groups


def execute(args, run, workloads):
    name = run["name"]
    # Leave failed attempts intact. Only a closed, successful run gets its canonical name.
    out = Path(mkdtemp(prefix=f"attempt-{name}-", dir=args.out))
    trace = out / "trace.jsonl" if run["method"] != "native" else None
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = launch(args, run, port, trace)
    groups = cohorts(run["method"], workloads)
    with gpu_probe.server(command, out, args.gpu, os.environ, minimum=46000) as monitor:
        start = wait_ready(port, monitor)
        print(f"{name} ready in {start:.2f} s", flush=True)
        write(out / "startup.json", dict(ready_s=start))
        for phase, rows, concurrency in groups:
            monitor.check()
            monitor.phase = "reset"
            flush(port)
            monitor.phase = phase
            path = out / (phase + ".jsonl")
            summary = audio_bench.benchmark(
                rows,
                path,
                base_url=f"http://127.0.0.1:{port}/v1",
                method=run["method"],
                ratio=run["ratio"],
                concurrency=concurrency,
                order="grouped",
                trace=trace,
            )
            monitor.phase = "validation"
            monitor.check()
            if summary["failed"]:
                raise RuntimeError(f"request failures during {name}/{phase}, inspect {path}")
            records = list(audio_bench.read_run(path).values())
            summary["peak_inflight"] = audio_matrix.peak(records)
            write(out / (phase + ".summary.json"), summary)
            print(
                name,
                phase,
                summary["peak_inflight"],
                summary["accuracy"],
                round(summary["ttft"]["p50_ms"]),
                flush=True,
            )
    if name == "full-1":
        comparison = audio_bench.compare_runs(args.out / "native/c1.jsonl", out / "c1.jsonl")
        write(out / "native-parity.json", comparison)
        if comparison["changed_ids"] or comparison["candidate"]["capped"]:
            raise RuntimeError("native and full c1 controls did not pass")
    files = [out / (phase + ".jsonl") for phase, _, _ in groups]
    files.extend([out / "device.jsonl", out / "startup.json"])
    write(out / "completed.json", {p.name: digest(p) for p in files})
    out.rename(args.out / name)


def check_completed(path):
    expected = {"startup.json", "device.jsonl", "warmup.jsonl", "c1.jsonl"}
    if path.name != "native":
        expected.add("quality.jsonl")
        expected.update(f"c{n}.jsonl" for n in audio_matrix.LEVELS[1:])
    if json.loads((path / "completed.json").read_text()) != {
        file: digest(path / file) for file in expected
    }:
        raise ValueError(f"{path} contains changed or missing evidence")


def pack_launch(path, out):
    """Export the original response and sampler records, never the environment or server logs."""
    check_completed(path)

    def rows(name):
        return [json.loads(line) for line in (path / f"{name}.jsonl").read_text().splitlines()]

    keys = ["warmup", "c1"]
    if path.name != "native":
        keys += [f"c{level}" for level in audio_matrix.LEVELS[1:]] + ["quality"]
    data = dict(
        name=path.name,
        ready_s=json.loads((path / "startup.json").read_text())["ready_s"],
        device=rows("device"),
        cohorts={name: rows(name) for name in keys},
    )
    with (
        out.open("xb") as file,
        gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0) as compressed,
    ):
        compressed.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--archive", type=Path, help="package completed records without launching servers"
    )
    parser.add_argument("--resume", action="store_true", help="skip completed, verified launches")
    parser.add_argument("--dataset", choices=("race", "mmau"), required=True)
    parser.add_argument("--gpu", type=int, required=True, help="physical GPU index")
    parser.add_argument("--cpu-offload-gb", type=int, default=0)
    for name in ("model", "prior", "out", "manifest", "warmup"):
        parser.add_argument("--" + name, type=Path, required=name != "warmup")
    args = parser.parse_args()
    if args.gpu < 0 or args.cpu_offload_gb < 0 or (args.dataset == "mmau") != bool(args.warmup):
        parser.error("check GPU and offload value and provide --warmup only with MMAU")
    plan = dict(
        dataset=args.dataset,
        runs=audio_matrix.plan(),
        levels=list(audio_matrix.LEVELS),
        cpu_offload_gb=args.cpu_offload_gb,
        quality_concurrency=16,
        native_concurrency=1,
        cache="on, flushed between runs",
    )
    if args.archive and (args.execute or args.resume):
        parser.error("archive a completed run separately from collection")
    if not args.execute and not args.archive:
        print(json.dumps(plan, indent=2))
        return
    rows = audio_bench.read_manifest(args.manifest)
    warmup = audio_bench.read_manifest(args.warmup) if args.warmup else None
    workloads = audio_matrix.workloads(args.dataset, rows, warmup)
    lengths = inventory([*workloads[0], *workloads[2]])
    plan.update(
        manifest=digest(args.manifest),
        warmup=digest(args.warmup) if args.warmup else None,
        model_config=digest(args.model / "config.json"),
        prior=digest(args.prior),
        gpu=args.gpu,
        records=[len(group) for group in workloads],
    )
    if args.resume or args.archive:
        if json.loads((args.out / "plan.json").read_text()) != plan:
            parser.error("plan differs from the original run")
    else:
        args.out.mkdir(exist_ok=False, parents=True)
        write(args.out / "plan.json", plan)
    if args.archive:
        args.archive.mkdir(exist_ok=False, parents=True)
        del plan["gpu"]
        write(args.archive / "protocol.json", dict(**plan, samples=lengths))
        for run in plan["runs"]:
            name = run["name"]
            pack_launch(args.out / name, args.archive / f"{name}.json.gz")
        return

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    os.environ.pop("PULSESPEC_AUDIO_API_KEY", None)
    for i, run in enumerate(plan["runs"], 1):
        output = args.out / run["name"]
        if args.resume and output.exists():
            check_completed(output)
            continue
        if i > 1:
            time.sleep(3)
        print(f"[{i}/{len(plan['runs'])}] {run['name']}", flush=True)
        execute(args, run, workloads)


if __name__ == "__main__":
    main()
