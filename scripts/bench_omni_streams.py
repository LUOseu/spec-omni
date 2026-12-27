"""Measure Qwen3-TTS HTTP PCM repeatability across four private SGLang-Omni servers."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import signal
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from pulsespec import audit_tts, gpu_probe
from pulsespec.stream_metrics import summarize

BUILDS = ("a1", "b1", "b2", "a2")
MODES = ("stream1", "single1", "single2", "stream2")
LEVELS = (1, 2, 4, 8, 16)
TEXT = "The last train leaves at nine."


def ready(log):
    status = re.search(r"Server ready for .* in ([\d.]+) s .*pipeline=([\d.]+) s", log)
    warm = re.search(r"Server warmup of .*GC freeze completed in ([\d.]+) s", log)
    if status and warm:
        return dict(ready_s=float(status[1]), pipeline_s=float(status[2]), warmup_s=float(warm[1]))


def write(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def measure(out, model, port, monitor):
    url = f"http://127.0.0.1:{port}/v1"

    def options(stream):
        return SimpleNamespace(
            base_url=url,
            ws_url=None,
            reference_url=None,
            model=str(model),
            voice="Ryan",
            input=TEXT,
            seed=17,
            rate=24000,
            timeout=150,
            requests=16,
            concurrency=LEVELS,
            options=dict(stream=stream, language="English", max_new_tokens=96),
        )

    monitor.phase = "primer"
    primer = []
    for stream in (True, False):
        monitor.check()
        primer.append(
            audit_tts._request(
                url, options(stream), "candidate", 1, 0, 0, "first", time.perf_counter()
            )
        )
    write(out / "primer.json", primer)
    for mode in MODES:
        monitor.phase = mode
        monitor.check()
        print(out.name, mode, flush=True)
        args = options(mode.startswith("stream"))
        with (out / f"{mode}.jsonl").open("x", encoding="utf-8") as file:
            rows = []
            for row in audit_tts._acquire(args):
                monitor.check()
                file.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
        report = summarize(rows, check_repeat=True)
        print(report["verdict"], report["repeat_mismatches"], flush=True)
        write(out / f"{mode}.json", report)


def run(args, label, directory):
    out = args.out / label
    out.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = out / "config.yaml"
    # JSON is a YAML subset. Encode the path to avoid interpolation into configuration keys.
    write(
        config,
        dict(
            config_cls="Qwen3TTSPipelineConfig",
            model_path=str(args.model),
            stages=dict(
                tts_engine=dict(
                    engine=dict(
                        attention_backend="triton",
                        max_running_requests=16,
                        cuda_graph_max_bs=16,
                        cuda_graph_bs=LEVELS,
                    )
                )
            ),
            enable_deterministic_inference=True,
        ),
    )
    env = dict(os.environ, HF_HUB_OFFLINE="1", SGLANG_SKIP_CUDA_GRAPH_CAPTURE="0")
    env["PYTHONPATH"] = os.pathsep.join([str(directory), *filter(None, [env.get("PYTHONPATH")])])
    command = [
        str(Path(sys.executable).with_name("sgl-omni")),
        "serve",
        "--config",
        str(config),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    with gpu_probe.server(command, out, args.gpu, env, minimum=15000) as monitor:
        while time.monotonic() - monitor.start < 900:
            monitor.check()
            metrics = ready((out / "server.log").read_text(errors="replace"))
            if metrics:
                write(
                    out / "startup.json",
                    dict(**metrics, observed_s=time.monotonic() - monitor.start),
                )
                break
            time.sleep(1)
        else:
            raise TimeoutError("service warmup timed out")
        measure(out, args.model, port, monitor)


def inventory(directory):
    package = directory / "sglang_omni"
    if not (package / "__init__.py").is_file():
        raise ValueError("expected a directory containing the sglang_omni package")
    return {
        p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in package.rglob("*.py")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="run this plan on an idle GPU")
    parser.add_argument("--gpu", type=int, required=True, help="physical GPU index")
    parser.add_argument("--model", type=Path, required=True, help="local 1.7B CustomVoice")
    parser.add_argument("--candidate", type=Path, required=True, help="parent of modified package")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = dict(builds=BUILDS, modes=MODES, concurrency=LEVELS, requests=16, seed=17, text=TEXT)
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    args.model = args.model.resolve()
    if not (args.model / "config.json").is_file() or args.gpu < 0:
        parser.error("check model path and GPU index")
    spec = importlib.util.find_spec("sglang_omni")
    if not spec or not spec.origin:
        parser.error("use the Python environment that runs sgl-omni")
    directories = {"a": Path(spec.origin).resolve().parents[1], "b": args.candidate.resolve()}
    a, b = [inventory(path) for path in directories.values()]
    if a.keys() != b.keys() or a == b:
        parser.error("expected a modified copy of the installed package with the same files")
    plan["changed"] = {name: [a[name], b[name]] for name in sorted(a) if a[name] != b[name]}
    args.out.mkdir(exist_ok=False, parents=True)
    write(args.out / "plan.json", plan)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    os.environ.pop("PULSESPEC_TTS_API_KEY", None)
    for index, label in enumerate(BUILDS):
        if index:
            time.sleep(3)
        print("Starting", label, flush=True)
        run(args, label, directories[label[0]])


if __name__ == "__main__":
    main()
