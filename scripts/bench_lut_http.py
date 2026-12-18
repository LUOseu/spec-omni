"""One loopback-only vLLM 0.11.0 HTTP canary. Stop the private server on exit."""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from pulsespec.lut import http


def metrics(base):
    with urlopen(base + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    result = {}
    for line in lines:
        if line.startswith("vllm:spec_decode_num_") and "_total{" in line:
            key = line.split("{", 1)[0]
            result[key] = result.get(key, 0) + int(float(line.rsplit(" ", 1)[-1]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4096)
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    model = "pulsespec-lut"
    base = f"http://127.0.0.1:{port}"
    spec = dict(method="ngram", num_speculative_tokens=1, prompt_lookup_min=1, prompt_lookup_max=2)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str((args.root / "target").resolve()),
        "--served-model-name",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        "64",
        "--max-num-seqs",
        "64",
        "--gpu-memory-utilization",
        "0.18",
        "--enforce-eager",
        "--dtype",
        "float16",
        "--speculative-config",
        json.dumps(spec),
    ]
    proc = subprocess.Popen(command, start_new_session=True)
    try:
        until = time.monotonic() + 240
        while proc.poll() is None and time.monotonic() < until:
            try:
                with urlopen(base + "/health", timeout=3):
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("local vLLM failed to start")
        before = metrics(base)
        result = http(base + "/v1", model, args.samples, 17, 0.001)
        after = metrics(base)
        result["metrics_delta"] = {k: n - before.get(k, 0) for k, n in after.items()}
        result["speculation"] = "see server counter delta"
        import torch
        import vllm

        result.update(
            version=vllm.__version__, hardware=torch.cuda.get_device_name(), torch=torch.__version__
        )
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if result["verdict"] != "NOT_REJECTED" or not any(
            "num_draft" in k and v > 0 for k, v in result["metrics_delta"].items()
        ):
            raise RuntimeError("canary failed or no observed draft counts")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    main()
