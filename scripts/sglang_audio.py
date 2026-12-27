"""Check the PulseSpec SRT plugin, fetch the Qwen3 prior, or launch a local benchmark server."""

import argparse
import hashlib
import json
import os
import shlex
import sys
import urllib.request
from pathlib import Path

from pulsespec.sglang_audio import CONFIG, AudioBudget

PRIOR_URL = (
    "https://raw.githubusercontent.com/kyoungjunpark/triage/"
    "6c5e02ea84478dc825c897f81c846356389d182d/priors/qwen3_omni_30b.npy"
)
PRIOR_SHA = "e754c56fbc0ed44955d11be137f3e4590d7239dd0c1db3897cb24a9e18b5eadd"
MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def check_plugin():
    try:
        from pulsespec_sglang import preflight
    except ImportError as e:
        raise ValueError(
            "install the independent plugin with pip install . ./plugins/sglang"
        ) from e
    print("PulseSpec audio hooks active for SGLang", preflight(), flush=True)


def fetch_prior(out):
    with urllib.request.urlopen(PRIOR_URL, timeout=60) as r:
        data = r.read(65536)
    if hashlib.sha256(data).hexdigest() != PRIOR_SHA:
        raise ValueError("unexpected Qwen3 prior checksum")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(data)
    print(out, PRIOR_SHA)


def launch(args):
    config = json.loads((args.model / "config.json").read_text())
    if config.get("model_type") != "qwen3_omni_moe":
        raise ValueError("use a local Qwen3-Omni-30B-A3B-Instruct checkpoint")
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    shards = {fname for k, fname in index["weight_map"].items() if k.startswith("thinker.")}
    if not shards or not all((args.model / name).is_file() for name in shards):
        raise ValueError("missing Thinker weights")
    env = os.environ.copy()
    env.pop(CONFIG, None)
    # The Rust frontend bypasses the tokenizer hook. Keep the two independent
    # caches explicit so a Radix ablation never masquerades as a cold encoder.
    env["SGLANG_RUST_SERVER"] = "0"
    env["SGLANG_VLM_CACHE_SIZE_MB"] = "0" if args.disable_embedding_cache else "100"
    env["SGLANG_VLM_HOST_CACHE_SIZE_MB"] = "0"
    if args.method == "native":
        if any(
            (args.trace, args.collect_features, args.policy, args.prior, args.ratio is not None)
        ):
            raise ValueError("native bypasses PulseSpec, remove all budget options")
    else:
        options = dict(method=args.method, ratio=args.ratio, collect_features=args.collect_features)
        for key in ("prior", "policy", "trace"):
            value = getattr(args, key)
            if value is not None:
                options[key] = str(value.resolve())
        budget = AudioBudget(**options)
        env[CONFIG] = json.dumps(options)
        # SRT 1.0.1 logs some plugin failures and continues. Check before exec.
        os.environ[CONFIG] = env[CONFIG]
        os.environ["SGLANG_RUST_SERVER"] = "0"
        check_plugin()
        if args.trace and not args.dry_run:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            args.trace.touch(exist_ok=False)
        print("PulseSpec", budget.namespace, options, flush=True)
    if not 0 < args.port < 65536 or not 1 <= args.max_running <= 64:
        raise ValueError("bad port or max-running")
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(args.model.resolve()),
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tp-size",
        str(args.tp_size),
        "--dtype",
        "bfloat16",
        "--mm-feature-transport",
        "cpu",
        "--max-running-requests",
        str(args.max_running),
        "--enable-cache-report",
        "--enable-metrics",
        "--context-length",
        "16384",
        "--mem-fraction-static",
        "0.85",
    ]
    if args.cpu_offload_gb < 0:
        raise ValueError("negative offload size")
    if args.cpu_offload_gb:
        command += [
            "--cpu-offload-gb",
            str(args.cpu_offload_gb),
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--attention-backend",
            "triton",
        ]
    if args.disable_radix:
        command.append("--disable-radix-cache")
    print("Embedding cache (MiB)", env["SGLANG_VLM_CACHE_SIZE_MB"], flush=True)
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        os.execve(command[0], command, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check", help="verify the installed SGLang entry point and hooks")
    sub.add_parser("prior").add_argument("--out", type=Path, required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--cpu-offload-gb", type=int, default=0)
    serve.add_argument("--tp-size", type=int, choices=(1, 2), default=2)
    serve.add_argument("--model", type=Path, required=True)
    serve.add_argument("--port", default=30000, type=int)
    serve.add_argument(
        "--method",
        choices=("native", "full", "uniform", "merge", "triage", "tetris", "adaptive"),
        default="native",
    )
    serve.add_argument("--ratio", type=float)
    serve.add_argument("--prior", type=Path)
    serve.add_argument("--policy", type=Path)
    serve.add_argument("--trace", type=Path)
    serve.add_argument("--max-running", type=int, default=16)
    serve.add_argument("--collect-features", action="store_true")
    serve.add_argument("--disable-radix", action="store_true")
    serve.add_argument("--disable-embedding-cache", action="store_true")
    serve.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "prior":
            fetch_prior(args.out)
        elif args.action == "serve":
            launch(args)
        else:
            os.environ.setdefault(CONFIG, json.dumps({"method": "full"}))
            check_plugin()
    except (ValueError, OSError, ImportError, TypeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
