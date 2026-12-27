"""Install/check the PulseSpec hooks, fetch the Qwen3 prior, or launch a local benchmark server."""

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from pulsespec.sglang_audio import CONFIG, AudioBudget

PATCH = Path(__file__).resolve().parents[1] / "patches/sglang-1.0.1.patch"
FILES = {
    "sglang/srt/managers/tokenizer_manager.py": (
        "df256c27da82c58c62626c382f9940a20f9b1be4f4b212055bc3d88936b9736a",
        "ddaf2c1694740c2149a1b6cab6654112e409f592d003d3a267c37f2186b79dc3",
    ),
    "sglang/srt/models/qwen3_omni_moe.py": (
        "307d8cb1e514400a99aff8f8bc495df1fccf39acb2aa860f8388975b9db855a5",
        "636e6a5c9116d7781a10419f183d6ff87d8ff24c6f5328a86df5e194797027f8",
    ),
}
PRIOR_URL = (
    "https://raw.githubusercontent.com/kyoungjunpark/triage/"
    "6c5e02ea84478dc825c897f81c846356389d182d/priors/qwen3_omni_30b.npy"
)
PRIOR_SHA = "e754c56fbc0ed44955d11be137f3e4590d7239dd0c1db3897cb24a9e18b5eadd"
MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def engine_root():
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ValueError("use the Python environment containing sglang==1.0.1")
    return Path(spec.origin).resolve().parents[1]


def patched(root):
    states = set()
    for path, hashes in FILES.items():
        digest = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if digest not in hashes:
            raise ValueError(f"{path} differs from pinned SGLang 1.0.1, refusing to update")
        states.add(hashes.index(digest))
    if len(states) != 1:
        raise ValueError("incomplete SGLang patch")
    return bool(states.pop())


def patch_engine(root, enable):
    """Apply in a scratch copy first. Replace files, never write through package hardlinks."""
    if patched(root) == enable:
        return
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for path in FILES:
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(root / path, stage / path)
        subprocess.run(
            ["git", "apply", *([] if enable else ["--reverse"]), str(PATCH)], cwd=stage, check=True
        )
        if patched(stage) != enable:
            raise ValueError("unexpected patch output")
        for path in FILES:
            target = root / path
            with tempfile.TemporaryDirectory(dir=target.parent) as work:
                source = Path(work) / target.name
                shutil.copy(stage / path, source)
                source.replace(target)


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
        if not patched(engine_root()):
            raise ValueError("patch this isolated SGLang environment before serving")
        options = dict(method=args.method, ratio=args.ratio, collect_features=args.collect_features)
        for key in ("prior", "policy", "trace"):
            value = getattr(args, key)
            if value is not None:
                options[key] = str(value.resolve())
        budget = AudioBudget(**options)
        env[CONFIG] = json.dumps(options)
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
        "2",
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
    if args.disable_radix:
        command.append("--disable-radix-cache")
    print("Embedding cache (MiB)", env["SGLANG_VLM_CACHE_SIZE_MB"], flush=True)
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        os.execve(command[0], command, env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("patch", "check", "revert"):
        sub.add_parser(action).add_argument(
            "--root", type=Path, help="directory containing sglang/"
        )
    sub.add_parser("prior").add_argument("--out", type=Path, required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--model", type=Path, required=True)
    serve.add_argument("--port", default=30000, type=int)
    serve.add_argument(
        "--method",
        choices=("native", "full", "uniform", "merge", "triage", "adaptive"),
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
            root = args.root or engine_root()
            if args.action != "check":
                patch_engine(root, args.action == "patch")
            print("PulseSpec hooks installed" if patched(root) else "unmodified SGLang", root)
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
