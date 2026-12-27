"""Measure three-token path laws on private llama.cpp servers, with counter deltas."""

import argparse
import json
import os
import platform
import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from pulsespec.audit_lut import run
from pulsespec.provenance import fingerprint

COUNTERS = {
    "llamacpp:spec_decode_num_drafts_total": "drafts",
    "llamacpp:spec_decode_num_draft_tokens_total": "proposed",
    "llamacpp:spec_decode_num_accepted_tokens_total": "accepted",
    "llamacpp:tokens_predicted_total": "generated",
}


def counters(text):
    result = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key in COUNTERS:
            n = float(value)
            if not n.is_integer() or n < 0 or COUNTERS[key] in result:
                raise ValueError(f"invalid counter {key}")
            result[COUNTERS[key]] = int(n)
    if set(result) != set(COUNTERS.values()):
        raise ValueError("missing llama.cpp counters")
    return result


def get(base, route, token):
    request = Request(base + route, headers={"Authorization": "Bearer " + token})
    with urlopen(request, timeout=5) as response:
        return response.read().decode()


def options(root, arm):
    if arm == "ar":
        return ["--spec-type", "none"]
    common = ["--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]
    if arm == "draft":
        return [
            "--spec-type",
            "draft-simple",
            "-md",
            str(root / "draft.gguf"),
            "--spec-draft-ngl",
            "0",
            *common,
        ]
    return [
        "--spec-type",
        "ngram-simple",
        "--spec-ngram-simple-size-n",
        "1",
        "--spec-ngram-simple-size-m",
        "1",
        *common,
    ]


@contextmanager
def serve(args, arm):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        str(args.server),
        "-m",
        str(args.root / "target.gguf"),
        "-ngl",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-a",
        "pulsespec-lut",
        "-np",
        str(args.batch),
        "-c",
        str(256 * args.batch),
        "-t",
        "2",
        "--top-k",
        "0",
        "--top-p",
        "1.0",
        "--min-p",
        "0",
        "--repeat-penalty",
        "1.0",
        "--metrics",
        "--no-webui",
        "--no-warmup",
        "--no-jinja",
        "-lv",
        "1",
        *options(args.root, arm),
    ]
    token = secrets.token_urlsafe(24)
    base = f"http://127.0.0.1:{port}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env["LLAMA_API_KEY"] = token
    proc = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL)
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise ValueError(f"llama-server stopped during {arm} startup")
            try:
                get(base, "/health", token)
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError("llama-server startup")
        with patch.dict(os.environ, PULSESPEC_LUT_API_KEY=token):
            yield base, token
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def measure(args, arm, seed, base, token):
    before = counters(get(base, "/metrics", token))
    # With max_tokens=2 this server has no room for a proposal and bonus.
    probe = argparse.Namespace(
        input=None,
        case=["rng"],
        seed=seed,
        base_url=base + "/v1",
        model="pulsespec-lut",
        batch=args.batch,
        negative_control=False,
        samples=args.samples,
        alpha=0.001 / (3 * len(args.seeds)),
    )
    result = run(probe)["cases"]["rng"]
    after = counters(get(base, "/metrics", token))
    delta = {k: v - before[k] for k, v in after.items()}
    active = delta["drafts"] > 0 and delta["proposed"] > 0
    if (
        any(x < 0 for x in delta.values())
        or delta["accepted"] > delta["proposed"]
        or delta["generated"] != args.samples * 3
        or (arm != "ar") != active
    ):
        raise ValueError(f"unexpected {arm} coverage {delta}")
    return dict(
        arm=arm,
        seed=seed,
        counts=result["counts"],
        metrics=delta,
        verdict=result["verdict"],
        tv_lower=result["tv_lower"],
        pearson=result["pearson"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 41, 97])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--samples", type=int, default=4096)
    args = parser.parse_args()
    if args.out.exists() or len(set(args.seeds)) != len(args.seeds) or not 1 <= args.batch <= 32:
        parser.error("need fresh output, distinct seeds, batch 1..32")
    version = subprocess.check_output(
        [str(args.server), "--version"], stderr=subprocess.STDOUT, text=True
    )
    records = []
    for arm in ("ar", "draft", "ngram"):
        with serve(args, arm) as (base, token):
            for seed in args.seeds:
                row = measure(args, arm, seed, base, token)
                records.append(row)
                print(arm, seed, row["metrics"], row["verdict"], flush=True)
    report = dict(
        engine="llama.cpp",
        ground_truth_type="analytical_distribution",
        weight_digests={
            role: fingerprint(args.root / (role + ".gguf")) for role in ("target", "draft")
        },
        version=version.strip(),
        device=f"{platform.machine()} CPU",
        case="rng",
        batch=args.batch,
        samples=args.samples,
        runs=records,
    )
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    return int(any(r["verdict"] != "MATCHES_CORRECT" for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
