"""Plan or explicitly run local single- or dual-GPU SGLang benchmarks, one private server per cell."""

import argparse
import csv
import http.client
import itertools
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SELECTORS = ("uniform", "merge", "triage")


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute", action="store_true", help="launch servers (default prints plan)"
    )
    parser.add_argument("--preset", choices=("smoke", "train", "eval"), required=True)
    for key in ("model", "manifest", "out", "prior", "policy", "warmup"):
        parser.add_argument("--" + key, type=Path, required=key in ("model", "manifest", "out"))
    parser.add_argument(
        "--gpus", required=True, help="one or two physical GPU indices, e.g. 0 or 0,1"
    )
    parser.add_argument(
        "--abba", action="store_true", help="repeat controls and candidates in ABBA order (eval)"
    )
    parser.add_argument(
        "--cpu-offload-gb",
        type=int,
        default=0,
        help="offload model weights per GPU, disable CUDA graph",
    )
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--selector", choices=SELECTORS, default="triage")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(*SELECTORS, "tetris", "adaptive"),
        default=["uniform", "merge"],
    )
    parser.add_argument(
        "--ratios", nargs="+", type=float, choices=(0.25, 0.5, 0.75, 1.0), default=[0.25, 0.5, 0.75]
    )
    parser.add_argument(
        "--concurrency", nargs="+", type=int, choices=(1, 2, 4, 8, 16), default=[1, 4, 8, 16]
    )
    parser.add_argument(
        "--orders",
        nargs="+",
        choices=("grouped", "interleaved", "manifest"),
        default=["grouped", "interleaved"],
    )
    parser.add_argument("--cache", nargs="+", choices=("on", "off", "none"), default=["on", "off"])
    args = parser.parse_args(argv)
    cards = args.gpus.split(",")
    if (
        len(cards) not in (1, 2)
        or any(not x.isdecimal() or x != str(int(x)) for x in cards)
        or len(set(cards)) != len(cards)
    ):
        parser.error("--gpus requires one or two distinct physical GPU indices")
    if args.cpu_offload_gb < 0:
        parser.error("negative offload size")
    if args.abba and args.preset != "eval":
        parser.error("--abba requires --preset eval")
    if not 1024 <= args.port <= 65535 or args.startup_timeout <= 0:
        parser.error("invalid port or timeout")
    triage = (args.preset == "train" and args.selector == "triage") or (
        args.preset == "eval" and "triage" in args.methods
    )
    if triage and not args.prior:
        parser.error("triage requires --prior")
    if args.preset == "eval" and "adaptive" in args.methods and not args.policy:
        parser.error("adaptive requires --policy")
    return args


def plan(args):
    def job(name, method, ratio=None, concurrency=1, order="grouped", cache="on", baseline=None):
        return dict(
            name=name,
            method=method,
            ratio=ratio,
            concurrency=concurrency,
            order=order,
            cache=cache,
            baseline=baseline,
        )

    if args.preset == "smoke":
        return [job("native", "native"), job("full", "full", baseline="native")]
    if args.preset == "train":
        return [job("full", "full")] + [
            job(f"r{i}", args.selector, i / 100, baseline="full") for i in (50, 75)
        ]
    runs = []
    for c, order, cache in itertools.product(args.concurrency, args.orders, args.cache):
        prefix = f"c{c}-{order}-cache-{cache}-"
        control = prefix + "full"
        if not args.abba:
            runs.append(job(control, "full", None, c, order, cache))
        for method in args.methods:
            for r in [None] if method == "adaptive" else args.ratios:
                name = prefix + method + (f"-r{int(r * 100)}" if r else "")
                if args.abba:
                    a1, a2 = name + "-full-1", name + "-full-2"
                    runs.extend(
                        [
                            job(a1, "full", None, c, order, cache),
                            job(name + "-1", method, r, c, order, cache, a1),
                            job(name + "-2", method, r, c, order, cache, a2),
                            job(a2, "full", None, c, order, cache, a1),
                        ]
                    )
                else:
                    runs.append(job(name, method, r, c, order, cache, control))
    if len({r["name"] for r in runs}) != len(runs):
        raise ValueError("duplicate matrix settings")
    return runs


def free_port(start):
    for port in range(start, min(65536, start + 64)):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free loopback ports in sweep window")


def cards(args, path, *, guard):
    def query(fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--id=" + args.gpus,
                "--query-" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )

    status = query("gpu=index,uuid,memory.total,memory.used,utilization.gpu")
    active = query("compute-apps=gpu_uuid")
    path.write_text(status + active)
    if not guard:
        return
    selected = {}
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    for line in status.splitlines():
        index, uuid, total, used, busy = map(str.strip, line.split(","))
        if int(total) < 46000 or int(used) > 200 or int(busy) >= 5 or uuid in active.splitlines():
            raise RuntimeError(f"GPU {index} unavailable or below 46,000 MiB")
        if allowed is not None and not {index, uuid}.intersection(allowed.split(",")):
            raise RuntimeError("requested GPU outside CUDA_VISIBLE_DEVICES")
        selected[index] = uuid
    if set(selected) != set(args.gpus.split(",")):
        raise RuntimeError("could not verify all requested GPU indices")
    return ",".join(selected[x] for x in args.gpus.split(","))


def timeline(folder, names, samples):
    """Align a local nvidia-smi CSV with the launcher's fresh marker files.

    Run on the collection host before copying. The device clock string and
    datetime.timestamp both use the collector's local time zone.
    """
    rows = []
    with samples.open(newline="") as file:
        for timestamp, used, util in csv.reader(file, skipinitialspace=True):
            epoch = datetime.strptime(timestamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((epoch, int(used), int(util)))
    output = {}
    for name in names:
        start, ready, before, done = (
            (folder / f"{name}.{suffix}").stat().st_mtime
            for suffix in ("commands.json", "ready.csv", "before.prom", "done.csv")
        )
        if not start < ready <= before < done:
            raise ValueError(f"invalid marker times for {name}")
        device = [
            [round((t - start) * 1000), mem, util] for t, mem, util in rows if start <= t <= done
        ]
        if not any(t >= (before - start) * 1000 for t, _, _ in device):
            raise ValueError(f"missing active device samples for {name}")
        output[name] = dict(
            ready_ms=round((ready - start) * 1000),
            before_ms=round((before - start) * 1000),
            done_ms=round((done - start) * 1000),
            device=device,
        )
    return output


def export_pilot(folder, csv_path, out):
    """Keep the seven-question QA results and relative telemetry of a completed pilot."""
    from pulsespec.audio_bench import read_run

    runs = json.loads((folder / "plan.json").read_text())["runs"]
    prefix = "c1-grouped-cache-on-"
    names = [run["name"] for run in runs]
    if (
        not names
        or len(set(names)) != len(names)
        or not all(
            re.fullmatch(prefix + r"(uniform|triage|tetris)-r(25|50)(-full)?-[12]", n)
            for n in names
        )
    ):
        raise ValueError("unexpected pilot plan")
    timings = timeline(folder, names, csv_path)
    for name in names:
        rows = read_run(folder / (name + ".jsonl"))
        if len(rows) != 7 or any(row["task"] != "qa" for row in rows.values()):
            raise ValueError("expected the seven QA integration prompts")
    out.mkdir(parents=True, exist_ok=False)
    for name in names:
        shutil.copyfile(folder / (name + ".jsonl"), out / (name.removeprefix(prefix) + ".jsonl"))
    relative = {name.removeprefix(prefix): rows for name, rows in timings.items()}
    (out / "telemetry.json").write_text(json.dumps(relative, separators=(",", ":")) + "\n")


def get(port, route):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", route)
        reply = conn.getresponse()
        if reply.status != 200:
            raise OSError(f"{route} HTTP {reply.status}")
        return reply.read()
    finally:
        conn.close()


def stop(child):
    # Only signal the new session launched below. Never select a process by port or GPU.
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    child.wait()


def commands(args, run, port):
    def script(name, *parts):
        return [sys.executable, str(SCRIPTS / (name + ".py")), *map(str, parts)]

    out = args.out
    name, method = run["name"], run["method"]
    shared = ["--method", method]
    if method != "native":
        shared += ["--trace", out / (name + ".trace.jsonl")]
    if run["ratio"]:
        shared += ["--ratio", run["ratio"]]
    serve = script("sglang_audio", "serve", "--model", args.model, "--port", port, *shared)
    serve += ["--tp-size", str(len(args.gpus.split(",")))]
    if args.cpu_offload_gb:
        serve += ["--cpu-offload-gb", str(args.cpu_offload_gb)]
    selector = method
    if method == "adaptive":
        serve += ["--policy", str(args.policy)]
        selector = json.loads(args.policy.read_text())["method"]
    if selector == "triage":
        if not args.prior:
            raise ValueError("the policy's triage selector requires --prior")
        serve += ["--prior", str(args.prior)]
    if args.preset == "train":
        serve.append("--collect-features")
    if run["cache"] != "on":
        serve.append("--disable-radix")
    if run["cache"] == "none":
        serve.append("--disable-embedding-cache")
    cmds = {"server": serve}

    def bench(manifest, tag, c):
        return script(
            "bench_audio",
            "--base-url",
            f"http://127.0.0.1:{port}/v1",
            "--manifest",
            manifest,
            "--concurrency",
            c,
            "--order",
            run["order"],
            "--out",
            out / (name + tag + ".jsonl"),
            *shared,
        )

    if args.warmup:
        cmds["warmup"] = bench(args.warmup, ".warmup", 1)
    cmds["client"] = bench(args.manifest, "", run["concurrency"])
    if run["baseline"]:
        exact = args.preset == "smoke"
        report = "parity.json" if exact else name + ".paired.json"
        cmds["compare"] = script(
            "compare_audio",
            out / (run["baseline"] + ".jsonl"),
            out / (name + ".jsonl"),
            "--out",
            out / report,
        )
        if exact:
            cmds["compare"].append("--require-exact")
    return cmds


def execute(args, run):
    def file(suffix):
        return args.out / (run["name"] + "." + suffix)

    devices = cards(args, file("idle.csv"), guard=True)
    port = free_port(args.port)
    cmds = commands(args, run, port)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
    env.pop("PULSESPEC_AUDIO_API_KEY", None)
    file("commands.json").write_text(json.dumps(dict(gpus=devices, commands=cmds), indent=2))

    def call(key):
        with file(key + ".log").open("x") as log:
            subprocess.run(cmds[key], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    with file("server.log").open("x") as log:
        proc = subprocess.Popen(
            cmds["server"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    get(port, "/health")
                    break
                except (OSError, http.client.HTTPException):
                    time.sleep(2)
            else:
                raise RuntimeError(f"server unavailable, see {log.name}")
            if proc.poll() is not None:
                raise RuntimeError("server exited after health probe")
            if args.warmup:
                call("warmup")
            cards(args, file("ready.csv"), guard=False)
            file("before.prom").write_bytes(get(port, "/metrics"))
            call("client")
            file("after.prom").write_bytes(get(port, "/metrics"))
            cards(args, file("done.csv"), guard=False)
        finally:
            stop(proc)
    if "compare" in cmds and not args.abba:
        call("compare")


def main():
    args = parse()
    runs = plan(args)
    document = json.dumps(dict(options=vars(args), runs=runs), default=str, indent=2)
    if not args.execute:
        print(document)
        return
    from pulsespec.audio_bench import read_manifest

    rows = read_manifest(args.manifest)
    if args.warmup and {r["audio_id"] for r in rows}.intersection(
        r["audio_id"] for r in read_manifest(args.warmup)
    ):
        raise ValueError("warm-up overlaps measured audio")
    if args.preset == "train" and any(r["task"] != "qa" for r in rows):
        raise ValueError("training requires QA labels")
    if not (args.model / "config.json").is_file() or any(
        p and not p.is_file() for p in (args.prior, args.policy)
    ):
        raise ValueError("missing model, prior or policy")
    for run in runs:
        commands(args, run, args.port)  # Validate even the last cell before launching any server.
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(document)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    for i, run in enumerate(runs, 1):
        if i > 1:
            time.sleep(2)  # Age out the previous server's nvidia-smi utilization sample.
        print(f"[{i}/{len(runs)}] {run['name']}", flush=True)
        execute(args, run)
        # B2 is paired to A2, which only exists at the end of the block.
        if args.abba and i % 4 == 0:
            for cell in runs[i - 3 : i]:
                with (args.out / (cell["name"] + ".compare.log")).open("x") as log:
                    subprocess.run(
                        commands(args, cell, args.port)["compare"],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
