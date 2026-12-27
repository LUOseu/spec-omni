"""Recheck the public records or collect fresh engine evidence from local installations."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    "hf": (),
    "llama": ("server",),
    "vllm": ("gpu", "lut"),
    "sglang": ("gpu", "lut", "slots"),
    "faster": ("gpu", "model"),
    "top_p": ("checkout",),
    "vllm_slots": ("gpu", "slots"),
    "rvq": ("gpu", "model"),
    "sglang_omni": ("gpu", "model", "candidate"),
    "vllm_omni": ("model", "manifest", "prior"),
}


def read_config(cfg, check=False):
    if not isinstance(cfg, dict) or not cfg or set(cfg) - FIELDS.keys():
        raise ValueError("choose a nonempty subset of the live-audit suites")
    for suite, options in cfg.items():
        fields = {"python", *FIELDS[suite]}
        if not isinstance(options, dict) or options.keys() != fields:
            raise ValueError(f"{suite} expects {sorted(fields)}")
        for field, value in options.items():
            if field == "gpu":
                if type(value) is not int or value < 0:
                    raise ValueError("physical GPU index required")
                continue
            if not isinstance(value, str) or not value.strip() or "\0" in value:
                raise ValueError(f"invalid {field} path")
            if check:
                path = Path(value)
                if field in {"server", "python"}:
                    valid = path.is_file() and os.access(path, os.X_OK)
                elif field in {"lut", "slots", "model", "candidate", "checkout"}:
                    valid = path.is_dir()
                else:
                    valid = path.is_file()
                if not valid:
                    raise ValueError(f"{suite}: check the local {field} path")


def plan(config, out):
    """Emit fixed argument vectors only. Keep virtualenv interpreter symlinks intact."""
    read_config(config)
    jobs = []
    out = out.absolute()
    seeds = (17, 41, 97)

    def add(name, script, *args, record=None):
        command = ["-m", "pulsespec.cli"] if script is None else ["scripts/" + script + ".py"]
        jobs.append(
            dict(
                suite=suite,
                name=name,
                gpu=values.get("gpu"),
                argv=[str(paths["python"]), *command, *map(str, args)],
                record=record or name + ".json",
                stdout=script is None,
                pythonpath=str(paths.get("checkout", "")),
            )
        )

    for suite, values in config.items():
        paths = {k: Path(v).absolute() for k, v in values.items() if k != "gpu"}
        model = paths.get("model")
        if suite == "hf":
            for seed in seeds:
                add(f"hf-{seed}", None, "lut", "hf", "--seed", seed, "--samples", 4096)
            add(
                "slots-hf",
                None,
                "audit-ssm",
                "--backend",
                "hf",
                "--export",
                out / "slot-program.json",
            )
            add(
                "hf-contracts",
                "bench_lut_hf",
                "--out",
                out / "hf-contracts",
                record="hf-contracts/rng-assisted-97.json",
            )
        elif suite == "llama":
            add("export-gguf", None, "lut", "gguf", "--directory", out / "gguf")
            add(
                "llama",
                "bench_lut_llama",
                "--root",
                out / "gguf",
                "--server",
                paths["server"],
                "--out",
                out / "llama.json",
            )
        elif suite in ("sglang", "vllm"):
            for mode in ("ar", "ngram"):
                for seed in seeds:
                    name = f"{suite}-{mode}-{seed}"
                    add(
                        name,
                        "bench_lut_" + suite,
                        "--root",
                        paths["lut"],
                        "--mode",
                        mode,
                        "--seed",
                        seed,
                        "--samples",
                        4096,
                        "--out",
                        out / (name + ".json"),
                    )
                if suite == "sglang":
                    name = f"slots-{mode}"
                    add(
                        name,
                        "bench_ssm_sglang",
                        "--model",
                        paths["slots"],
                        "--mode",
                        mode,
                        "--out",
                        out / (name + ".json"),
                    )
        elif suite == "top_p":
            add("top-p", "probe_top_p", "--out", out / "top-p.json")
            add("top-p-law", None, "law", out / "top-p.json")
        elif suite == "vllm_slots":
            for mode in ("ar", "ngram"):
                name = f"vllm-slots-{mode}"
                add(
                    name,
                    "bench_ssm_vllm",
                    "--model",
                    paths["slots"],
                    "--mode",
                    mode,
                    "--out",
                    out / (name + ".json"),
                )
        elif suite == "faster":
            for mode in ("codes", "stream"):
                name = "faster-" + mode
                add(
                    name,
                    "bench_faster",
                    "--mode",
                    mode,
                    "--model",
                    model,
                    "--out",
                    out / name,
                    record=name + "/result.json",
                )
        elif suite == "rvq":
            for dtype in ("float32", "bfloat16"):
                name = "rvq-" + dtype
                add(
                    name,
                    "bench_rvq_heads",
                    "--model",
                    model,
                    "--device",
                    "cuda",
                    "--dtype",
                    dtype,
                    "--segmented-check",
                    "--out",
                    out / (name + ".json"),
                )
        elif suite == "sglang_omni":
            add(
                "vocoder",
                "probe_vocoder",
                "--factory",
                "--model",
                model,
                "--out",
                out / "vocoder.json",
            )
            add(
                "speech",
                "bench_omni_streams",
                "--execute",
                "--model",
                model,
                "--gpu",
                values["gpu"],
                "--candidate",
                paths["candidate"],
                "--out",
                out / "speech",
                record="speech/a2/stream2.json",
            )
        elif suite == "vllm_omni":
            for method in ("native", "full", "uniform", "triage", "tetris"):
                for pct in (100,) if method in ("native", "full") else (50, 25):
                    name = f"processor-{method}-{pct}"
                    options = [] if pct == 100 else ["--ratio", pct / 100]
                    if method == "triage":
                        options += ["--prior", paths["prior"]]
                    add(
                        name,
                        "check_vllm_audio",
                        "--model",
                        model,
                        "--manifest",
                        paths["manifest"],
                        "--method",
                        method,
                        *options,
                        "--out",
                        out / (name + ".json"),
                    )
    return jobs


def findings(name, record, output):
    """Distinguish a reported disagreement from incomplete execution."""
    if name == "hf-contracts":
        cases = (
            "residual",
            "presence",
            "repetition",
            "min-tokens",
            "stop",
            "grammar",
            "thinking",
            "rng",
        )
        verdicts = [
            json.loads((output / "hf-contracts" / f"{case}-{mode}-{seed}.json").read_text())[
                "verdict"
            ]
            for case in cases
            for mode in ("ar", "assisted")
            for seed in (17, 41, 97)
        ]
    elif name == "speech":
        verdicts = [
            json.loads((output / "speech" / launch / (mode + ".json")).read_text())["verdict"]
            for launch in ("a1", "b1", "b2", "a2")
            for mode in ("stream1", "single1", "single2", "stream2")
        ]
    elif name == "export-gguf":
        if record["alphabet"] != "ABCD" or not all(
            (output / "gguf" / (k + ".gguf")).is_file() for k in ("target", "draft")
        ):
            raise ValueError("incomplete GGUF pair")
        return False
    elif name == "llama":
        verdicts = [row["verdict"] for row in record["runs"]]
        if len(verdicts) != 9:
            raise ValueError("incomplete llama.cpp generation")
    elif name == "vocoder":
        if len(record["results"]) != 6:
            raise ValueError("incomplete vocoder replay")
        return any(row["distinct_pcm"] > 1 for row in record["results"])
    elif name == "top-p":
        if sum(record["counts"]) != 4096 or record["target"] != [2 / 3, 1 / 3, 0]:
            raise ValueError("unexpected nucleus probe histogram")
        return False
    elif name.startswith("rvq-"):
        if len(record["runs"]) != 8 or any(len(row["segmented"]) != 8 for row in record["runs"]):
            raise ValueError("incomplete RVQ replay")
        return any(not x["exact"] for r in record["runs"] for x in r["segmented"]) or any(
            row["serial"] != row["reference"]
            or any(w["codes"] != row["reference"] for w in row["windows"])
            for r in record["runs"]
            for row in r["frames"]
        )
    elif name.startswith("processor-"):
        if len(record["rows"]) != 4:
            raise ValueError("incomplete cache replay")
        return False
    elif name.startswith("faster-"):
        verdicts = [record["report"]["verdict"]]
    elif name.startswith("hf-"):
        verdicts = [record[arm]["verdict"] for arm in ("ar", "assisted")]
    else:
        if name.startswith("vllm-ngram") and not any(
            "num_draft" in key and value > 0 for key, value in record["metrics"].items()
        ):
            raise ValueError("missing draft counters")
        verdicts = [record["verdict"]]
        if "projected" in record:
            verdicts.append(record["projected"]["verdict"])
    good = {"NOT_REJECTED", "MATCHES_CORRECT", "IDENTICAL", "MEASURED"}
    bad = {
        "DEFECT_CONFIRMED",
        "INCONCLUSIVE",
        "REJECT",
        "OFF_SUPPORT",
        "INSUFFICIENT_COUNTS",
        "DIVERGED",
        "SLO_MISSED",
    }
    if not set(verdicts) <= good | bad:
        raise ValueError("unknown probe verdict")
    return bool(set(verdicts) & bad)


def classify(job, output, status):
    if status not in (0, 1):
        return "ERROR"
    try:
        record = json.loads((output / job["record"]).read_text())
        problem = findings(job["name"], record, output)
    except (ValueError, OSError, KeyError, AttributeError, TypeError):
        return "ERROR"
    # The ABBA collector records negative evidence and finishes all launches.
    if status != (0 if job["name"] == "speech" else int(problem)):
        return "ERROR"
    return "FINDING" if problem else "COMPLETE"


def execute(jobs, out):
    sys.path.insert(0, str(ROOT / "src"))
    from pulsespec.gpu_probe import idle

    out.mkdir(parents=True, exist_ok=False)
    results = []
    for i, job in enumerate(jobs):
        name = job["name"]
        print(f"[{i + 1}/{len(jobs)}] {name}", flush=True)
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            TOKENIZERS_PARALLELISM="false",
            CUDA_VISIBLE_DEVICES="",
        )
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "src"), *filter(None, [job["pythonpath"], env.get("PYTHONPATH")])]
        )
        env["PATH"] = os.pathsep.join([str(Path(job["argv"][0]).parent), env.get("PATH", "")])
        logfile = out / (job["record"] if job["stdout"] else name + ".log")
        status = None
        with logfile.open("x") as log, (out / (name + ".err")).open("x") as errors:
            try:
                if job["gpu"] is not None:
                    if i:
                        time.sleep(3)
                    env["CUDA_VISIBLE_DEVICES"] = idle(job["gpu"])
                proc = subprocess.run(job["argv"], cwd=ROOT, env=env, stdout=log, stderr=errors)
                status = proc.returncode
                log.flush()
                state = classify(job, out, status)
            except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
                print(exc, file=errors)
                state = "ERROR"
        results.append(dict(name=name, status=status, state=state))
        (out / "status.json").write_text(json.dumps(results, indent=2) + "\n")
        if state == "ERROR":
            return 2
    return int(any(row["state"] == "FINDING" for row in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="trusted local JSON profile, no default live jobs"
    )
    parser.add_argument("--out", type=Path, help="new private collection directory")
    parser.add_argument(
        "--execute", action="store_true", help="execute live jobs instead of printing them"
    )
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        parser.error("PulseSpec requires Python 3.10 or later. Select a supported interpreter.")
    if args.config is None:
        if args.out or args.execute:
            parser.error("--out and --execute are for a live profile")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        for script in (
            "check_registry",
            "auditor_report",
            "audit_dashboard",
            "audio_results",
            "evidence",
            "release",
        ):
            flags = ["--check"] if script in {"evidence", "release"} else []
            proc = subprocess.run(
                [sys.executable, "-S", f"scripts/{script}.py", *flags], cwd=ROOT, env=env
            )
            if proc.returncode:
                return 1
        return 0
    if not args.out:
        parser.error("--config requires --out")
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        read_config(config, check=args.execute)
        jobs = plan(config, args.out)
        if args.execute:
            return execute(jobs, args.out)
        print(json.dumps(jobs, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
