"""No optional accelerator packages are needed for this entry point."""

import argparse
import json
import sys
from pathlib import Path

from .audit import compare
from .law import demo, goodness


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="pulsespec", description="Audit autoregressive decoding traces."
    )
    subs = cli.add_subparsers(dest="command", required=True)
    traces = subs.add_parser("compare", help="compare two greedy JSONL traces")
    traces.add_argument("reference", type=Path)
    traces.add_argument("candidate", type=Path)
    traces.add_argument("--deadline-ms", type=float, help="strict per-request budget")
    law = subs.add_parser("law", help="Pearson test on fixed independent categorical path counts")
    law.add_argument("input", type=Path, help="JSON object with target and counts arrays")
    law.add_argument("--alpha", type=float, default=0.001)
    subs.add_parser("demo", help="run the known-law sampler and biased negative control")
    rtf = subs.add_parser("rtf", help="paired synthesis RTF from sample counts and wall time")
    rtf.add_argument("input", type=Path)
    rtf.add_argument("--candidate", default="graph")
    lut = subs.add_parser("lut", help="known-law Llama sampler canary")
    lut.add_argument("backend", choices=["export", "hf", "http"])
    lut.add_argument("--directory", type=Path)
    lut.add_argument("--base-url")
    lut.add_argument("--model")
    lut.add_argument("--samples", type=int, default=4096)
    lut.add_argument("--batch", type=int, default=32)
    lut.add_argument("--seed", type=int, default=17)
    lut.add_argument("--alpha", type=float, default=0.001)
    try:
        args = cli.parse_args(argv)
        if args.command == "rtf":
            from .rtf import paired

            report = paired(json.loads(args.input.read_text()), args.candidate)
            ok = "speedup" in report
        elif args.command == "lut":
            from . import lut

            if args.samples < 1 or not 0 < args.alpha < 1:
                raise ValueError("need samples>0 and 0<alpha<1")
            if args.backend == "export":
                if not args.directory:
                    raise ValueError("--directory required")
                report = lut.export(args.directory)
                ok = True
            elif args.backend == "hf":
                import torch

                torch.set_num_threads(1)
                report = lut.hf(args.samples, args.seed, args.alpha)
                ok = all(report[k]["verdict"] == "NOT_REJECTED" for k in ("ar", "assisted"))
            else:
                if not args.base_url:
                    raise ValueError("provide --base-url and --model")
                report = lut.http(
                    args.base_url, args.model, args.samples, args.seed, args.alpha, args.batch
                )
                ok = report["verdict"] == "NOT_REJECTED"
        elif args.command == "compare":
            report = compare(args.reference, args.candidate, args.deadline_ms)
            ok = report["verdict"] == "IDENTICAL" and not report.get("candidate", {}).get("misses")
        elif args.command == "law":
            data = json.loads(args.input.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not {"target", "counts"} <= data.keys():
                raise ValueError("expected a JSON object with target and counts")
            report = goodness(data["target"], data["counts"], args.alpha)
            ok = report["verdict"] in ("NOT_REJECTED", "ON_SINGLETON_SUPPORT")
        else:
            report = demo()
            ok = (
                report["correct"]["verdict"] == "NOT_REJECTED"
                and report["resample_target_on_reject"]["verdict"] == "REJECT"
            )
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, ImportError) as e:
        print(f"pulsespec: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
