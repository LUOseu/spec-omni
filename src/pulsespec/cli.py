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
    paired = subs.add_parser("compare", help="compare two greedy JSONL traces")
    paired.add_argument("reference", type=Path)
    paired.add_argument("candidate", type=Path)
    paired.add_argument("--deadline-ms", type=float, help="strict per-request budget")
    law = subs.add_parser("law", help="Pearson test on fixed independent categorical path counts")
    law.add_argument("input", type=Path, help="JSON object with target and counts arrays")
    law.add_argument("--alpha", type=float, default=0.001)
    subs.add_parser("demo", help="run the known-law sampler and biased negative control")
    try:
        args = cli.parse_args(argv)
        if args.command == "compare":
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
    except (OSError, ValueError, OverflowError) as e:
        print(f"pulsespec: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
