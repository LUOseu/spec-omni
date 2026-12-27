"""Compare complete, paired audio benchmark runs, using recording-level bootstraps."""

import argparse
import json
from pathlib import Path

from pulsespec.audio_bench import compare_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--require-exact",
        action="store_true",
        help="exit 1 for changed response text or stop reason",
    )
    args = parser.parse_args()
    try:
        report = compare_runs(args.baseline, args.candidate)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as file:
                file.write(text + "\n")
        print(text)
        return int(args.require_exact and bool(report["changed_ids"]))
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
