"""Build pinned 16 kHz WAV manifests for the SGLang audio benchmarks."""

import argparse
import json
from pathlib import Path

from pulsespec.audio_data import SOURCES, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL manifest")
    parser.add_argument(
        "--limit", type=int, help="First N RACE articles or parquet rows. YODAS defaults to 1200."
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    report = prepare(args.dataset, args.out, limit=args.limit)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
