"""One row per measured request. Preserve the seed and prompt instead of pooling timings."""

import argparse
import csv
import json
from pathlib import Path

from pulsespec.rtf import identity, seconds


def export(source, output, candidate):
    raw = json.loads(source.read_text())
    with output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "seed",
                "language",
                "voice",
                "prompt",
                "reference_ms",
                "candidate_ms",
                "reference_audio_s",
                "candidate_audio_s",
                "reference_rtf",
                "candidate_rtf",
                "crossed_below_one",
                "reference_capped",
                "candidate_capped",
                "matched",
            ]
        )
        for pair in raw["pairs"]:
            a, b = pair["upstream"], pair[candidate]
            x, y = a["ms"] / 1000 / seconds(a), b["ms"] / 1000 / seconds(b)
            writer.writerow(
                [
                    pair["seed"],
                    *pair["prompt"],
                    a["ms"],
                    b["ms"],
                    seconds(a),
                    seconds(b),
                    x,
                    y,
                    x >= 1 and y < 1,
                    a["capped"],
                    b["capped"],
                    identity(a, b),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", default="graph")
    args = parser.parse_args()
    export(args.source, args.output, args.candidate)
