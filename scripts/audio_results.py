"""Publish one row per real client cohort, including startup and sampling coverage."""

import argparse
import csv
import io
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUTPUT = DOCS / "audio-results.csv"


def records(summary):
    for dataset in ("race", "mmau"):
        matrix = summary.get(dataset + "_matrix")
        if not matrix:
            continue
        for name, launch in matrix["clients"].items():
            telemetry = launch["telemetry"]
            for key, cohort in launch["cohorts"].items():
                gaps = telemetry.get("gaps_ms", {}).get(key, [])
                row = dict(
                    dataset=dataset + "-rebuilt" if dataset == "race" else "mmau-test-mini",
                    launch=name,
                    cohort=key,
                    ready_s=launch["ready_s"],
                    startup_peak_mib=telemetry["startup_peak_mib"],
                    gap_count=len(gaps),
                    max_gap_ms=max(gaps, default=None),
                )
                for metric in (
                    "baseline",
                    "requests",
                    "recordings",
                    "peak_inflight",
                    "timing_status",
                    "device_peak_mib",
                    "correct",
                    "capped",
                    "changed",
                    "lost",
                    "recovered",
                    "wall_s",
                    "requests_per_s",
                    "correct_per_s",
                    "source",
                    "kept",
                    "prompt",
                    "cached",
                ):
                    row[metric] = cohort[metric]
                for metric in ("ttft", "e2e"):
                    for q, value in zip((50, 95, 99), cohort[metric + "_ms"], strict=True):
                        row[f"{metric}_p{q}_ms"] = value
                for metric in ("accuracy", "accuracy_delta"):
                    low, high = cohort[metric + "_ci95"] or (None, None)
                    row[metric + "_low"] = low
                    row[metric + "_high"] = high
                for phase in ("first", "followup"):
                    part = cohort["phases"].get(phase, {})
                    for field in ("requests", "cached", "prompt"):
                        row[phase + "_" + field] = part.get(field)
                yield row


def export(summary):
    rows = list(records(summary))
    if not rows:
        raise ValueError("no completed QA matrices")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace reviewed CSV")
    args = parser.parse_args()
    expected = export(json.loads((DOCS / "audits/summary.json").read_text()))
    if args.write:
        OUTPUT.write_text(expected, encoding="utf-8")
    if OUTPUT.read_text(encoding="utf-8") != expected:
        raise ValueError("stale QA export")
    print("verified docs/audio-results.csv")
