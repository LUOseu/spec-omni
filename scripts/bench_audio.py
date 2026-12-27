"""Measure one configured SGLang audio server. Keep server settings fixed throughout a run."""

import argparse
import json
from pathlib import Path

from pulsespec.audio_bench import benchmark, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new response JSONL path")
    parser.add_argument("--trace", type=Path, help="join a local server JSONL trace by rid")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument(
        "--method",
        choices=("native", "full", "uniform", "merge", "triage", "tetris", "adaptive"),
        default="full",
    )
    parser.add_argument("--ratio", type=float, help="fixed server budget, omit for adaptive")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument(
        "--order", choices=("grouped", "interleaved", "manifest"), default="grouped"
    )
    parser.add_argument("--max-tokens", type=int, help="override 16 for QA or 512 for ASR")
    parser.add_argument("--timeout", type=float, default=300.0, help="socket timeout in seconds")
    options = vars(parser.parse_args())
    out = options["out"]
    report = out.with_suffix(".summary.json")
    if report.exists():
        parser.error(f"{report} already exists")
    try:
        summary = benchmark(read_manifest(options.pop("manifest")), **options)
        document = json.dumps(summary, indent=2, allow_nan=False)
        with report.open("x", encoding="utf-8") as file:
            file.write(document + "\n")
        print(document)
        return int(summary["failed"] > 0)
    except (KeyError, TypeError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
