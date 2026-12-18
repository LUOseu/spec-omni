"""Convert captured residual-head measurements into request-aligned CLI fixtures."""

import argparse
import json
from pathlib import Path


def export(source, output):
    data = json.loads(source.read_text())
    output.mkdir(parents=True, exist_ok=True)
    for mode in ("upstream", "graph", "serial", "jacobi"):
        records = []
        for i, run in enumerate(data["runs"]):
            for item in run["components"]:
                frame = item["frame"]
                # Reattach the common known cb0 so the CLI book index is 0..15.
                tokens = [run["codes"][frame][0], *item["outputs"][mode]]
                rec = {
                    "id": f"prompt-{i}/frame-{frame}",
                    "tokens": [tokens],
                    "stop": "frame",
                    "ms": item["ms"][mode],
                }
                records.append(json.dumps(rec))
        (output / f"{mode}.jsonl").write_text("\n".join(records) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.source, args.output)
