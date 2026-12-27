"""Re-run the paired controls and reconstruct the README figure from archived IDs."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "registry/known-regressions"
RAW = ROOT / "results/tts-06-bf16.json"
FIGURE = ROOT / "docs/codebook-drift.svg"


def measured():
    raw = json.loads(RAW.read_text())
    for arm in ("upstream", "graph", "jacobi"):
        first = raw["runs"][0]
        codes = [first["codes"][0]]
        for item in first["components"][:2]:
            codes.append([first["codes"][item["frame"]][0], *item["outputs"][arm]])
        trace = ROOT / f"src/pulsespec/fixtures/{arm}.jsonl"
        if json.loads(trace.read_text()) != dict(
            id="prompt-0", tokens=codes, stop="probe-boundary"
        ):
            raise ValueError(f"{trace.name} differs from measured code IDs")
    grid = []
    for run in raw["runs"]:
        row = []
        for frame, item in enumerate(run["components"], 1):
            ref = item["outputs"]["upstream"]
            if (
                item["frame"] != frame
                or ref != run["codes"][frame][1:]
                or ref != item["outputs"]["graph"]
                or len(ref) != 15
            ):
                raise ValueError("unexpected frame or reference mismatch")
            pairs = zip(ref, item["outputs"]["jacobi"], strict=True)
            indices = [i for i, (a, b) in enumerate(pairs, 1) if a != b]
            row.append(indices[0] if indices else None)
        grid.append(row)
    if len(grid) != 8 or any(len(row) != 12 for row in grid):
        raise ValueError("expected eight prompts and twelve frames each")
    return grid


def check():
    counts = dict(measured=0, synthetic=0)
    for path in sorted(REGISTRY.glob("*.json")):
        case = json.loads(path.read_text())
        if (
            case["id"] != path.stem
            or case["evidence"] not in counts
            or not (ROOT / case["source"]).is_file()
            or "fixed_by" not in case
            or not all(case[k] for k in ("engine", "version", "candidate", "device", "settings"))
        ):
            raise ValueError(f"invalid metadata in {path}")
        for status, key in enumerate(("control", "counterexample")):
            args = case[key]
            if args[0] not in ("audit-tts", "audit-lut", "audit-ssm", "audit-cache", "law") or any(
                s.startswith("--")
                and s
                not in ("--case", "--fault", "--negative-control", "--streams", "--check-repeat")
                for s in args
            ):
                raise ValueError("registry replays must be offline and read-only")
            result = subprocess.run(
                [sys.executable, "-S", "-m", "pulsespec.cli", *args],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                capture_output=True,
                text=True,
            )
            if (
                result.returncode != status
                or json.loads(result.stdout)["verdict"] != case["expected"][status]
            ):
                raise ValueError(f"{path.stem} {key} did not reproduce: {result.stderr}")
        counts[case["evidence"]] += 1
    measured()
    return counts


def render():
    grid = measured()
    differences = sum(v is not None for row in grid for v in row)
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="430" viewBox="0 0 1000 430" role="img" aria-labelledby="title details">
<title id="title">First divergent codebook in 96 Qwen3-TTS residual predictions</title>
<desc id="details">Eight prompts by twelve frames. A number is the first wrong codebook index. The CUDA graph control matches all 96 upstream predictions.</desc>
<rect width="1000" height="430" fill="#101d2a" rx="14"/>
<g font-family="Arial, Helvetica, sans-serif" fill="#f3f8fc">
<text x="36" y="40" fill="#7ae3cc" font-weight="bold" letter-spacing="2" font-size="13">QWEN3-TTS  0.6B   /   BF16   /   RTX 3090</text>
<text x="35" y="80" font-size="30" font-weight="bold">First divergent codebook</text>
<path d="M651 35 V395" stroke="#385062"/>
<text x="36" y="117" fill="#aec1d0" font-size="14">Prompt</text>
<text x="615" y="80" font-size="15" text-anchor="end" fill="#aec1d0">Frame index</text>"""
    ]
    for j in range(12):
        svg.append(
            f'<text x="{128 + 43 * j}" y="117" text-anchor="middle" fill="#aec1d0" font-size="14">{j + 1}</text>'
        )
    for i, row in enumerate(grid):
        y = 131 + i * 30
        svg.append(
            f'<text x="61" y="{y + 18}" text-anchor="middle" fill="#aec1d0" font-size="15">{i}</text>'
        )
        for j, book in enumerate(row):
            x = 109 + j * 43
            color = "#234a4d" if book is None else "#ffb285"
            border = ' stroke="#ffffff" stroke-width="2.5"' if (i, j) == (0, 1) else ""
            svg.append(
                f'<rect x="{x}" y="{y}" width="38" height="25" fill="{color}" rx="4"{border}/>'
            )
            if book:
                svg.append(
                    f'<text x="{x + 19}" y="{y + 18}" text-anchor="middle" font-weight="bold" fill="#35190f" font-size="15">{book}</text>'
                )
            else:
                svg.append(f'<circle cx="{x + 19}" cy="{y + 12.5}" r="2.5" fill="#7ae3cc"/>')
    svg.append(f"""<circle cx="42" cy="396" r="4" fill="#7ae3cc"/>
<text x="55" y="401" font-size="15" fill="#d0dce5">Exact match</text>
<rect x="187" y="390" width="12" height="12" rx="2" fill="#ffb285"/>
<text x="209" y="401" font-size="15" fill="#d0dce5">First mismatch, zero-based codebook index</text>
<text x="684" y="42" font-size="14" letter-spacing="1.5" fill="#aec1d0">JACOBI  /  GREEDY</text>
<text x="680" y="108" font-size="58" font-weight="bold" fill="#ffb285">{differences} / 96</text>
<text x="684" y="139" font-size="19">frames diverged</text>
<text x="684" y="180" font-size="16" fill="#7ae3cc">Graph control matched 96 / 96</text>
<path d="M684 211 H962" stroke="#385062"/>
<text x="684" y="252" font-size="14" letter-spacing="1.5" fill="#aec1d0">FIRST MISMATCH</text>
<text x="684" y="290" font-size="20">Prompt 0 · Frame 2</text>
<text x="684" y="326" font-size="20">Codebook 9</text>
<text x="684" y="388" font-size="40" font-weight="bold">38 <tspan fill="#ffb285">→ 1974</tspan></text>
</g></svg>""")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-figure", action="store_true", help="update docs/codebook-drift.svg"
    )
    options = parser.parse_args()
    print(json.dumps(check()))
    if options.write_figure:
        FIGURE.write_text(render(), encoding="utf-8")
    elif FIGURE.read_text(encoding="utf-8") != render():
        raise SystemExit("codebook figure is stale")
