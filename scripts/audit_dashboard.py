"""Generate the self-contained PulseSpec results dashboard from reviewed measurements."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pulsespec.stream_metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/audits"
SOURCE = DATA / "summary.json"
HTML = ROOT / "docs/auditor.html"
TEMPLATE = Path(__file__).with_suffix(".html.in")
STAMP = r'<meta name="generated-at" content="(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)">'


def dashboard_data():
    report = json.loads(SOURCE.read_text(encoding="utf-8"))
    delay = {}
    for build in "ab":
        groups = {n: [] for n in (1, 2, 4, 8, 16)}
        for path in sorted((DATA / "omni-speech").glob(f"{build}*/stream*.jsonl")):
            for row in map(json.loads, path.read_text().splitlines()):
                if row["phase"] != "warm":
                    continue
                measurement = summarize([dict(row, concurrency=1)])["curve"][0]
                groups[row["concurrency"]].append(round(measurement["stall_ms"], 6))
        delay[build] = [sorted(values) for values in groups.values()]
        control = report["omni_live"][build]["stream"]
        if [sum(t > 100 for t in values) for values in delay[build]] != control[
            "stalls_with_100_ms"
        ]:
            raise ValueError("published playout calculation has changed")
    histograms = []
    for row in report["hf_contracts"]:
        case, mode, seed = (row[k] for k in ("case", "mode", "seed"))
        table = json.loads((DATA / "hf-contracts" / f"{case}-{mode}-{seed}.json").read_text())
        histograms.append({k: table[k] for k in ("paths", "counts", "target")} | row)
    return dict(
        delay=delay,
        speech=report["omni_live"],
        histograms=histograms,
        pilot=report["race_pilot"],
        matrices={k: report[k] for k in ("race_matrix", "mmau_matrix") if k in report},
        rvq={k: [entry["exact"] for entry in v] for k, v in report["rvq"].items()},
        cache=report["processor_cache"],
        slots=report["slot_server"],
        vllmSlots=report["vllm_slots"],
        vllmSampling=report["vllm_current"],
    )


def embedded(value):
    """Treat all source strings as JSON data, even inside HTML raw-text elements."""
    data = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return data.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render(stamp):
    datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    template = TEMPLATE.read_text(encoding="utf-8")
    fields = dict(
        SOURCE=SOURCE.relative_to(ROOT).as_posix(),
        SHA=digest,
        STAMP=stamp,
        SHORT=digest[:12],
        PAYLOAD=embedded(dashboard_data()),
    )
    return re.sub(r"\{\{([A-Z]+)\}\}", lambda match: fields[match[1]], template)


def verify(path):
    page = path.read_text(encoding="utf-8")
    match = re.search(STAMP, page)
    if not match or page != render(match[1]):
        raise ValueError("stale audit dashboard, regenerate with --write")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="replace the reviewed offline snapshot"
    )
    args = parser.parse_args()
    if args.write:
        HTML.write_text(
            render(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")), encoding="utf-8"
        )
    verify(HTML)
    print("verified docs/auditor.html")
