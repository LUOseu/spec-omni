"""Duration-weighted real-time factors for paired synthesis runs."""

import math
import re
from statistics import median

_HASH = re.compile("[a-f0-9]{64}")


def seconds(record):
    samples, rate = record.get("samples"), record.get("rate")
    if type(samples) is not int or type(rate) is not int or min(samples, rate) <= 0:
        raise ValueError("positive integer samples and rate required")
    return samples / rate


def summarize(rows):
    if not rows:
        raise ValueError("empty synthesis cohort")
    ratios = []
    for r in rows:
        ms = r.get("ms")
        if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
            raise ValueError("positive finite wall time in ms required")
        ratios.append(ms / 1000 / seconds(r))
    total = math.fsum(r["ms"] for r in rows) / 1000
    audio = math.fsum(seconds(r) for r in rows)
    return dict(
        n=len(rows),
        wall_s=total,
        audio_s=audio,
        rtf=total / audio,
        p50=median(ratios),
        p95=sorted(ratios)[math.ceil(0.95 * len(rows)) - 1],
        under_one=sum(t < 1.0 for t in ratios),
        rtfs=ratios,
    )


def identity(left, right):
    for k in ("codes", "waveform", "rng"):
        if (
            not isinstance(left.get(k), str)
            or not _HASH.fullmatch(left[k])
            or left[k] != right.get(k)
        ):
            return False
    return all(
        left.get(k) == right.get(k)
        for k in ("samples", "rate", "frames", "stop", "last_id", "capped")
    )


def paired(data, candidate="graph"):
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list) or not data["pairs"]:
        raise ValueError("expected a nonempty pairs array")
    pairs = data["pairs"]
    if candidate == "upstream" or not all(
        isinstance(p, dict) and isinstance(p.get(k), dict)
        for p in pairs
        for k in ["upstream", candidate]
    ):
        raise ValueError("each pair needs upstream and a distinct candidate object")
    left = [p["upstream"] for p in pairs]
    right = [p[candidate] for p in pairs]
    a, b = summarize(left), summarize(right)
    matched = sum(identity(x, y) for x, y in zip(left, right, strict=True))
    result = dict(
        upstream=a,
        candidate=b,
        matched=matched,
        crossed=sum(x >= 1 and y < 1 for x, y in zip(a["rtfs"], b["rtfs"], strict=True)),
    )
    if matched == len(pairs):
        result["speedup"] = a["wall_s"] / b["wall_s"]
    return result
