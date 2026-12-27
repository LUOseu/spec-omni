"""Client-side streaming speech metrics. Times and playout buffer are in ms."""

import math
import re
from collections import defaultdict
from statistics import median


def _number(value, *, minimum=0):
    return type(value) in (float, int) and math.isfinite(value) and value >= minimum


def _percentiles(values):
    ordered = sorted(values)
    return dict(
        p50=median(ordered),
        p95=ordered[math.ceil(0.95 * len(values)) - 1],
        p99=ordered[math.ceil(0.99 * len(values)) - 1],
    )


def _measure(row):
    """Start playback at the first whole sample. A gap resets the playout clock."""
    if not isinstance(row, dict):
        raise ValueError("expected a stream record")
    rate, chunks, ms = (row.get(k) for k in ("rate", "chunks", "ms"))
    if (
        not isinstance(row.get("id"), str)
        or not row["id"].strip()
        or type(rate) is not int
        or rate < 1
        or not _number(row.get("start_ms"))
        or not _number(ms)
        or ms <= 0
        or not isinstance(chunks, list)
        or not chunks
        or type(row.get("concurrency")) is not int
        or row["concurrency"] < 1
        or type(row.get("run", 0)) is not int
        or row.get("run", 0) < 0
        or row.get("arm", "candidate") not in ("reference", "candidate")
        or row.get("phase", "warm") not in ("first", "warm")
    ):
        raise ValueError("invalid speech stream metadata")
    if "pcm_sha256" in row and (
        not isinstance(row["pcm_sha256"], str)
        or not re.fullmatch(r"[a-f0-9]{64}", row["pcm_sha256"])
    ):
        raise ValueError("invalid PCM digest")
    previous = end = stalled = 0.0
    samples = 0
    for chunk in chunks:
        if not isinstance(chunk, list) or len(chunk) != 2:
            raise ValueError("expected [arrival_ms, sample_count] chunks")
        at, count = chunk
        if not _number(at) or not previous <= at <= ms or type(count) is not int or count < 1:
            raise ValueError("invalid arrival time or sample count")
        if samples:
            stalled += max(0, at - end)
        end = max(end, at) + count * 1000 / rate
        samples += count
        previous = at
    audio_s = samples / rate
    return dict(
        ttfa_ms=chunks[0][0],
        ms=ms,
        audio_s=audio_s,
        rtf=ms / 1000 / audio_s,
        stall_ms=stalled,
        start=row["start_ms"],
        end=row["start_ms"] + ms,
    )


def _cohort(records, concurrency, ttfa_ms):
    runs = defaultdict(list)
    for (run, _), record in records.items():
        runs[run].append(record)
    spans, rates = [], []
    peak = 0
    for group in runs.values():
        span = max(r["end"] for r in group) - min(r["start"] for r in group)
        if len(group) < concurrency or span <= 0:
            raise ValueError("too few requests or invalid run span")
        events = [(r["start"], 1) for r in group] + [(r["end"], -1) for r in group]
        active = 0
        for _, change in sorted(events):
            active += change
            peak = max(peak, active)
        if peak > concurrency:
            raise ValueError("trace exceeds declared concurrency")
        spans.append(span / 1000)
        rates.append(len(group) * 1000 / span)
    rows = list(records.values())
    durations = math.fsum(r["audio_s"] for r in rows)
    first = [r["ttfa_ms"] for r in rows]
    metrics = dict(
        concurrency=concurrency,
        peak_inflight=peak,
        requests=len(rows),
        runs=len(runs),
        ttfa_ms=_percentiles(first),
        wall_ms=_percentiles([r["ms"] for r in rows]),
        audio_s=durations,
        rtf=math.fsum(r["ms"] for r in rows) / 1000 / durations,
        rtf_percentiles=_percentiles([r["rtf"] for r in rows]),
        stall_rate=sum(r["stall_ms"] > 0 for r in rows) / len(rows),
        stall_ms=math.fsum(r["stall_ms"] for r in rows),
        requests_per_s=len(rows) / math.fsum(spans),
        audio_s_per_s=durations / math.fsum(spans),
        run_requests_per_s=rates,
    )
    if len(rates) > 1:
        metrics["baseline_spread"] = (max(rates) - min(rates)) / median(rates)
    if ttfa_ms is not None:
        metrics["ttfa_misses"] = sum(x >= ttfa_ms for x in first)
    return metrics


def summarize(rows, ttfa_ms=None, max_stall_rate=None, check_repeat=False, *, buffer_ms=None):
    """Pool repeated runs by adding run spans, never summing concurrent latencies."""
    if buffer_ms is not None and not _number(buffer_ms):
        raise ValueError("use a nonnegative finite playout buffer in ms")
    groups = defaultdict(dict)
    first, digests = {}, {}
    rates = set()
    for row in rows:
        measured = _measure(row)
        if buffer_ms is not None:
            # At unit playback speed the total zero-buffer stall is the greatest
            # cumulative shortfall. Subtract the initial wait once per request.
            measured["playout_ms"] = measured["ttfa_ms"] + buffer_ms
            measured["stall_ms"] = max(0.0, measured["stall_ms"] - buffer_ms)
        rates.add(row["rate"])
        arm, concurrency = row.get("arm", "candidate"), row["concurrency"]
        if row.get("phase") == "first":
            if arm in first or concurrency != 1:
                raise ValueError("one first request per arm")
            first[arm] = measured
            continue
        key = (row.get("run", 0), row["id"])
        group = groups[arm, concurrency]
        if key in group:
            raise ValueError("duplicate stream request")
        group[key] = measured
        digests[arm, concurrency, key] = row.get("pcm_sha256")
    arms = {arm for arm, _ in groups}
    if "candidate" not in arms or set(first) - arms or len(rates) != 1:
        raise ValueError("need warm candidate streams at one sample rate")
    levels = sorted({c for _, c in groups})
    repeats = 0
    if check_repeat:
        for arm in arms:
            values = [digest for (label, _, _), digest in digests.items() if label == arm]
            if len(values) < 2 or not all(values):
                raise ValueError("repeat check requires at least two warm PCM digests per arm")
            repeats += sum(v != values[0] for v in values)
    mismatches = 0
    curve = []
    missed = False
    baseline = {}
    for c in levels:
        candidate = groups["candidate", c]
        if not candidate:
            raise ValueError("missing concurrency level")
        if "reference" in arms:
            if groups["reference", c].keys() != candidate.keys():
                raise ValueError("unpaired stream requests")
            for key in candidate:
                a, b = (digests[arm, c, key] for arm in ("reference", "candidate"))
                if not a or not b:
                    raise ValueError("paired streams require PCM digests")
                mismatches += a != b
        for arm in sorted(arms):
            metrics = _cohort(groups[arm, c], c, ttfa_ms)
            if buffer_ms is not None:
                metrics["playout_ms"] = _percentiles(
                    [r["playout_ms"] for r in groups[arm, c].values()]
                )
            if c == 1:
                baseline[arm] = metrics["requests_per_s"]
            if arm in baseline:
                metrics["throughput_vs_c1"] = metrics["requests_per_s"] / baseline[arm]
            if arm == "candidate":
                missed |= bool(metrics.get("ttfa_misses")) or (
                    max_stall_rate is not None and metrics["stall_rate"] > max_stall_rate
                )
            curve.append(dict(arm=arm, **metrics))
    parity = "unobserved" if "reference" not in arms else "different" if mismatches else "identical"
    verdict = (
        "DIVERGED"
        if mismatches or repeats
        else "SLO_MISSED"
        if missed
        else ("IDENTICAL" if parity == "identical" or check_repeat else "MEASURED")
    )
    slo = dict(ttfa_ms=ttfa_ms, max_stall_rate=max_stall_rate, missed=missed)
    if buffer_ms is not None:
        slo["buffer_ms"] = buffer_ms
    return dict(
        verdict=verdict,
        codebooks="unobserved",
        pcm=parity,
        repeat_mismatches=repeats if check_repeat else None,
        pcm_mismatches=mismatches if parity != "unobserved" else None,
        rate=rates.pop(),
        first_requests=first,
        curve=curve,
        slo=slo,
    )
