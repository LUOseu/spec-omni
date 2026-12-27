"""Paired greedy trace audit. Standard library only, zero-based indices."""

from __future__ import annotations

import json
import math
from itertools import zip_longest
from pathlib import Path
from statistics import median


def _check_ids(values):
    if (
        not isinstance(values, list)
        or not values
        or any(type(t) is not int or t < 0 for t in values)
    ):
        raise ValueError("expected nonempty lists of unsigned integer token IDs")


def read_traces(path):
    """One completed request per line. Order between files is irrelevant."""
    records = {}
    with Path(path).open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
                rid = row.get("id")
                if not isinstance(rid, str) or not rid.strip() or rid in records:
                    raise ValueError("missing, blank or duplicate request ID")
                if not isinstance(row.get("stop"), str) or not row["stop"].strip():
                    raise ValueError("expected a stop reason")
                tokens = row.get("tokens")
                if not isinstance(tokens, list) or not tokens:
                    raise ValueError("empty or missing tokens")
                if isinstance(tokens[0], list):
                    for frame in tokens:
                        _check_ids(frame)
                        if len(frame) != len(tokens[0]):
                            raise ValueError("ragged frames")
                else:
                    _check_ids(tokens)
                if "ms" in row:
                    ms = row["ms"]
                    if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                        raise ValueError("expected positive finite ms")
                records[rid] = row
            except (ValueError, OverflowError) as e:
                raise ValueError(f"{path}:{i}: {e}") from e
    if not records:
        raise ValueError(f"{path}: no traces")
    return records


def _first(a, b):
    for i, (x, y) in enumerate(zip_longest(a, b)):
        if x != y:
            if x is None or y is None:
                return dict(kind="length", index=i, reference=len(a), candidate=len(b))
            if isinstance(x, list) and isinstance(y, list):
                mismatch = _first(x, y)
                return dict(
                    kind="codebook" if mismatch["kind"] == "token" else "width",
                    frame=i,
                    book=mismatch["index"],
                    reference=mismatch["reference"],
                    candidate=mismatch["candidate"],
                )
            if isinstance(x, list) or isinstance(y, list):
                raise ValueError("cannot compare frames with a flat sequence")
            return dict(kind="token", index=i, reference=x, candidate=y)
    return None


def latency(samples, deadline=None):
    if not samples or any(x <= 0 or not math.isfinite(x) for x in samples):
        raise ValueError("positive finite latency samples required")
    result = dict(
        p50_ms=median(samples), p95_ms=sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
    )
    if deadline is not None:
        if not math.isfinite(deadline) or deadline <= 0:
            raise ValueError("deadline must be positive and finite")
        result["misses"] = sum(x >= deadline for x in samples)
    return result


def compare(reference, candidate, deadline=None):
    return compare_records(read_traces(reference), read_traces(candidate), deadline)


def compare_records(a, b, deadline=None):
    if a.keys() != b.keys():
        raise ValueError(
            f"unpaired requests: missing={sorted(a.keys() - b.keys())}, extra={sorted(b.keys() - a.keys())}"
        )
    diffs = []
    for rid, row in a.items():
        other = b[rid]
        mismatch = _first(row["tokens"], other["tokens"])
        if mismatch is None and row["stop"] != other["stop"]:
            mismatch = dict(kind="stop", reference=row["stop"], candidate=other["stop"])
        if mismatch:
            diffs.append(dict(id=rid, **mismatch))
    report = dict(
        verdict="DIVERGED" if diffs else "IDENTICAL",
        requests=len(a),
        exact=len(a) - len(diffs),
        first_differences=diffs,
    )
    timed = sum("ms" in row for group in (a, b) for row in group.values())
    if timed or deadline is not None:
        if timed != 2 * len(a):
            raise ValueError("timing requires ms on every record on both sides")
        left, right = ([group[rid]["ms"] for rid in a] for group in (a, b))
        report["reference"] = latency(left, deadline)
        report["candidate"] = latency(right, deadline)
        if deadline is not None:
            report["deadline_ms"] = deadline
        if not diffs:
            report["total_speedup"] = math.fsum(left) / math.fsum(right)
    return report
