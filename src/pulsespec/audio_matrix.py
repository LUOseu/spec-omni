"""Prespecified QA workloads and controls for single-GPU Qwen3-Omni measurements."""

import hashlib
from collections import defaultdict

LEVELS = (1, 2, 4, 8, 16)


def plan():
    """Each individual Full / policy comparison has an ABBA subsequence."""
    policies = [("full", None)] + [
        (method, ratio) for method in ("uniform", "triage", "tetris") for ratio in (0.50, 0.25)
    ]
    runs = [dict(name="native", method="native", ratio=None, baseline=None)]
    for repeat, ordering in enumerate((policies, reversed(policies)), 1):
        for method, ratio in ordering:
            label = method if ratio is None else f"{method}-{int(100 * ratio)}"
            runs.append(
                dict(
                    name=f"{label}-{repeat}",
                    method=method,
                    ratio=ratio,
                    baseline=f"full-{repeat}" if ratio else "native",
                )
            )
    return runs


def workloads(dataset, rows, warmup=None):
    """Return priming, independent-recording timing and whole quality workloads."""
    if any(row["task"] != "qa" for row in rows):
        raise ValueError("matrix expects QA inputs")
    by_clip = defaultdict(list)
    for row in rows:
        by_clip[row["audio_id"]].append(row)
    if dataset == "race":
        if warmup is not None or len(by_clip) != 20:
            raise ValueError("use the first 20 rebuilt RACE recordings and no external warmup")
        groups = list(by_clip.values())
        # First two recordings were already used in development. Keep them out of evaluation.
        warmup = [group[0] for group in groups[2:4]]
        curve = [group[0] for group in groups[4:]]
        quality = [question for group in groups[4:] for question in group]
    elif dataset == "mmau":
        if len(rows) != 1000 or not warmup:
            raise ValueError("MMAU requires all 1,000 questions and a separate warmup manifest")
        if any(r["audio_id"] in by_clip for r in warmup):
            raise ValueError("warmup and evaluation audio overlap")
        categories = defaultdict(list)
        counts = set()
        for row in sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest()):
            group = categories[row["category"]]
            if len(group) < 16 and row["audio_id"] not in counts:
                group.append(row)
                counts.add(row["audio_id"])
        if len(categories) != 3 or len(counts) != 48:
            raise ValueError("expected three categories with 16 distinct recordings apiece")
        curve = [categories[k][i] for i in range(16) for k in sorted(categories)]
        quality = rows
    else:
        raise ValueError("unknown QA dataset")
    return warmup, curve, quality


def peak(records):
    """Count overlapping client intervals on different recordings, half-open at the end."""
    events = []
    limit = records[0]["concurrency"]
    for row in records:
        if row["concurrency"] != limit or row["e2e_ms"] <= 0:
            raise ValueError("invalid client interval")
        start, clip = row["start_ms"], row["audio_id"]
        events.extend([(start, 1, clip), (start + row["e2e_ms"], -1, clip)])
    observed, active = 0, set()
    for _, sign, clip in sorted(events):
        if sign < 0:
            active.remove(clip)
            continue
        if clip in active or len(active) >= limit:
            raise ValueError("concurrency or serial clip constraint violated")
        active.add(clip)
        observed = max(observed, len(active))
    return observed


def sampled(timing):
    """Check a single nvidia-smi log with relative launch and client boundaries."""
    ready, before, done = (timing[k] for k in ("ready_ms", "before_ms", "done_ms"))
    if not (0 < ready <= before < done):
        raise ValueError("invalid collection boundaries")
    previous, largest = 0, 0
    setup, active = [], []
    for t, memory, util in timing["device"]:
        if (
            not all(type(v) is int for v in (t, memory, util))
            or not previous <= t <= done
            or memory < 0
            or not 0 <= util <= 100
        ):
            raise ValueError("invalid device sample")
        largest = max(largest, t - previous)
        previous = t
        if t <= ready:
            setup.append(memory)
        if t >= before:
            active.append(memory)
    largest = max(largest, done - previous)
    if not setup or not active or largest > 2500:
        raise ValueError("missing device samples or a gap over five nominal intervals")
    return dict(
        ready_ms=ready,
        client_window_ms=done - before,
        load_peak_mib=max(setup),
        active_peak_mib=max(active),
        samples=len(timing["device"]),
        max_interval_ms=largest,
    )
