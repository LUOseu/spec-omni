"""Prespecified QA workloads and controls for single-GPU Qwen3-Omni measurements."""

import gzip
import hashlib
import json
import math
import re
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


def measurement(rows, baseline, samples, *, level, method, ratio, partial=False):
    """Report one homogeneous warm QA cohort and preserve paired gains and losses."""
    from .audio_bench import compare_rows, validate_rows

    records = validate_rows(rows)
    if any(
        r["method"] != method
        or r["ratio"] != (1.0 if ratio is None else ratio)
        or r["concurrency"] != level
        or r["order"] != "grouped"
        or r["task"] != "qa"
        or r["temperature"] != 0
        or r["max_tokens"] != 16
        or r["audio_id"] != r["audio_sha256"]
        or ("trace" in r) != (method != "native")
        for r in rows
    ):
        raise ValueError("unexpected QA settings or missing server trace")
    if not samples or any(
        s["foreign"] != 0 or s["workers"] < 1 or s["used_mib"] <= 0 or not 0 <= s["util_pct"] <= 100
        for s in samples
    ):
        raise ValueError("missing or shared GPU during active requests")
    seen = set()
    for row in sorted(rows, key=lambda x: x["start_ms"]):
        expected = "followup" if row["audio_id"] in seen else "first"
        if row["phase"] != expected:
            raise ValueError("invalid first/followup order")
        seen.add(row["audio_id"])
    pair = compare_rows(baseline, records)
    metrics = pair["candidate"]
    usage = metrics["usage"]
    by_category = defaultdict(lambda: [0, 0])
    for row in rows:
        counts = by_category[row["category"]]
        counts[0] += row["correct"]
        counts[1] += 1
    return dict(
        requests=len(rows),
        recordings=len({r["audio_id"] for r in rows}),
        correct=sum(r["correct"] for r in rows),
        categories=dict(sorted(by_category.items())),
        accuracy_ci95=metrics["accuracy_ci95"],
        capped=metrics["capped"],
        failed=metrics["failed"],
        changed=len(pair["changed_ids"]),
        lost=pair["qa_regressions"],
        recovered=pair["qa_recoveries"],
        accuracy_delta_ci95=pair["accuracy_delta_ci95"],
        peak_inflight=peak(rows),
        phases={
            key: dict(
                requests=part["requests"],
                cached=part["usage"]["cached_tokens"],
                prompt=part["usage"]["prompt_tokens"],
                ttft_ms=[round(part["ttft"][k + "_ms"], 2) for k in ("p50", "p95", "p99")],
            )
            for key, part in metrics["by_phase"].items()
        },
        timing_status="client_only" if partial else "sampled",
        device_peak_mib=None if partial else max(r["used_mib"] for r in samples),
        ttft_ms=[round(metrics["ttft"][k + "_ms"], 2) for k in ("p50", "p95", "p99")],
        e2e_ms=[round(metrics["latency"][k + "_ms"], 2) for k in ("p50", "p95", "p99")],
        wall_s=round(metrics["wall_s"], 4),
        requests_per_s=round(metrics["requests_per_s"], 5),
        correct_per_s=round(metrics["correct_per_s"], 5),
        source=usage.get("source_tokens", usage["audio_tokens"]),
        kept=usage.get("kept_tokens", usage["audio_tokens"]),
        cached=usage["cached_tokens"],
        prompt=usage["prompt_tokens"],
    )


def device_log(samples, cohorts, *, allow_gaps=False):
    """Keep incomplete sampling explicit. Never accept observed sharing or a missing phase."""
    previous = largest = 0
    last_phase = "startup"
    gaps = defaultdict(list)
    phases = defaultdict(list)
    allowed = {"startup", "reset", "validation", *cohorts}
    for s in samples:
        if (
            s["phase"] not in allowed
            or s["foreign"] != 0
            or type(s["ms"]) is not int
            or s["ms"] < previous
            or not 0 <= s["util_pct"] <= 100
            or s["workers"] < 0
            or s["used_mib"] < 0
        ):
            raise ValueError("device changed, shared use or invalid telemetry")
        interval = s["ms"] - previous
        if interval > 2500:
            for label in dict.fromkeys((last_phase, s["phase"])):
                gaps[label].append(interval)
        largest = max(largest, interval)
        previous, last_phase = s["ms"], s["phase"]
        phases[s["phase"]].append(s)
    if (gaps and not allow_gaps) or any(not phases[phase] for phase in ["startup", *cohorts]):
        raise ValueError("missing device samples during a required phase")
    stats = dict(
        samples=len(samples),
        max_interval_ms=largest,
        startup_peak_mib=None
        if "startup" in gaps
        else max(s["used_mib"] for s in phases["startup"]),
    )
    if gaps:
        stats["gaps_ms"] = dict(gaps)
    return phases, stats


def verify_curve(curve, quality, *, expected_count):
    """The concurrency curve reuses questions. Never double-count them as quality trials."""
    keyed = {r["id"]: r for r in quality}
    if len(curve) != expected_count or len({r["audio_id"] for r in curve}) != expected_count:
        raise ValueError("need a distinct recording for every timing question")
    for row in curve:
        if row["id"] not in keyed or any(
            row[k] != keyed[row["id"]][k]
            for k in ("category", "audio_id", "answer", "prompt_sha256")
        ):
            raise ValueError("timing question differs from quality pass")


def read_launch(folder, name):
    """Read one self-contained service lifetime, including startup and all cold-cache runs."""
    with gzip.open(folder / f"{name}.json.gz", "rt", encoding="utf-8") as file:
        data = json.load(file)
    keys = {"warmup", "c1"}
    if name != "native":
        keys.update(f"c{level}" for level in LEVELS)
        keys.add("quality")
    if data["name"] != name or not 0 < data["ready_s"] < math.inf or data["cohorts"].keys() != keys:
        raise ValueError(f"{name}: invalid launch record")
    return data


def assess(folder, *, allow_gaps=False):
    """Regenerate the per-arm results and paired comparisons for a published QA matrix."""
    from .audio_bench import validate_rows

    protocol = json.loads((folder / "protocol.json").read_text())
    lengths = protocol["samples"]
    dataset = protocol["dataset"]
    expected = {"race": [2, 16, 50], "mmau": [7, 48, 1000]}
    if (
        dataset not in expected
        or protocol["records"] != expected[dataset]
        or protocol["levels"] != list(LEVELS)
        or protocol["runs"] != plan()
        or protocol["quality_concurrency"] != 16
        or protocol["native_concurrency"] != 1
        or protocol["cache"] != "on, flushed between runs"
        or protocol["cpu_offload_gb"] < 0
        or not all(
            re.fullmatch(r"[a-f0-9]{64}", digest) and type(n) is int and n > 0
            for digest, n in lengths.items()
        )
    ):
        raise ValueError("unrecognized measurement protocol")
    if {p.name for p in folder.iterdir()} != {
        "protocol.json",
        *[r["name"] + ".json.gz" for r in plan()],
    }:
        raise ValueError("incomplete or unexpected matrix files")
    controls = {name: read_launch(folder, name) for name in ("native", "full-1", "full-2")}
    quality = controls["full-1"]["cohorts"]["quality"]
    audio = {r["audio_id"] for r in quality}
    warm = {r["audio_id"] for r in controls["native"]["cohorts"]["warmup"]}
    if warm & audio or warm | audio != lengths.keys():
        raise ValueError("overlapping or incomplete input inventory")
    if dataset == "race":
        curve = [
            r for r in sorted(quality, key=lambda r: r["manifest_index"]) if r["phase"] == "first"
        ]
    else:
        _, curve, _ = workloads(dataset, quality, controls["native"]["cohorts"]["warmup"])
    curve_ids = [r["id"] for r in curve]
    warm_ids = {r["id"] for r in controls["native"]["cohorts"]["warmup"]}
    records, seen = {}, set()
    namespaces, first_pass, repeat_changes = {}, {}, {}
    responses = 0
    n_warm, n_curve, n_quality = protocol["records"]
    for entry in plan():
        name, method = entry["name"], entry["method"]
        data = controls[name] if name in controls else read_launch(folder, name)
        cohorts = data["cohorts"]
        phases, stats = device_log(data["device"], cohorts, allow_gaps=allow_gaps)
        measured = dict(ready_s=round(data["ready_s"], 3), telemetry=stats, cohorts={})
        for key, rows in cohorts.items():
            if not rows or rows[0]["run_id"] in seen:
                raise ValueError("missing or repeated request batch")
            seen.add(rows[0]["run_id"])
            responses += len(rows)
            if key == "warmup":
                level = 1
                if len(rows) != n_warm or {r["id"] for r in rows} != warm_ids:
                    raise ValueError("warmup question mismatch")
            elif key == "quality":
                level = 16
                if len(rows) != n_quality:
                    raise ValueError("incomplete quality workload")
            else:
                level = int(key[1:])
                verify_curve(rows, quality, expected_count=n_curve)
                if [r["id"] for r in sorted(rows, key=lambda r: r["manifest_index"])] != curve_ids:
                    raise ValueError("incorrect timing sample or question order")
            if method == "native" or (method == "full" and key in ("c1", "warmup")):
                control = "native"
            elif method == "full":
                control = "full-1"
            else:
                control = entry["baseline"]
            baseline = validate_rows(controls[control]["cohorts"][key])
            row = measurement(
                rows,
                baseline,
                phases[key],
                level=level,
                method=method,
                ratio=entry["ratio"],
                partial=key in stats.get("gaps_ms", {}),
            )
            if method != "native":
                policy, repeat = name.rsplit("-", 1)
                namespace = rows[0]["trace"]["namespace"]
                if namespace != namespaces.setdefault(policy, namespace) or len(
                    set(namespaces.values())
                ) != len(namespaces):
                    raise ValueError("unstable or aliased policy namespace")
                if key == "quality":
                    outputs = {r["id"]: (r["response"], r["finish_reason"]) for r in rows}
                    if repeat == "1":
                        first_pass[policy] = outputs
                    else:
                        repeat_changes[policy] = sum(
                            answer != first_pass[policy][qid] for qid, answer in outputs.items()
                        )
            if name == "full-1" and key == "c1" and (row["changed"] or row["capped"]):
                raise ValueError("native and full c1 controls differ")
            measured["cohorts"][key] = dict(baseline=control, **row)
        records[name] = measured
    return dict(
        recordings=len(audio),
        responses=responses,
        repeat_changes=repeat_changes,
        audio_s=round(sum(lengths[key] for key in audio) / 16000, 3),
        clients=records,
    )
