"""Sample fixed-budget SGLang QA groups and audit their binary rewards. No optimization."""

import argparse
import base64
import hashlib
import http.client
import json
import math
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pulsespec.audio_bench import (
    _join_trace,
    _stream,
    _usage,
    _validate_method,
    _validate_trace,
    read_manifest,
    score,
)
from pulsespec.audio_budget import METHODS

MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"


def draw(port, messages, item):
    body = json.dumps(
        dict(
            messages=messages,
            model=MODEL,
            rid=item["rid"],
            seed=item["seed"],
            n=1,
            temperature=item["temperature"],
            top_k=-1,
            top_p=1.0,
            max_tokens=item["max_tokens"],
            stream=True,
            stream_options={"include_usage": True},
        )
    ).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"{item['rid']}: HTTP {response.status}")
            item.update(_stream(response, start))
        item["e2e_ms"] = (time.perf_counter() - start) * 1000
        return item
    finally:
        conn.close()


def rewards(group):
    """Reward an exact, naturally terminated choice. Mask incomplete and constant groups."""
    results = []
    for row in group:
        text = row["response"]
        exact = score("qa", row["answer"], text)["correct"]
        legal = exact or any(score("qa", letter, text)["correct"] for letter in row["letters"])
        capped = row["finish_reason"] == "length"
        results.append(
            dict(
                exact_match=exact,
                capped=capped,
                valid=legal and not capped,
                reward=int(exact and not capped),
            )
        )
    mean = sum(r["reward"] for r in results) / len(group)
    active = all(r["valid"] for r in results) and 0 < mean < 1
    for result in results:
        result.update(
            group_reward=mean, active=active, advantage=result["reward"] - mean if active else 0.0
        )
    return results


def collect(args):
    rows = read_manifest(args.manifest)
    if any(row["task"] != "qa" for row in rows):
        raise ValueError("rollout sampling requires a QA-only manifest")
    ratio = 1.0 if args.method == "full" and args.ratio is None else args.ratio
    _validate_method(args.method, ratio)
    size = args.group_size
    if not (2 <= size <= 16 and 0.01 <= args.temperature <= 2 and args.max_tokens > 0):
        raise ValueError("expected 2–16 samples, temperature in [0.01,2] and positive max_tokens")
    if args.seed < 0 or args.seed + size * len(rows) > 2**63:
        raise ValueError("request seeds must fit nonnegative signed 64-bit integers")
    if not args.trace.is_file() or args.out.with_suffix(".summary.json").exists():
        raise ValueError("use an existing server trace and fresh output paths")
    run = uuid.uuid4().hex
    records = []
    with args.out.open("x", encoding="utf-8") as file, ThreadPoolExecutor(max_workers=size) as pool:
        origin = time.perf_counter()
        for index, row in enumerate(rows):
            start = time.perf_counter()
            audio = row["audio"].read_bytes()
            content = [
                dict(
                    type="input_audio",
                    input_audio=dict(format="wav", data=base64.b64encode(audio).decode()),
                ),
                dict(type="text", text=row["prompt"]),
            ]
            common = dict(
                id=row["id"],
                audio_id=row["audio_id"],
                answer=row["answer"],
                letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(row["choices"])],
                prompt_sha256=hashlib.sha256(row["prompt"].encode()).hexdigest(),
                audio_sha256=hashlib.sha256(audio).hexdigest(),
                run_id=run,
                groups=len(rows),
                group_size=size,
                method=args.method,
                ratio=ratio,
                model=MODEL,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
            futures = []
            for sample in range(size):
                n = index * size + sample
                item = dict(common, rid=f"{run}-{n}", sample=sample, seed=args.seed + n)
                futures.append(
                    pool.submit(draw, args.port, [dict(role="user", content=content)], item)
                )
            group = [f.result() for f in futures]
            end = time.perf_counter()
            for item, result in zip(group, rewards(group), strict=True):
                item.update(result, group_ms=(end - start) * 1000, elapsed_ms=(end - origin) * 1000)
                file.write(json.dumps(item, allow_nan=False) + "\n")
            file.flush()
            records.extend(group)
    _join_trace(records, args.trace, args.out)
    return audit(records)


def audit(records):
    if not records:
        raise ValueError("empty rollout log")
    first = records[0]
    size = first["group_size"]
    if not 2 <= size <= 16 or len(records) != first["groups"] * size:
        raise ValueError("incomplete rollout log")
    if first["method"] not in ("full", *METHODS) or first["model"] != MODEL:
        raise ValueError("expected fixed-budget Qwen3-Omni service")
    if not (
        0.01 <= first["temperature"] <= 2
        and type(first["max_tokens"]) is int
        and first["max_tokens"] > 0
        and type(first["seed"]) is int
        and 0 <= first["seed"] <= 2**63 - len(records)
    ):
        raise ValueError("invalid sampler settings")
    _validate_method(first["method"], first["ratio"])
    fixed = (
        "run_id",
        "model",
        "method",
        "ratio",
        "temperature",
        "max_tokens",
        "group_size",
        "groups",
    )
    shared = (
        "id",
        "audio_id",
        "answer",
        "letters",
        "audio_sha256",
        "prompt_sha256",
        "group_ms",
        "elapsed_ms",
    )
    elapsed = 0
    seen = set()
    for i in range(0, len(records), size):
        group = records[i : i + size]
        head = group[0]
        if (
            head["id"] in seen
            or len(head["letters"]) < 2
            or not "ABCDEFGHIJKLMNOPQRSTUVWXYZ".startswith(head["letters"])
            or head["answer"] not in list(head["letters"])
        ):
            raise ValueError("duplicate group or invalid reference")
        seen.add(head["id"])
        if not (
            0 < head["group_ms"] <= head["elapsed_ms"] - elapsed + 1e-5
            and math.isfinite(head["elapsed_ms"])
        ):
            raise ValueError("invalid group timing")
        elapsed = head["elapsed_ms"]
        for j, (r, expected) in enumerate(zip(group, rewards(group), strict=True)):
            if any(r[k] != first[k] for k in fixed) or any(r[k] != head[k] for k in shared):
                raise ValueError("mixed runs or questions")
            if (
                r["sample"] != j
                or r["rid"] != f"{first['run_id']}-{i + j}"
                or r["seed"] != first["seed"] + i + j
            ):
                raise ValueError("sample identity or seed mismatch")
            if (
                r["finish_reason"] not in ("stop", "length")
                or not 0 < r["ttft_ms"] <= r["e2e_ms"] <= r["group_ms"]
            ):
                raise ValueError("invalid completion or timing")
            _validate_trace(r, r["trace"])
            if r["trace"]["namespace"] != first["trace"]["namespace"]:
                raise ValueError("mixed server configurations")
            if r["trace"]["source_tokens"] != head["trace"]["source_tokens"]:
                raise ValueError("inconsistent audio length within group")
            expected.update(_usage(r["usage"] or {}))
            if any(r[k] != v or type(r[k]) is not type(v) for k, v in expected.items()):
                raise ValueError("reward or usage mismatch")
    valid = sum(r["valid"] for r in records)
    active = sum(r["active"] for r in records)
    cached = [r["cached_tokens"] for r in records if r["cached_tokens"] is not None]
    return dict(
        groups=len(seen),
        rollouts=len(records),
        active_groups=active // size,
        reward_mean=sum(r["reward"] for r in records) / len(records),
        valid=valid,
        capped=sum(r["capped"] for r in records),
        valid_rollouts_per_s=1000 * valid / elapsed,
        active_rollouts_per_s=1000 * active / elapsed,
        wall_s=elapsed / 1000,
        slowest_group_ms=max(r["group_ms"] for r in records),
        cached_tokens=sum(cached) if len(cached) == len(records) else None,
        cache_reports=len(cached),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--check", type=Path, help="audit a saved JSONL offline")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--method", choices=("full", *METHODS), default="full")
    parser.add_argument("--ratio", type=float)
    args = parser.parse_args()
    try:
        if args.check:
            summary = audit([json.loads(line) for line in args.check.read_text().splitlines()])
        else:
            if not args.out or not args.trace or not 0 < args.port < 65536:
                parser.error("sampling requires --out, --trace and a valid port")
            summary = collect(args)
            with args.out.with_suffix(".summary.json").open("x") as file:
                file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
