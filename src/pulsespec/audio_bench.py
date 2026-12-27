"""Measure audio-in, text-out SGLang requests over the streaming Chat Completions API."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import random
import re
import tempfile
import time
import uuid
import wave
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlsplit

from .audio_budget import (
    BANDIT_FORMAT,
    METHODS,
    POLICY_FORMAT,
    RATIOS,
    SERVING_METHODS,
    keep_count,
    validate_features,
)
from .audit import latency


def _words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def _edits(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        row = [i]
        for j, guess in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (word != guess)))
        previous = row
    return previous[-1]


def score(task, answer, response):
    if task == "qa":
        letter = re.fullmatch(r"(?:ANSWER\s*:\s*)?\(?([A-Z])\)?[.。]?", response.strip().upper())
        return {"correct": bool(letter and letter[1] == answer)}
    reference = _words(answer)
    if task != "asr" or not reference:
        raise ValueError("expected English ASR reference")
    return {"words": len(reference), "edits": _edits(reference, _words(response))}


def _nonempty(value):
    return isinstance(value, str) and value.strip()


def _prompt(row):
    if row["task"] == "asr":
        score("asr", row["answer"], "")
        return row["question"]
    options = row.get("choices")
    if row["task"] != "qa" or not isinstance(options, list) or not 2 <= len(options) <= 26:
        raise ValueError("expected asr or qa with 2 to 26 choices")
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options)]
    if not all(map(_nonempty, options)) or row["answer"] not in list(letters):
        raise ValueError("expected choices and one valid uppercase answer letter")
    return "\n".join(
        [row["question"]]
        + [f"{letter}. {option}" for letter, option in zip(letters, options, strict=True)]
        + ["Reply with only the letter of the correct option."]
    )


def read_manifest(path):
    path = Path(path)
    rows, seen, recordings = [], set(), {}
    with path.open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            try:
                row = json.loads(line)
                fields = ("id", "audio_id", "task", "category", "answer", "audio", "question")
                if not isinstance(row, dict) or not all(_nonempty(row.get(k)) for k in fields):
                    raise ValueError(f"expected nonempty strings for {fields}")
                if row["id"] in seen:
                    raise ValueError("duplicate id")
                seen.add(row["id"])
                if "features" in row:
                    validate_features(row["features"])
                row["prompt"] = _prompt(row)
                wav = (path.parent / row["audio"]).resolve()
                if row["audio_id"] in recordings:
                    if recordings[row["audio_id"]] != wav:
                        raise ValueError("inconsistent path for one audio_id")
                else:
                    with wave.open(str(wav), "rb") as audio:
                        if audio.getparams()[:3] != (1, 2, 16000) or audio.getnframes() == 0:
                            raise ValueError("expected nonempty 16 kHz mono PCM16 WAV")
                    recordings[row["audio_id"]] = wav
                row["audio"] = wav
                rows.append(row)
            except (ValueError, wave.Error, EOFError, OSError, OverflowError) as e:
                raise ValueError(f"{path}:{i}: {e}") from e
    if not rows:
        raise ValueError("empty manifest")
    return rows


def _count(obj, key):
    value = obj.get(key)
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"invalid {key}")
    return value


def _usage(usage):
    if not isinstance(usage, dict):
        raise ValueError("invalid server usage")
    details = usage.get("prompt_tokens_details") or {}
    if not isinstance(details, dict):
        raise ValueError("invalid prompt token details")
    counts = dict(
        prompt_tokens=_count(usage, "prompt_tokens"),
        completion_tokens=_count(usage, "completion_tokens"),
        audio_tokens=_count(details, "audio_tokens"),
        cached_tokens=_count(details, "cached_tokens"),
    )
    for key in ("audio_tokens", "cached_tokens"):
        if None not in (counts[key], counts["prompt_tokens"]) and (
            counts[key] > counts["prompt_tokens"]
        ):
            raise ValueError(f"{key} exceeds prompt length")
    return counts


def _stream(response, start):
    """SGLang sends single-line JSON events followed by a mandatory [DONE] marker."""
    parts, first, finish, usage = [], None, None, {}
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        if "error" in chunk:
            raise ValueError("server returned a stream error")
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("unexpected additional choice")
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if content:
                if first is None:
                    first = time.perf_counter()
                parts.append(content)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    else:
        raise ValueError("missing [DONE]")
    if first is None or finish not in ("stop", "length"):
        raise ValueError("missing answer or invalid stop reason")
    return dict(
        ttft_ms=(first - start) * 1000,
        response="".join(parts),
        finish_reason=finish,
        usage=usage or None,
        **_usage(usage),
    )


def _request(row, record, base, timeout, origin):
    before = time.perf_counter()
    audio = row["audio"].read_bytes()
    record["audio_sha256"] = hashlib.sha256(audio).hexdigest()
    record["prompt_sha256"] = hashlib.sha256(row["prompt"].encode()).hexdigest()
    content = [
        dict(
            type="input_audio",
            input_audio=dict(data=base64.b64encode(audio).decode(), format="wav"),
        ),
        dict(type="text", text=row["prompt"]),
    ]
    body = json.dumps(
        dict(
            model=record["model"],
            rid=record["rid"],
            messages=[dict(role="user", content=content)],
            stream=True,
            stream_options=dict(include_usage=True),
            max_tokens=record["max_tokens"],
            temperature=record["temperature"],
        )
    ).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key := os.getenv("PULSESPEC_AUDIO_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    connect = http.client.HTTPSConnection if base.scheme == "https" else http.client.HTTPConnection
    conn = connect(base.hostname, base.port, timeout=timeout)
    try:
        start = time.perf_counter()
        record["prepare_ms"] = (start - before) * 1000
        record["start_ms"] = (start - origin) * 1000
        conn.request("POST", base.path.rstrip("/") + "/chat/completions", body, headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}")
            record.update(_stream(response, start))
    finally:
        record["e2e_ms"] = (time.perf_counter() - start) * 1000
        conn.close()
    record.update(score(row["task"], row["answer"], record["response"]))


def _schedule(rows, order, concurrency, worker):
    """Keep clip repeats serial except in explicit manifest-order stress tests."""
    groups = defaultdict(deque)
    for row in rows:
        key = row["id"] if order == "manifest" else row["audio_id"]
        groups[key].append(row)
    queue, running, seen = deque(groups), {}, set()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        ordinal = 0
        while queue or running:
            while queue and len(running) < concurrency:
                key = queue.popleft()
                row = groups[key].popleft()
                phase = "followup" if row["audio_id"] in seen else "first"
                seen.add(row["audio_id"])
                running[pool.submit(worker, row, phase, ordinal)] = key
                ordinal += 1
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                key = running.pop(future)
                yield future.result()
                if groups[key]:
                    if order == "grouped":
                        queue.appendleft(key)
                    else:
                        queue.append(key)


def _validate_trace(row, trace):
    if not isinstance(trace, dict) or not _nonempty(trace.get("namespace")):
        raise ValueError("invalid server trace namespace")
    if trace.get("rid") != row["rid"] or trace.get("method") != row["method"]:
        raise ValueError("server trace request or method mismatch")
    ratio = trace.get("ratio")
    if row["method"] == "adaptive":
        if ratio not in (0.5, 0.75, 1.0) or trace.get("selector") not in METHODS:
            raise ValueError("invalid adaptive server trace")
        kind = trace.get("policy_format")
        if kind not in (POLICY_FORMAT, BANDIT_FORMAT):
            raise ValueError("unknown adaptive policy format")
        if kind == BANDIT_FORMAT:
            p = trace.get("action_probabilities")
            limit = trace.get("confidence_threshold")
            if not (
                isinstance(p, list)
                and len(p) == 3
                and all(type(v) in (float, int) and 0 <= v <= 1 for v in p)
                and abs(sum(p) - 1) <= 1e-5
                and type(limit) in (float, int)
                and 0 <= limit <= 1.01
            ):
                raise ValueError("invalid bandit action distribution")
            expected = (0.5, 0.75, 1.0)[p.index(max(p))] if max(p) >= limit else 1.0
            if ratio != expected:
                raise ValueError("bandit action does not match the deployed policy")
    elif ratio != row["ratio"] or row["method"] != trace.get("selector"):
        raise ValueError("server trace budget or selector mismatch")
    if _count(trace, "kept_tokens") != keep_count(trace.get("source_tokens"), ratio):
        raise ValueError("server trace token count mismatch")
    if row["audio_tokens"] is not None and row["audio_tokens"] != trace["kept_tokens"]:
        raise ValueError("server trace token count conflicts with API audio usage")
    budget_ms = trace.get("budget_ms")
    if type(budget_ms) not in (float, int) or not math.isfinite(budget_ms) or budget_ms < 0:
        raise ValueError("invalid server trace budget time")
    if trace.get("features") is not None:
        features = validate_features(trace["features"])
        if "features" in row and row["features"] != features:
            raise ValueError("server trace features conflict with manifest")


def _join_trace(records, trace, out):
    """Keep the original raw HTTP log intact if server telemetry is incomplete."""
    by_rid = {r["rid"]: r for r in records if "error" not in r}
    with Path(trace).open(encoding="utf-8") as file:
        for line in file:
            entry = json.loads(line)
            row = by_rid.get(entry["rid"])
            if row is None:
                continue
            if "trace" in row:
                raise ValueError(f"duplicate trace for {entry['rid']}")
            _validate_trace(row, entry)
            row["trace"] = entry
            if entry.get("features") is not None:
                row["features"] = entry["features"]
    if any("trace" not in r for r in by_rid.values()):
        raise ValueError("missing server trace for a successful request")
    if len({r["trace"]["namespace"] for r in by_rid.values()}) > 1:
        raise ValueError("mixed server trace namespaces")
    with tempfile.TemporaryDirectory(dir=Path(out).parent) as directory:
        enriched = Path(directory) / "joined.jsonl"
        with enriched.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, allow_nan=False) + "\n")
        enriched.replace(out)


def _validate_method(method, ratio):
    allowed = (
        RATIOS
        if method in SERVING_METHODS
        else {
            "native": (1.0,),
            "full": (1.0,),
            "adaptive": (None,),
        }.get(method, ())
    )
    if isinstance(ratio, bool) or ratio not in allowed:
        raise ValueError("invalid server method/ratio combination")


def benchmark(
    rows,
    out,
    *,
    base_url="http://127.0.0.1:30000/v1",
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    method="full",
    ratio=None,
    concurrency=1,
    order="grouped",
    max_tokens=None,
    timeout=300.0,
    trace=None,
):
    """Write one completion or error per input. The caller labels the server configuration."""
    base = urlsplit(base_url)
    if (
        base.scheme not in ("http", "https")
        or not base.hostname
        or base.username
        or base.query
        or base.fragment
    ):
        raise ValueError("expected HTTP(S) API base URL without credentials, query or fragment")
    if not rows or not _nonempty(model) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("expected inputs, model and positive timeout")
    if concurrency < 1 or max_tokens is not None and max_tokens < 1:
        raise ValueError("expected positive concurrency and token cap")
    if order not in ("grouped", "interleaved", "manifest"):
        raise ValueError("unknown request order")
    if method in ("native", "full") and ratio is None:
        ratio = 1.0
    _validate_method(method, ratio)
    if method == "native" and trace is not None:
        raise ValueError("native server has no PulseSpec trace")
    if trace is not None and Path(trace).resolve() == Path(out).resolve():
        raise ValueError("trace and output paths must differ")
    run_id = uuid.uuid4().hex
    order_index = {r["id"]: i for i, r in enumerate(rows)}

    def worker(row, phase, ordinal):
        record = {k: row[k] for k in ("id", "audio_id", "task", "category", "answer")}
        if "features" in row:
            record["features"] = row["features"]
        record.update(
            rid=f"{run_id}-{ordinal}",
            run_id=run_id,
            run_size=len(rows),
            manifest_index=order_index[row["id"]],
            model=model,
            method=method,
            ratio=ratio,
            order=order,
            concurrency=concurrency,
            phase=phase,
            ordinal=ordinal,
            temperature=0,
            max_tokens=max_tokens or (16 if row["task"] == "qa" else 512),
        )
        try:
            _request(row, record, base, timeout, origin)
        except (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError) as e:
            record["error"] = f"{type(e).__name__}: {e}"
        return record

    records = []
    with Path(out).open("x", encoding="utf-8") as file:
        origin = time.perf_counter()
        for result in _schedule(rows, order, concurrency, worker):
            file.write(json.dumps(result, allow_nan=False) + "\n")
            file.flush()
            records.append(result)
    if trace is not None:
        _join_trace(records, trace, out)
    return summarize(records)


def _cluster_ratio(rows, numerator, denominator=None):
    """Ratio of sums and percentile CI, resampling whole recordings with replacement."""
    groups = defaultdict(lambda: [0, 0])
    for row in rows:
        group = groups[row["audio_id"]]
        group[0] += row[numerator]
        group[1] += row[denominator] if denominator else 1
    if not groups:
        return None, None
    values = [groups[k] for k in sorted(groups)]

    def ratio(sample):
        return sum(x[0] for x in sample) / sum(x[1] for x in sample)

    if len(values) == 1:
        return ratio(values), None
    rng = random.Random(0)
    draws = sorted(ratio(rng.choices(values, k=len(values))) for _ in range(1000))
    return ratio(values), [draws[24], draws[974]]


def _latency(samples):
    return dict(**latency(samples), p99_ms=sorted(samples)[math.ceil(0.99 * len(samples)) - 1])


def _metrics(records):
    ok = [r for r in records if "error" not in r]
    qa = [r for r in ok if r["task"] == "qa"]
    asr = [r for r in ok if r["task"] == "asr"]
    usage = {}
    for key in ("prompt_tokens", "completion_tokens", "audio_tokens", "cached_tokens"):
        values = [r[key] for r in ok if r.get(key) is not None]
        usage[key] = sum(values) if values and len(values) == len(ok) else None
        usage[f"{key}_reports"] = len(values)
    if ok and all("trace" in r for r in ok):
        for key in ("source_tokens", "kept_tokens", "budget_ms"):
            usage[key] = sum(r["trace"][key] for r in ok)
        usage["actual_keep_ratio"] = usage["kept_tokens"] / usage["source_tokens"]
        if ok[0]["method"] == "adaptive":
            usage["policy_format"] = ok[0]["trace"]["policy_format"]
            usage["budget_counts"] = {
                str(b): sum(r["trace"]["ratio"] == b for r in ok) for b in (0.5, 0.75, 1.0)
            }
            if usage["policy_format"] == BANDIT_FORMAT:
                usage["low_confidence_fallbacks"] = sum(
                    max(r["trace"]["action_probabilities"]) < r["trace"]["confidence_threshold"]
                    for r in ok
                )
    if usage["prompt_tokens"] and usage["cached_tokens"] is not None:
        usage["cached_fraction"] = usage["cached_tokens"] / usage["prompt_tokens"]
    return dict(
        requests=len(records),
        failed=len(records) - len(ok),
        qa=len(qa),
        asr=len(asr),
        capped=sum(r["finish_reason"] == "length" for r in ok),
        ttft=_latency([r["ttft_ms"] for r in ok]) if ok else None,
        latency=_latency([r["e2e_ms"] for r in ok]) if ok else None,
        usage=usage,
        accuracy=sum(r["correct"] for r in qa) / len(qa) if qa else None,
        wer=sum(r["edits"] for r in asr) / sum(r["words"] for r in asr) if asr else None,
    )


def summarize(records):
    summary = _metrics(records)
    for field in ("run_id", "method", "ratio", "model", "order", "concurrency"):
        summary[field] = records[0][field]
    ok = [r for r in records if "error" not in r]
    qa = [r for r in ok if r["task"] == "qa"]
    asr = [r for r in ok if r["task"] == "asr"]
    summary["accuracy_ci95"] = _cluster_ratio(qa, "correct")[1]
    summary["wer_ci95"] = _cluster_ratio(asr, "edits", "words")[1]
    wall = (
        max((r["start_ms"] + r["e2e_ms"]) / 1000 for r in records)
        if not summary["failed"]
        else None
    )
    summary["wall_s"] = wall
    summary["requests_per_s"] = len(records) / wall if wall else None
    summary["correct_per_s"] = sum(r["correct"] for r in qa) / wall if wall and qa else None
    for field in ("category", "phase"):
        groups = defaultdict(list)
        for record in records:
            groups[record[field]].append(record)
        summary[f"by_{field}"] = {k: _metrics(v) for k, v in groups.items()}
    return summary


def read_run(path):
    """Revalidate a completed run and return the request records indexed by question ID."""
    with Path(path).open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    return validate_rows(rows, path)


def validate_rows(rows, path="records"):
    """Apply the same checks to a JSONL file or an in-memory archive."""
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected nonempty response JSONL")
    for field in ("run_size", "run_id", "model", "concurrency", "method", "ratio", "order"):
        if any(row[field] != rows[0][field] for row in rows):
            raise ValueError(f"{path}: inconsistent {field}")
    _validate_method(rows[0]["method"], rows[0]["ratio"])
    if rows[0]["run_size"] != len(rows) or any(
        sorted(r[field] for r in rows) != list(range(len(rows)))
        for field in ("ordinal", "manifest_index")
    ):
        raise ValueError(f"{path}: incomplete run")
    by_id = {}
    namespaces = set()
    for row in rows:
        key = row["id"]
        if not _nonempty(key) or key in by_id or "error" in row:
            raise ValueError(f"{path}: invalid, duplicate or failed request {key!r}")
        if row["rid"] != f"{row['run_id']}-{row['ordinal']}":
            raise ValueError(f"{path}: inconsistent rid for {key}")
        if row["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"{path}: invalid stop reason for {key}")
        if "trace" in row:
            _validate_trace(row, row["trace"])
            namespaces.add(row["trace"]["namespace"])
        else:
            namespaces.add(None)
        for name, expected in score(row["task"], row["answer"], row["response"]).items():
            if row[name] != expected or type(row[name]) is not type(expected):
                raise ValueError(f"{path}: inconsistent {name} for {key}")
        for name, expected in _usage(row["usage"] or {}).items():
            if row[name] != expected or type(row[name]) is not type(expected):
                raise ValueError(f"{path}: inconsistent {name} for {key}")
        times = [row[name] for name in ("start_ms", "ttft_ms", "e2e_ms")]
        if not all(math.isfinite(x) and x >= 0 for x in times) or not 0 < times[1] <= times[2]:
            raise ValueError(f"{path}: invalid timing for {key}")
        by_id[key] = row
    if len(namespaces) > 1:
        raise ValueError(f"{path}: missing traces or mixed server namespaces")
    return by_id


def compare_runs(baseline, candidate):
    """Match identical requests, then estimate paired task deltas (candidate minus baseline)."""
    return compare_rows(read_run(baseline), read_run(candidate))


def compare_rows(left, right):
    """Compare two complete, validated runs indexed by request ID."""
    if left.keys() != right.keys():
        raise ValueError("unpaired request IDs")
    qa, asr, changed = [], [], []
    for key, a in left.items():
        b = right[key]
        for field in (
            "audio_id",
            "task",
            "answer",
            "category",
            "manifest_index",
            "audio_sha256",
            "prompt_sha256",
            "model",
            "temperature",
            "max_tokens",
            "order",
            "phase",
            "concurrency",
        ):
            if a[field] != b[field]:
                raise ValueError(f"{key}: unpaired {field}")
        if (
            "trace" in a
            and "trace" in b
            and a["trace"]["source_tokens"] != b["trace"]["source_tokens"]
        ):
            raise ValueError(f"{key}: unpaired source_tokens")
        if (
            all(r["audio_tokens"] is not None and r["prompt_tokens"] is not None for r in (a, b))
            and a["prompt_tokens"] - a["audio_tokens"] != b["prompt_tokens"] - b["audio_tokens"]
        ):
            raise ValueError(f"{key}: unpaired text token count")
        if a["response"] != b["response"] or a["finish_reason"] != b["finish_reason"]:
            changed.append(key)
        if a["task"] == "qa":
            qa.append(dict(audio_id=a["audio_id"], delta=b["correct"] - a["correct"]))
        else:
            asr.append(
                dict(audio_id=a["audio_id"], words=a["words"], delta=b["edits"] - a["edits"])
            )
    accuracy, acc_ci = _cluster_ratio(qa, "delta")
    wer, wer_ci = _cluster_ratio(asr, "delta", "words")
    return dict(
        baseline=summarize(list(left.values())),
        candidate=summarize(list(right.values())),
        matching_text_and_stop=len(left) - len(changed),
        changed_ids=sorted(changed),
        accuracy_delta=accuracy,
        accuracy_delta_ci95=acc_ci,
        wer_delta=wer,
        wer_delta_ci95=wer_ci,
        qa_regressions=sum(row["delta"] < 0 for row in qa),
        qa_recoveries=sum(row["delta"] > 0 for row in qa),
    )
