"""Recompute the evidence tables directly from the released raw records."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results"
PROMPTS = json.loads((ROOT / "examples/prompts.json").read_text())
FILES = {}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(name):
    path = RAW / (name + ".json")
    data = path.read_bytes()
    FILES[path.name] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def speed(a, b):
    require(len(a) == len(b) > 0 and all(0 < x < math.inf for x in a + b), "bad timing pairs")
    return math.fsum(a) / math.fsum(b)


def tts(name):
    data = read(name)
    runs = data["runs"]
    require([r["prompt"] for r in runs] == PROMPTS, "missing TTS prompt")
    require(
        (data["repeats"], data["stride"], data["limit"], data["component"]) == (3, 1, 96, 12),
        "protocol",
    )
    counts = [[0, 0, []] for _ in range(16)]
    diffs = {k: 0 for k in ["upstream", "serial", "graph", "jacobi", "teacher"]}
    timing = {k: [] for k in ["upstream", "serial", "graph", "jacobi"]}
    samples = {"upstream": [], "graph": []}
    sweeps = []
    frames = shape = total = fixed = eos = 0
    exact = True
    for run in runs:
        codes = run["codes"]
        frames += len(codes)
        require(
            12 < len(codes) <= 96 and all(len(row) == 16 for row in codes), "invalid frame record"
        )
        stopped = run["last_prediction"] == data["eos"]
        eos += stopped
        require(stopped or len(codes) == data["limit"], "missing stop reason")
        require([c["frame"] for c in run["components"]] == list(range(1, 13)), "component coverage")
        for c in run["components"]:
            gold = codes[c["frame"]][1:]
            for k in timing:
                timing[k].append(c["ms"][k])
                diffs[k] += gold != c["outputs"][k]
            diffs["teacher"] += gold != c["teacher_parallel"]
            fixed += c["fixed_point"]
            sweeps.append(c["sweeps"])
            require(1 <= c["sweeps"] <= 15, "invalid sweep count")
        require(
            [e["frame"] for e in run["edits"]] == list(range(1, len(codes))), "missing intervention"
        )
        for e in run["edits"]:
            i = e["frame"]
            top, tv = e["top"], e["tv"]
            require(
                len(top) == 18 and len(tv) == 17 and top[0] == top[1] and tv[0] == 0,
                "no-op changed",
            )
            shape += e["ar"] != top[0]
            total += 1
            for j in range(16):
                if codes[i - 1][j] == codes[i][j]:
                    require(top[j + 2] == top[0] and tv[j + 1] == 0, "no-change drift")
                    continue
                require(0 <= tv[j + 1] <= 1.00001, "TV outside range")
                counts[j][0] += 1
                counts[j][1] += top[j + 2] != top[0]
                counts[j][2].append(tv[j + 1])
        for k in samples:
            rows = [r for r in run["measurements"] if r["mode"] == k]
            require(len(rows) == 3, "missing timing repeat")
            for r in rows:
                actual = r.get("actual", codes)
                sha = hashlib.sha256(json.dumps(actual, separators=(",", ":")).encode()).hexdigest()
                require(
                    (actual == codes) == r["equal"]
                    and len(actual) == r["frames"]
                    and sha == r["sha256"],
                    "inconsistent trace",
                )
                exact &= r["equal"]
                samples[k].append(r["ms"])
    require(diffs["upstream"] == 0, "cannot reproduce upstream components")
    return dict(
        name=name,
        device=data["device"],
        dtype=data["dtype"],
        frames=frames,
        eos=eos,
        components=len(sweeps),
        diffs=diffs,
        median_sweeps=median(sweeps),
        fixed=fixed,
        timing={k: median(v) for k, v in timing.items()},
        changes=shape,
        checks=total,
        exact=exact,
        paired=len(samples["graph"]),
        capture_ms=data["capture_ms"],
        speedup=speed(samples["upstream"], samples["graph"]) if exact else None,
        seconds={k: math.fsum(v) / 1000 for k, v in samples.items()},
        books=[
            dict(book=i, n=n, flips=k, mean_tv=math.fsum(tv) / len(tv))
            for i, (n, k, tv) in enumerate(counts)
        ],
    )


def gdn():
    inputs = None
    summaries = []
    for name in ["cpu", "910b", "3090-strict", "3090-fused", "a6000-strict", "a6000-fused"]:
        d = read("gdn-" + name)
        hashes = [(c["seed"], c["inputs"], c["cpu_reference"]) for c in d["checks"]]
        inputs = inputs or hashes
        require(inputs == hashes and [h[0] for h in hashes] == [0, 1, 2], "unpaired GDN fixture")
        checks = d["checks"] + d["cases"]
        errors = [x for c in checks for x in c["errors"].values()]
        errors.extend(x for s in d.get("streams", []) for x in s["max_error"].values())
        require(
            all(math.isfinite(x) and 0 <= x <= 1e-4 for x in errors),
            "invalid stream or fixture error",
        )
        worst = max(errors)
        require(d["passed"] and worst <= 1e-4, "GDN numeric gate")
        if name in ("cpu", "910b"):
            continue
        require(d["allow_fusion"] == name.endswith("fused"), "fusion switch")
        grid = list(itertools.product([1, 8, 32], [4, 8, 16], [0, 0.5, 1]))
        require(
            [(c["batch"], c["steps"], c["accepted"] / c["steps"]) for c in d["cases"]] == grid,
            "missing GDN case",
        )
        require(
            len(d["streams"]) == 9 and all(s["steps"] == 64 for s in d["streams"]),
            "stream coverage",
        )
        rows = []
        for c in d["cases"]:
            times = {}
            for mode in ("snapshots", "replay", "journal"):
                v = c[mode]["us"]
                require(len(v) == 15 and all(0 < t < math.inf for t in v), "timing count")
                times[mode] = median(v)
                multiplier = {"snapshots": 1, "replay": 0, "journal": 1 / 128}[mode]
                require(
                    c[mode]["extra_state_bytes"] == multiplier * c["steps"] * c["state_bytes"],
                    "state size",
                )
            ratio = times["snapshots"] / times["replay"]
            require(abs(ratio - c["speedup"]) < 1e-8, "reported speed mismatch")
            rows.append(dict(b=c["batch"], t=c["steps"], a=c["accepted"], us=times, x=ratio))
        mismatch = {
            m: sum(s["max_error"][m] > 0 for s in d["streams"]) for m in ["journal", "replay"]
        }
        same = not any(mismatch.values()) and all(
            c["errors"][m + "_stream"] == 0 for c in d["cases"] for m in mismatch
        )
        require(same == d["matches_snapshots"] and (same or d["allow_fusion"]), "stream gate")
        summaries.append(
            dict(
                name=name,
                cases=rows,
                worst=worst,
                different=mismatch,
                median=median(r["x"] for r in rows),
                minimum=min(r["x"] for r in rows),
                maximum=max(r["x"] for r in rows),
            )
        )
    return summaries


def codec():
    d = read("ora")
    rows = [r for p in d["probes"] for r in p["rows"]]
    require(len(rows) == 4488 and len(d["probes"]) == 3, "ora coverage")
    control = [r for r in rows if r[2] == "control"]
    require(len(control) == 480 and max(max(r[4:]) for r in control) < 1e-5, "control drift")
    units = [r for r in rows if r[2] == "unit"]
    heat = [[median(r[4 + j] for r in units if r[1] == i) for j in range(5)] for i in range(5)]
    last = [r for r in units if r[1] == 4]
    summary = dict(
        controls=len(control),
        unit=len(units),
        heat=heat,
        last=len(last),
        changed=sum(r[4] > 1e-4 for r in last),
        total=len(rows),
    )
    probes = []
    hashes = None
    for name in ["a6000", "npu-default", "npu-keep", "npu-erf"]:
        result = read("ora-codec-" + name)
        runs = result["runs"]
        require(
            result["weights"] == d["weights"] and result["source"] == d["source"], "wrong codec"
        )
        current = [r["inputs"] for r in runs]
        hashes = hashes or current
        require(current == hashes, "input mismatch")
        total = changes = 0
        for run, base in zip(runs, d["probes"], strict=True):
            require(run["codes"] == base["tokens"], "CPU codec ID mismatch")
            gold = list(itertools.chain(*run["codes"]))
            actual = list(itertools.chain(*run["device_codes"]))
            n = sum(i != j for i, j in zip(gold, actual, strict=True))
            require(
                n == run["encode_disagreements"] and len(gold) == run["code_count"], "encoder count"
            )
            total += len(gold)
            changes += n
        probes.append(
            dict(name=name, changes=changes, n=total, error=max(r["max_abs"] for r in runs))
        )
    summary["devices"] = probes
    return summary


def wave(name):
    d = read(name)
    rows = d["pairs"]
    expected = [(seed, p) for seed in range(3) for p in PROMPTS]
    require([(r["seed"], r["prompt"]) for r in rows] == expected, "wave pair coverage")
    same = {k: 0 for k in ("codes", "waveform", "rng")}
    for r in rows:
        a, b = r["upstream"], r["graph"]
        for k in same:
            require(
                (a[k] == b[k]) == r[k + "_equal"] and len(a[k]) == len(b[k]) == 64,
                "digest mismatch",
            )
            same[k] += a[k] == b[k]
    elapsed = {k: [r[k]["ms"] for r in rows] for k in ("upstream", "graph")}
    return dict(
        n=len(rows),
        without_first=speed(elapsed["upstream"][1:], elapsed["graph"][1:]),
        same=same,
        capped=sum(r["upstream"]["capped"] for r in rows),
        seconds={k: math.fsum(t) / 1000 for k, t in elapsed.items()},
        speedup=speed(elapsed["upstream"], elapsed["graph"])
        if min(same.values()) == len(rows)
        else None,
    )


def policy():
    d = read("ora-policy")
    anchors = read("ora")["probes"]
    require(len(d["runs"]) == 3 and d["repeats"] == 5, "policy sample")
    rows = []
    for run, base in zip(d["runs"], anchors, strict=True):
        expected = [x + d["offset"] for x in itertools.chain(*base["tokens"])]
        require(run["ids"] == expected[:46], "action inputs not from FSQ")
        require([c["cut"] for c in run["cuts"]] == list(range(6)), "cut coverage")
        require(len(run["measurements"]) == 5, "missing timing")
        rows.extend(run["measurements"])
        for c in run["cuts"]:
            for name in ["journal", "replay"]:
                require(
                    c["variants"][name] == c["variants"]["snapshots"], "rollback metric mismatch"
                )
    partial = [r for s in d["runs"] for r in s["cuts"] if r["cut"] < 5]
    summary = {}
    for mode in ("stock_crop", "crop_only", "replay", "snapshots", "journal"):
        variants = [c["variants"][mode] for c in partial]
        summary[mode] = dict(
            tv=median(v["tv"] for v in variants),
            changed=sum(v["after_token"] != v["ar_token"] for v in variants),
            max_state=max(v["errors"]["state"] for v in variants),
        )
    times = {m: median(r[m]["ms"] for r in rows) for m in rows[0]}
    unique = [s["measurements"][0] for s in d["runs"]]
    for row in rows:
        require(
            all(
                row[k]["action_top"] == row["replay"]["action_top"]
                for k in ["stock", "snapshots", "journal"]
            ),
            "action variant mismatch",
        )
    action_diffs = sum(
        i != j
        for c in unique
        for i, j in zip(c["ar"]["action_top"], c["replay"]["action_top"], strict=True)
    )
    return dict(
        device=d["device"],
        times=times,
        partial=len(partial),
        stats=summary,
        action_diffs=action_diffs,
        peak=d["peak_allocated_bytes"],
    )


def cached_edits():
    d = read("tts-06-cached")
    trace = read("tts-06-bf16")
    require(d["reference_sha256"] == FILES["tts-06-bf16.json"], "wrong cached reference")
    summary = []
    for j, b in enumerate(d["books"]):
        total = changes = 0
        for rows, ref in zip(d["runs"], trace["runs"], strict=True):
            for r, scan in zip(rows, ref["edits"], strict=True):
                i = r["frame"]
                require(i == scan["frame"] and r["top"][0] == scan["ar"], "cached AR mismatch")
                if ref["codes"][i][b] == ref["codes"][i - 1][b]:
                    require(r["tv"][j] == 0, "no-op edit")
                else:
                    total += 1
                    changes += r["top"][j + 1] != r["top"][0]
        summary.append(dict(book=b, n=total, flips=changes))
    return summary


def collect():
    FILES.clear()
    runtime = (RAW / "ascend-runtime.txt").read_bytes()
    require(
        b"fall back to run on the CPU" in runtime and b"8.0.RC2" in runtime,
        "Ascend runtime provenance",
    )
    FILES["ascend-runtime.txt"] = hashlib.sha256(runtime).hexdigest()
    ge = {k: read("gelu-" + k) for k in ("cpu", "910b", "a6000")}
    ops = read("ora-ops-npu")["operators"]
    require(max(ops, key=lambda x: x["max_abs"])["kind"] == "GELU", "operator ranking changed")
    law = read("law")
    require(
        law["correct"]["verdict"] == "NOT_REJECTED"
        and law["resample_target_on_reject"]["verdict"] == "REJECT",
        "sampler control",
    )
    primary = read("tts-06-wave")
    repeat = read("tts-06-wave-repeat")
    require(
        repeat["weights"] == read("tts-06-bf16")["weights"]
        and repeat["qwen_tts"] == "0.1.1"
        and repeat["transformers"] == "4.57.3",
        "sampled provenance",
    )
    for first, second in zip(primary["pairs"], repeat["pairs"], strict=True):
        for mode in ("upstream", "graph"):
            for key in ("codes", "waveform", "rng", "rate", "samples", "frames"):
                require(first[mode][key] == second[mode][key], f"repeat changed {key}")
            require(
                second[mode]["stop"] == "eos" and second[mode]["last_id"] == repeat["eos"],
                "repeat did not reach EOS",
            )
    data = dict(
        repeat=wave("tts-06-wave-repeat"),
        tts=[tts(k) for k in ["tts-06-bf16", "tts-06-fp32", "tts-17-bf16"]],
        wave=wave("tts-06-wave"),
        cached=cached_edits(),
        gdn=gdn(),
        codec=codec(),
        policy=policy(),
        gelu=ge,
    )
    require(
        set(FILES)
        == {
            p.name
            for p in RAW.iterdir()
            if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith(".")
        },
        "unreferenced result",
    )
    return data


def markdown(data):
    w = data["wave"]
    repeat = data["repeat"]
    c = data["codec"]
    p = data["policy"]
    a, b = w["seconds"]["upstream"], w["seconds"]["graph"]
    lines = [
        "# PulseSpec measurements",
        "",
        "Generated by `python scripts/evidence.py`. See [protocols](METHODS.md) for workload definitions.",
        "",
        "## Sampled speech from text to waveform",
        "",
        f"Qwen3-TTS 0.6B CustomVoice on RTX 3090, BF16. {w['n']} cached-model pairs, 8 prompts × 3 seeds. "
        f"{w['same']['codes']} code, {w['same']['waveform']} waveform and {w['same']['rng']} final RNG hash matches. "
        f"{w['capped']} upstream runs reached the cap. Total wall time {a:.2f} s upstream and {b:.2f} s with the serial residual graph "
        f"(**{w['speedup']:.2f}×**). Includes text processing and waveform decode. Excludes load and graph setup. "
        f"Excluding the first pair gives {w['without_first']:.2f}×. [Raw data](../results/tts-06-wave.json).",
        "",
        f"With a longer warm-up on the same pairs, the [repeat](../results/tts-06-wave-repeat.json) measured "
        f"{repeat['seconds']['upstream']:.2f} s vs {repeat['seconds']['graph']:.2f} s (**{repeat['speedup']:.2f}×**). "
        "All 24 pairs stopped at EOS and matched the original hashes. The repeat reuses the prompts and seeds.",
        "",
        "## Greedy residuals and shape changes",
        "",
        "Each cell under mismatch counts frames with any differing residual out of 96. "
        "The parallel teacher receives the original serial IDs. Jacobi starts from the preceding frame. "
        "Graph speed is the ratio of total token-generation times across 24 matched utterance runs, including capped generations.",
        "",
        "| Model and precision | GPU | Serial graph mismatch | Parallel teacher mismatch | Jacobi mismatch | Fixed points | EOS / 8 | Graph speed |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for d in data["tts"]:
        require(d["exact"], "refuse mismatched timing claim")
        q = d["diffs"]
        lines.append(
            f"| [{d['name']}](../results/{d['name']}.json) | {d['device']} | {q['graph']} | {q['teacher']} | {q['jacobi']} | {d['fixed']} | {d['eos']} | {d['speedup']:.2f}× |"
        )
    lines += [
        "",
        "### Does changing one code alter the next semantic winner?",
        "",
        "Each entry counts top-1 flips / actual changes. Edit one code by copying its previous-frame value. "
        "Exclude identical substitutions. Compare with the original at the same batch shape. "
        "These are direct effects with the other codes fixed, including EOS as a legal output.",
        "",
        "| Codebook | 0.6B BF16 | 0.6B FP32 | 1.7B BF16 |",
        "|---|---:|---:|---:|",
    ]
    for i in range(16):
        entries = [r["books"][i] for r in data["tts"]]
        lines.append(f"| cb{i} | " + " | ".join(f"{r['flips']}/{r['n']}" for r in entries) + " |")
    lines += [
        "",
        "The [single-token cached check](../results/tts-06-cached.json) for 0.6B BF16 gave "
        + " and ".join(f"cb{r['book']} {r['flips']}/{r['n']}" for r in data["cached"])
        + ".",
        "The unedited batched pass disagreed with the original cached top-1 on "
        + ", ".join(f"{r['changes']}/{r['checks']}" for r in data["tts"])
        + " steps respectively.",
        "",
        "## Isolated GDN verify and commit",
        "",
        "9 tensor shapes × 3 acceptance lengths per row, 15 timing samples per configuration. Median and range of snapshot time divided by replay time, using each configuration’s median CUDA event times. "
        "Stream mismatches count distinct runs with any differing state or output vs snapshots, out of 9.",
        "",
        "| Device and compiler setting | Replay / snapshot speed | Replay streams differing | Journal streams differing |",
        "|---|---:|---:|---:|",
    ]
    for d in data["gdn"]:
        lines.append(
            f"| [{d['name']}](../results/gdn-{d['name']}.json) | {d['median']:.2f}× ({d['minimum']:.2f}–{d['maximum']:.2f}) | {d['different']['replay']} | {d['different']['journal']} |"
        )
    lines += [
        "",
        "## Ora 9B offline decoder",
        "",
        "[BF16 policy](../results/ora-policy.json), 40 synthetic history IDs and 5 supplied action IDs. "
        "Median warm milliseconds across 3 histories × 5 repeats, including the full vocabulary head. "
        "No draft generation, cameras, prefill, action codec, controller or task success evaluation.",
        "",
        "| Strategy | ms / five teacher-forced inputs |",
        "|---|---:|",
    ]
    for k, t in p["times"].items():
        lines.append(f"| {k} | {t:.2f} |")
    lines += [
        "",
        f"After a correction on {p['partial']} partial cuts, full-vocabulary median TV vs serial was "
        f"{p['stats']['crop_only']['tv']:.5f} for KV crop alone and {p['stats']['replay']['tv']:.5f} for replay. "
        f"In a separate full-block comparison without corrections, replay differed on {p['action_diffs']}/15 action-only argmax decisions relative to serial. "
        "Stock, snapshots and journal shared that disagreement. "
        "Timing here measures work on known inputs. It cannot establish a generation speedup or a robot deadline.",
        "",
        "## Ora codec and accelerator checks",
        "",
        f"In [synthetic FSQ interventions](../results/ora.json), {c['changed']}/{c['last']} one-grid-step changes in the final slot "
        "changed motion RMS at the first time step by more than 1e-4. Values use normalized codec coordinates.",
        "",
        "| Path | Encoder ID mismatches | Max decoder absolute error on shared IDs |",
        "|---|---:|---:|",
    ]
    for d in c["devices"]:
        lines.append(
            f"| [{d['name']}](../results/ora-codec-{d['name']}.json) | {d['changes']}/{d['n']} | {d['error']:.3g} |"
        )
    lines += [
        "",
        "The tested NPU stack reported a CPU fallback for native multi-head attention. "
        "See the [standalone GELU probe](upstream/torch-npu-gelu.md).",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = collect()
    template = (ROOT / "scripts/report.html.in").read_text()
    html = template.replace("__DATA__", json.dumps(data, allow_nan=False).replace("<", "\\u003c"))
    for name, value in {
        "results/SHA256SUMS": "".join(f"{v}  {k}\n" for k, v in sorted(FILES.items())),
        "docs/RESULTS.md": markdown(data),
        "docs/report.html": html,
    }.items():
        path = ROOT / name
        if args.check:
            require(path.read_text() == value, f"stale evidence output {name}")
        else:
            path.write_text(value)
    print(f"{len(FILES)} verified raw files")


if __name__ == "__main__":
    main()
