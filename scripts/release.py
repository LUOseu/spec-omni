"""Recompute v0.2 measurements using only the installed standard-library core."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from pulsespec.law import goodness
from pulsespec.lut import path_law
from pulsespec.rtf import identity, paired, summarize

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/v02"
PROMPTS = json.loads((ROOT / "examples/prompts.json").read_text())
FILES = {}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def read(name, archive=False):
    path = (D.parent if archive else D) / (name + ".json")
    b = path.read_bytes()
    if not archive:
        FILES[path.name] = hashlib.sha256(b).hexdigest()
    data = json.loads(b)
    json.dumps(data, allow_nan=False)
    return data


def speech(name, archive=False):
    data = read(name, archive)
    pairs = data["pairs"]
    require(
        [(r["seed"], r["prompt"]) for r in pairs] == [(s, p) for s in range(3) for p in PROMPTS],
        "prompt or seed coverage",
    )
    summary = paired(data)
    for row in pairs:
        for key in ["waveform", "rng", "codes"]:
            require(
                row[key + "_equal"] == (row["upstream"][key] == row["graph"][key]),
                "inconsistent digest flags",
            )
    require(summary["matched"] == 24, "speech hash mismatch")
    summary["capped"] = sum(row["upstream"]["capped"] for row in pairs)
    summary["name"] = name
    return summary


def law_rows():
    rows = []

    def check(label, report, proposals):
        require(report["samples"] == sum(report["counts"]) == 4096, "LUT counts")
        require(
            all(abs(a - b) < 1e-12 for a, b in zip(report["target"], path_law(), strict=True)),
            "wrong law",
        )
        ref = goodness(path_law(), report["counts"], report["alpha"])
        require(
            ref["verdict"] == report["verdict"] and abs(ref["p_value"] - report["p_value"]) < 1e-10,
            "stale test",
        )
        rows.append(
            dict(
                label=label,
                # Preserve the recorded last bits after the independent check
                # above. libm gamma functions can differ across platforms.
                p=report["p_value"],
                tv=ref["tv"],
                verdict=ref["verdict"],
                proposals=proposals,
                accepted=next(
                    (
                        v
                        for k, v in report.get("metrics", report.get("metrics_delta", {})).items()
                        if k.endswith(
                            (
                                ":spec_decode_num_accepted_tokens",
                                ":spec_decode_num_accepted_tokens_total",
                            )
                        )
                    ),
                    None,
                ),
                counts=report["counts"],
            )
        )

    for name in ["lut-hf", "lut-hf457"]:
        data = read(name)
        for key in ("ar", "assisted"):
            queries = data[key]["query_lengths"]
            n = queries.get("2", 0)
            require(n == (4096 if key == "assisted" else 0), "inactive HF path")
            check("HF " + data["version"] + " " + key, data[key], n)
    for name in ["lut-vllm-ar", "lut-vllm-ngram", "lut-http"]:
        data = read(name)
        metrics = data.get("metrics", data.get("metrics_delta", {}))
        n = sum(v for k, v in metrics.items() if "num_draft_tokens" in k)
        require(n == (0 if name.endswith("-ar") else 4096), "vLLM draft count")
        check(name[4:], data, n)
    for mode in ["ar", "draft_model", "prob"]:
        name = "lut22-" + mode
        data = read(name)
        n = sum(v for k, v in data["metrics"].items() if "num_draft_tokens" in k)
        require(n == (0 if mode == "ar" else 4096), "incorrect draft counter")
        check(
            "vLLM "
            + data["version"]
            + " "
            + {"ar": "AR", "draft_model": "greedy draft", "prob": "probabilistic draft"}[mode],
            data,
            n,
        )
    read("lut-vllm-ngram-pilot")
    read("lut-vllm-ar-pilot")
    return rows


def profile(name):
    data = read(name)
    rows = data["rows"]
    require([r["prompt"] for r in rows] == PROMPTS, "profile coverage")
    for r in rows:
        spans = r["spans"]
        require(
            len(spans["predictor"]) == len(spans["talker"]) == r["frames"], "wrong profile count"
        )
        require(len(spans["wave"]) == len(spans["prefill"]) == 1, "call count")
        require(
            abs(r["other_ms"] + math.fsum(t for times in spans.values() for t in times) - r["ms"])
            < 1e-3,
            "timing decomposition",
        )
    total = math.fsum(r["ms"] for r in rows)
    result = {
        k: math.fsum(t for r in rows for t in r["spans"][k]) / total for k in rows[0]["spans"]
    }
    result["other"] = 1 - math.fsum(result.values())
    return result


def ora_attribution():
    data = read("ora-attr")
    prior = read("ora-policy", True)
    require(data["weights"] == prior["weights"], "policy changed")
    rows = []
    diag = []
    snapshot_errors = []
    serial_errors = []
    for run, base in zip(data["runs"], prior["runs"], strict=True):
        require(
            run["ids"] == base["ids"][:45] and len(run["measurements"]) == 5, "fixture mismatch"
        )
        rows.extend(run["measurements"])
        require(len(run["diagnostic"]) == 24, "incomplete GDN layers")
        diag.extend(run["diagnostic"])
        require(run["partial"]["cut"] == 2, "partial cut")
        for v in run["partial"]["variants"].values():
            snapshot_errors.extend(v["vs_snapshot"].values())
            serial_errors.append(v["vs_serial"]["conv"])
    return dict(
        times={k: median(r[k]["ms"] for r in rows) for k in rows[0]},
        snapshot_max=max(snapshot_errors),
        partial_conv=max(serial_errors),
        projection_changed=sum(d["projection_differences"] > 0 for d in diag),
        comparisons=len(diag),
        projection_max=max(d["projection_max"] for d in diag),
        recurrent_replay=max(d["recurrent_states"]["replay"] for d in diag),
        conv_replay=max(d["conv_states"]["replay"] for d in diag),
        conv_serial=max(d["conv_states"]["serial"] for d in diag),
    )


def ora_generated(name="ora-live", count=8, budget=32):
    data = read(name)
    records = data["records"]
    require(
        len(records) == count
        and len({r["name"] for r in records}) == len(records)
        and all(len(r["runs"]) == 8 and len(r["grid"]) == 3 for r in records),
        "observation coverage",
    )
    result = dict(
        n=len(records),
        head=[],
        phases={},
        width=data["width"],
        budget=data["text_budget"],
        selected_actions=sum(248077 <= r["first_unforced"] < 252173 for r in records),
    )
    require(data["text_budget"] == budget and data["width"] == 16, "wrong workload")
    require([h["rows"] for h in data["head"]] == [1, 4, 5], "missing head timing")
    for h in data["head"]:
        result["head"].append(
            dict(
                rows=h["rows"],
                full=median(h["full"]),
                sliced=median(h["sliced"]),
                mismatches=h["mismatches"],
                max_abs=h["max_abs"],
            )
        )
    for phase in ["action", "reason"]:
        selected = [
            {r["mode"]: r for r in record["runs"] if r["phase"] == phase} for record in records
        ]
        expected = (
            {"ar", "replay", "crop"}
            if phase == "reason"
            else {"ar", "ar_slice", "replay", "replay_slice", "crop_slice"}
        )
        require(all(set(s) == expected for s in selected), "incomplete mode set")
        variants = {}
        for mode in selected[0]:
            group = [s[mode] for s in selected]
            matches = sum(
                r["ids"] == s["ar"]["ids"] and r["stop"] == s["ar"]["stop"]
                for r, s in zip(group, selected, strict=True)
            )
            for r in group:
                require(
                    math.isclose(
                        sum(v for k, v in r["ms"].items() if k != "total"),
                        r["ms"]["total"],
                        abs_tol=0.001,
                    ),
                    "timer mismatch",
                )
                require(
                    sum(z["committed"] for z in r["rounds"])
                    == len(r["ids"]) - int(phase == "action"),
                    "token accounting",
                )
                if phase == "action":
                    require(
                        len(r["ids"]) == 5
                        and len(r["actions"]) == 1
                        and len(r["actions"][0]) == 5
                        and all(len(step) == 20 for step in r["actions"][0])
                        and all(248077 <= i < 252173 for i in r["ids"]),
                        "invalid action",
                    )
                else:
                    require(
                        0 < len(r["ids"]) <= data["text_budget"]
                        and (
                            (r["stop"] == "limit" and len(r["ids"]) == data["text_budget"])
                            or (r["stop"] == "eos" and r["ids"][-1] == 248046)
                        ),
                        "wrong text stop",
                    )
                stream = r["ids"] if phase == "action" else [248068] + r["ids"]
                pos = 0
                for z in r["rounds"]:
                    n = z["committed"]
                    require(1 <= n <= z["width"] == len(z["inputs"]), "prefix")
                    require(z["inputs"][:n] == stream[pos : pos + n], "wrong committed input")
                    if n < z["width"] and stream[pos + n] != 248046:
                        require(z["inputs"][n] != stream[pos + n], "accepted token marked rejected")
                    pos += n
            rounds = [z for r in group for z in r["rounds"]]
            summary = dict(
                matches=matches,
                rounds=len(rounds),
                drafted=sum(z["width"] - 1 for z in rounds),
                accepted=sum(z["committed"] - 1 for z in rounds),
                capped=sum(r["stop"] == "limit" for r in group),
                tau=math.fsum(z["committed"] for z in rounds) / len(rounds),
                medians={k: median(r["ms"][k] for r in group) for k in group[0]["ms"]},
                p95=sorted(r["ms"]["total"] for r in group)[math.ceil(0.95 * len(group)) - 1],
                under=sum(r["ms"]["total"] < 167 for r in group),
                total_tokens=sum(len(r["ids"]) for r in group),
            )
            if phase == "action":
                motion, grip = [], []
                for r, other in zip(group, selected, strict=True):
                    reference = other["ar"]
                    delta = [
                        [(v - w) ** 2 for v, w in zip(x, y, strict=True)]
                        for x, y in zip(r["actions"][0], reference["actions"][0], strict=True)
                    ]
                    if r["ids"] == reference["ids"]:
                        require(
                            max(max(step) for step in delta) < 1e-8,
                            "identical IDs decoded differently",
                        )
                    motion.append(
                        math.sqrt(
                            math.fsum(x for i, x in enumerate(delta[0]) if i not in (9, 19)) / 18
                        )
                    )
                    grip.append(math.sqrt(max(max(step[9], step[19]) for step in delta)))
                summary.update(
                    first_changed=sum(x > 1e-4 for x in motion),
                    first_max=max(motion),
                    grip_max=max(grip),
                )
            variants[mode] = summary
        result["phases"][phase] = variants
    return result


def modes(data):
    require(set(data["runs"]) == {"upstream", "residual", "static", "segmented"}, "preset arms")
    reference = data["runs"]["upstream"]["rows"]
    require(
        len(reference) == 12 and len({tuple(r["settings"]) for r in reference}) == 5,
        "preset coverage",
    )
    summary = {}
    for mode, cases in data["runs"].items():
        rows = cases["rows"]
        require(
            len(cases["setup"]) == 6 and all(0 < r["ms"] for r in cases["setup"]), "setup times"
        )
        for a, b in zip(reference, rows, strict=True):
            require(all(a[k] == b[k] for k in ("prompt", "seed", "settings")), "unpaired preset")
            require(
                b["outer_steps"] == b["frames"] * int(mode in ("segmented", "static"))
                and b["replays"] == b["frames"] * int(mode != "upstream"),
                "wrong graph count",
            )
            if mode != "upstream":
                require(b["replays"] == b["frames"], "no residual capture")
                require(b["match"] == identity(a, b), "mismatched preset hash flag")
        summary[mode] = dict(
            n=len(rows),
            matches=sum(identity(a, b) for a, b in zip(reference, rows, strict=True)),
            timing=summarize(rows),
            captures=cases["setup"][-1]["captures"],
            setup=cases["setup"][0]["ms"] / 1000,
        )
    return summary


def graph_calls(data):
    for row in data["pairs"]:
        for name in ("upstream", "residual", "segmented"):
            arm = row[name]
            require(
                arm["frames"] > 0
                and arm["outer_graph"] == arm["frames"] * int(name == "segmented")
                and arm["residual_graph"] == arm["frames"] * int(name != "upstream"),
                "graph counts",
            )
            require((arm["stop"] == "eos") == (arm["last_id"] == 2150), "inconsistent stop")


def routes(data):
    graph_calls(data)
    require(
        [(r["seed"], r["prompt"]) for r in data["pairs"]]
        == [(s, p) for s in range(3) for p in PROMPTS],
        "route coverage",
    )
    out = {}
    for key in ["residual", "segmented"]:
        for row in data["pairs"]:
            require(
                row[key]["residual_graph"] == row[key]["frames"]
                and row[key]["outer_graph"] == row[key]["frames"] * int(key == "segmented"),
                "route calls",
            )
        out[key] = paired(data, key)
    return out


def prefill(name):
    data = read(name)
    records = data["records"]
    require(len(records) == 8 and all(len(r["runs"]) == 4 for r in records), "prefill coverage")
    result = {}
    for phase in ["action", "reason"]:
        before = "ar_slice" if phase == "action" else "ar"
        selected = [
            {r["mode"]: r for r in record["runs"] if r["phase"] == phase} for record in records
        ]
        a = [s[before] for s in selected]
        b = [s["scan_" + before] for s in selected]
        result[phase] = dict(
            matches=sum(i["ids"] == j["ids"] for i, j in zip(a, b, strict=True)),
            baseline=median(r["ms"]["prefill"] for r in a),
            scan=median(r["ms"]["prefill"] for r in b),
            total=median(r["ms"]["total"] for r in b),
            observations=[
                dict(length=record["prompt_length"], ms=y["ms"]["prefill"])
                for record, y in zip(records, b, strict=True)
            ],
        )
    return result


def collect():
    FILES.clear()
    d = dict(
        speech=[
            speech("tts-06-wave", True),
            speech("tts-06-wave-repeat", True),
            speech("tts-17-wave"),
        ],
        laws=law_rows(),
        profiles={"3090": profile("profile-3090"), "A6000": profile("profile-a6000")},
    )
    for item, label in zip(
        d["speech"],
        ["0.6B · 3090 · residual (1)", "0.6B · 3090 · residual (2)", "1.7B · A6000 · residual"],
        strict=True,
    ):
        item["label"] = label
    d["prompts"] = PROMPTS
    d["prefill"] = prefill("ora-prefill")
    d["warm"] = prefill("ora-warm")
    small_gpu = read("tts-a6-routes")
    checks = read("tts-routes")["pairs"]
    d["cross_gpu"] = {
        mode: sum(
            identity(x[mode], y[mode]) for x, y in zip(small_gpu["pairs"], checks, strict=True)
        )
        for mode in ("upstream", "residual", "segmented")
    }
    for label, model, artifact in [
        ("0.6B", small_gpu, "tts-a6-routes"),
        ("1.7B", read("tts-routes-17"), "tts-routes-17"),
    ]:
        ref = read("tts-17-wave") if label == "1.7B" else read("tts-06-wave-repeat", True)
        require(
            model["weights"] == ref["weights"] and model["codec_weights"] == ref["codec_weights"],
            "TTS checkpoint",
        )
        for route, item in routes(model).items():
            item.update(
                name=artifact,
                label=f"{label} · A6000 · {route}",
                capped=sum(r["upstream"]["capped"] for r in model["pairs"]),
                route=route + " " + label + " A6000",
            )
            d["speech"].insert(0, item)
    data = read("tts-routes")
    base = read("tts-06-wave-repeat", True)
    require(
        data["weights"] == base["weights"] and data["codec_weights"] == base["codec_weights"],
        "route checkpoint mismatch",
    )
    arms = routes(data)
    for key in ["segmented", "residual"]:
        item = arms[key]
        item.update(
            name="tts-routes",
            label=f"0.6B · 3090 · {key}",
            capped=sum(r["upstream"]["capped"] for r in data["pairs"]),
            route=key + " 0.6B 3090",
        )
        d["speech"].insert(0, item)
    d["speech"][0], d["speech"][1] = d["speech"][1], d["speech"][0]
    rival = read("tts-competitor")
    require(
        rival["device"] == data["device"] and rival["torch"] == data["torch"],
        "different hardware",
    )
    rows = rival["rows"]
    matches = {k: 0 for k in ["codes", "waveform", "rng"]}
    for a, b in zip(rows, data["pairs"], strict=True):
        require(a["prompt"] == b["prompt"] and a["seed"] == b["seed"], "peer prompts")
        for k in matches:
            matches[k] += a[k] == b["upstream"][k]
    d["peer"] = dict(
        version=rival["versions"]["faster-qwen3-tts"],
        timing=summarize(rows),
        matches=matches,
        capped=sum(r["capped"] for r in rows),
    )
    extra = read("tts-transfer")
    expected = json.loads((ROOT / "examples/transfer_prompts.json").read_text())
    require(
        [(row["seed"], row["prompt"]) for row in extra["pairs"]]
        == [(s, p) for s in [11, 23] for p in expected],
        "held-out speech coverage",
    )
    graph_calls(extra)
    validation = paired(extra, "segmented")
    validation["caps"] = sum(row["upstream"]["capped"] for row in extra["pairs"])
    validation["warmup"] = {r["mode"]: r["ms"] for r in extra["warmup"]}
    validation["eos"] = sum(row["segmented"]["stop"] == "eos" for row in extra["pairs"])
    d["extra"] = validation
    control = read("tts-a6-base")
    fast = read("tts-a6-peer")
    native = read("tts-a6-routes")
    require(
        control["reference"] and not fast["reference"] and control["versions"] == fast["versions"],
        "peer comparison modes",
    )
    for key in ["device", "weights", "codec_weights", "torch", "cuda"]:
        require(control[key] == fast[key] == native[key], "incompatible peer setup")
    checks = {k: [0, 0, 0] for k in ("codes", "waveform", "rng")}
    for x, y, z in zip(control["rows"], fast["rows"], native["pairs"], strict=True):
        require(
            x["prompt"] == y["prompt"] == z["prompt"] and x["seed"] == y["seed"] == z["seed"],
            "peer order",
        )
        for k in checks:
            checks[k][0] += x[k] == z["upstream"][k]
            checks[k][1] += x[k] == y[k]
            checks[k][2] += y[k] == z["upstream"][k]
    d["a6compare"] = dict(
        control=summarize(control["rows"]),
        fast=summarize(fast["rows"]),
        matches=checks,
        native=routes(native)["segmented"],
    )
    d["attribute"] = ora_attribution()
    d["pilot"] = ora_generated()
    d["live"] = ora_generated("ora-82", 82)
    d["long"] = ora_generated("ora-long", 8, 256)
    d["presets"] = modes(read("tts-presets"))
    cpu = read("ora-cpu")
    require([r["phase"] for r in cpu["records"]] == ["action", "reason"], "missing CPU output")
    require(
        [sum(z["committed"] - 1 for z in r["rounds"]) for r in cpu["records"]] == [0, 7],
        "CPU draft count",
    )
    d["oracle"] = read("dflash-oracle")
    require(
        d["oracle"]["action_overlap"] == 0
        and [t["rows"] for t in d["oracle"]["tests"]] == [12, 17, 37]
        and all(
            r["max_abs"] == 0
            and len(r["ours"]) == 15
            and r["ours"] == r["oracle"]
            and r["top_equal"] == 15
            for r in d["oracle"]["tests"]
        ),
        "draft control",
    )
    require(read("gelu-replica") == read("gelu-910b", True), "Ascend revision difference")
    return d


def rendering(d):
    lines = [
        "# PulseSpec 0.2 measurements",
        "",
        "Generated by `python scripts/release.py`. See [speech](SPEECH.md), [known-law tests](LUT.md) and [Ora](ORA.md) for reproduction.",
        "",
        "## Waveform synthesis",
        "",
        "The reference is the upstream public CustomVoice sampler. Each row has 8 prompts × 3 seeds. The repeat uses the same pairs. RTF is total wall time divided by total audio duration. The real-time column counts candidate requests with RTF < 1.",
        "",
        "| Model / route | Audio s | Upstream RTF | Candidate RTF | p95 RTF | Below 1 | Hash matches | At cap | Speed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in d["speech"]:
        a, b = item["upstream"], item["candidate"]
        folder = "" if item["name"].startswith("tts-06-wave") else "v02/"
        ratio = f"{item['speedup']:.2f}×" if "speedup" in item else "—"
        title = item.get("route", item["name"])
        lines.append(
            f"| [{title}](../results/{folder}{item['name']}.json) | {a['audio_s']:.2f} | {a['rtf']:.3f} | {b['rtf']:.3f} | {b['p95']:.3f} | {b['under_one']}/24 | {item['matched']}/24 | {item['capped']} | {ratio} |"
        )
    if "peer" in d:
        peer = d["peer"]
        lines += [
            "",
            f"The separate [faster-qwen3-tts {peer['version']} run](../results/v02/tts-competitor.json) on the RTX 3090 had aggregate RTF {peer['timing']['rtf']:.3f} on {peer['timing']['audio_s']:.2f} s of audio. Code, waveform and RNG matches vs upstream were {peer['matches']['codes']}/24, {peer['matches']['waveform']}/24 and {peer['matches']['rng']}/24. {peer['capped']} reached the frame cap. Results across different library stacks are descriptive only.",
        ]
    if "a6compare" in d:
        co = d["a6compare"]
        c, f, b = co["matches"]["waveform"]
        lines += [
            "",
            "### Separate RTX A6000 control",
            "",
            "All four paths loaded matching 0.6B policy and speech tokenizer digests. The two library stacks were isolated. RTF values across different outputs are descriptive. No listening test was performed.",
            "",
            "| Path | RTF | Waveform matches vs original |",
            "|---|---:|---:|",
            f"| [qwen-tts 0.1.1](../results/v02/tts-a6-routes.json) | {co['native']['upstream']['rtf']:.3f} | reference |",
            f"| Segmented | {co['native']['candidate']['rtf']:.3f} | {co['native']['matched']}/24 |",
            f"| [qwen-tts-hf](../results/v02/tts-a6-base.json) | {co['control']['rtf']:.3f} | {c}/24 |",
            f"| [faster-qwen3-tts](../results/v02/tts-a6-peer.json) | {co['fast']['rtf']:.3f} | {b}/24 |",
            "",
            f"The unaccelerated compatibility build matched original code IDs on {co['matches']['codes'][0]}/24 but waveform bytes on only {c}/24. The fast implementation matched its own library stack's unaccelerated waveform on {f}/24 requests. The comparison does not isolate a particular operator.",
        ]
    if "extra" in d:
        x = d["extra"]
        lines += [
            "",
            f"The [additional 20 pairs](../results/v02/tts-transfer.json) across 8 further language settings and two longer inputs gave {x['matched']}/20 segmented matches, with {x['caps']} reference requests at the cap. Aggregate RTF went from {x['upstream']['rtf']:.3f} to {x['candidate']['rtf']:.3f}. The initial segmented warm-up including lazy graph capture took {x['warmup']['segmented'] / 1000:.2f} s.",
        ]
    lines += [
        "",
        "The 0.2 route comparisons rotate three methods and share one baseline within each checkpoint and card. The old tts-06-wave rows used RTX 3090 and tts-17-wave used RTX A6000. The archived original waveform run matched hashes and lengths only, while its repeat and the 0.2 comparisons also record and compare the stop token. Historical 0.1 runs reuse prompt and seed pairs. The cap counts are retained in the ratios. A value below one is a playback-duration comparison only.",
        "",
        "### CUDA stream profile",
        "",
        "| Device | Talker decode | Code predictor | Wave decoder | Prefill | Remaining |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for device, parts in d["profiles"].items():
        lines.append(
            "| "
            + device
            + " | "
            + " | ".join(
                f"{parts[k]:.1%}" for k in ["talker", "predictor", "wave", "prefill", "other"]
            )
            + " |"
        )
    lines += [
        "",
        "Warm residual-only graphs on the 0.6B model. Eight prompts, seed 0. Intervals include dispatch gaps.",
        "",
        "## Parameter sweep and attention shape",
        "",
        "Two prompts, six passes, five distinct residual sampler settings. One setting repeats to check cache reuse. Hyperparameters varied only inside the residual decoder. This diagnostic is ordered by method and capped at 48 frames. [Raw outputs](../results/v02/tts-presets.json).",
        "",
        "| Path | Hash and stop matches | Residual captures | Observed RTF |",
        "|---|---:|---:|---:|",
        *[
            f"| {mode} | {r['matches']}/{r['n']} | {r['captures']} | {r['timing']['rtf']:.3f} |"
            for mode, r in d["presets"].items()
        ],
        "",
        f"The static path changes outputs. Its observed RTF cannot be used to claim a paired speedup. Capture incurs an upfront cost. The first four-frame segmented warm-up included graph setup and took about {d['presets']['segmented']['setup']:.2f} s in this run.",
        "",
        "## Real sampler tests",
        "",
        "Each arm produced 4,096 complete two-token paths. The HF counter is the number of two-row target calls. The vLLM counter is the number of draft tokens. Non-rejection cannot establish losslessness.",
        "",
        "| Engine | Draft evidence | Accepted | Observed TV | Pearson p | Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in d["laws"]:
        lines.append(
            f"| {r['label']} | {r['proposals']} | {r['accepted'] if r['accepted'] is not None else '—'} | {r['tv']:.4f} | {r['p']:.4g} | {r['verdict']} |"
        )
    lines += [
        "",
        "vLLM 0.11.0 uses n-gram proposals on the 3090. The vLLM 0.22.1 draft-model runs use a second Llama on the A6000. The change in acceptance is expected from the two draft laws. "
        "The initial [32-token context AR pilot](upstream/vllm-small-context.md) failed. The paired offline runs use 64.",
        "",
        "## Ora",
        "",
        "The [CPU cross-check](../results/v02/dflash-oracle.json) uses three synthetic feature ingests with the actual BF16 checkpoint. The dense implementation matched every proposal and the complete draft score tensors. The packaged proposal set contains zero action IDs. Action-only drafting is an experimental extension.",
        "",
        "The [CPU execution check](../results/v02/ora-cpu.json) replays one held-out observation. Its truncated reasoning block accepted seven draft IDs plus an anchor. Action generation accepted no drafts. The archived header lists the default 32-token budget, but smoke mode actually requests 8. This first file is val-0000-0.pt. No CPU timing is claimed.",
    ]
    if "attribute" in d:
        attr = d["attribute"]
        lines += [
            "",
            "### Same-kernel controls",
            "",
            "Three 40-token synthetic histories, five supplied input IDs, five rotated repeats each. Median milliseconds, including the full head. [Raw measurements](../results/v02/ora-attr.json).",
            "",
            "| Method | ms |",
            "|---|---:|",
        ]
        for k, t in attr["times"].items():
            lines.append(f"| {k} | {t:.2f} |")
        lines += [
            "",
            f"On identical captured inputs the projected tensors changed in {attr['projection_changed']}/{attr['comparisons']} layer/history pairs. Max absolute projection difference {attr['projection_max']:.4g}. Full-block replay vs immediate block had maximum convolution and recurrent differences of {attr['conv_replay']:.3g} and {attr['recurrent_replay']:.3g}. The serial convolution difference reached {attr['conv_serial']:.4g}. At cut 2/5, max discrepancy against the snapshot tensors was {attr['snapshot_max']:.4g} across convolution, recurrent, K and V. Maximum convolution error vs serial was {attr['partial_conv']:.4g}. This test does not isolate a unique source for whole-model drift.",
        ]
    if "live" in d:
        li = d["live"]
        recording = "ora-82" if "pilot" in d else "ora-live"
        lines += [
            "",
            "### Held-out observation replay",
            "",
            f"On {li['n']} preprocessed three-camera observations, the unforced legal route selected an action on {li['selected_actions']}. Each benchmark arm then separately forces its phase. Reasoning measures prefixes capped at 32 tokens, not complete turns. Serial decoding uses the same Triton scan. [Records](../results/v02/{recording}.json).",
            "",
            "| Phase / mode | Exact vs AR | Mean commit | Vision ms | Prefill ms | Draft ingest ms | Decode ms | FSQ ms | Total ms | Under 167 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for phase, variants in li["phases"].items():
            for mode, v in variants.items():
                m = v["medians"]
                lines.append(
                    f"| {phase} / {mode} | {v['matches']}/{li['n']} | {v['tau']:.2f} | "
                    + " | ".join(
                        f"{m[k]:.2f}"
                        for k in ("vision", "prefill", "ingest", "decode", "fsq", "total")
                    )
                    + f" | {v['under']}/{li['n']} |"
                )
        lines += [
            "",
            "Independent medians across observations. Columns need not sum to the median total. Text has no FSQ stage. The first action is chosen in prefill. The generation loop consumes actual target decisions. No sensor acquisition, preprocessing, real robot or simulation is timed.",
            "",
            "Head microbenchmark on the first observation only. The row count is the number of input positions.",
            "",
            "| Head rows | Full ms | 4K slice ms | Argmax disagreements | Max score delta |",
            "|---|---:|---:|---:|---:|",
        ]
        for h in li["head"]:
            lines.append(
                f"| {h['rows']} | {h['full']:.3f} | {h['sliced']:.3f} | {h['mismatches']} | {h['max_abs']:.6g} |"
            )
    if "live" in d:
        li = d["live"]
        lines += [
            "",
            "### Action-only changes relative to serial",
            "",
            "All measures use the normalized codec coordinates of the same observation. The first-step column counts RMS differences above 1e-4 over the 18 motion channels. Gripper change is the largest absolute difference across both grippers and all five steps. These are output differences, not task scores.",
            "",
            "| Arm | Accepted proposals | First step changed | Max first-step RMS | Max gripper change |",
            "|---|---:|---:|---:|---:|",
        ]
        for label, arm in li["phases"]["action"].items():
            proposals = f"{arm['accepted']}/{arm['drafted']}" if arm["drafted"] else "—"
            lines.append(
                f"| {label} | {proposals} | {arm['first_changed']}/{li['n']} | {arm['first_max']:.4g} | {arm['grip_max']:.4g} |"
            )
    if "pilot" in d:
        lines += [
            "",
            "The [initial eight-observation run](../results/v02/ora-live.json) is retained separately. The full archive includes those observations. Do not count them twice.",
        ]
    lines += [
        "",
        "### Prefix acceptance and termination",
        "",
        "| Run | Arm | Committed draft inputs / proposed | Mean commit | Exact IDs | At token cap | p95 total ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for title, key in [("Main", "live"), ("Pilot", "pilot"), ("256-token probe", "long")]:
        if key not in d:
            continue
        r = d[key]
        for mode, arm in r["phases"]["reason"].items():
            proposed = str(arm["accepted"]) + "/" + str(arm["drafted"]) if arm["drafted"] else "—"
            lines.append(
                f"| {title} | {mode} | {proposed} | {arm['tau']:.2f} | {arm['matches']}/{r['n']} | {arm['capped']}/{r['n']} | {arm['p95']:.1f} |"
            )
    lines += [
        "",
        "The token cap counts prefixes ending before a text stop. Mean commit includes the anchor. The committed draft input count excludes a terminal EOS emitted without advancing its cache input. AR proposes no tokens. The mean is over rounds. The 256-token probe, when present, uses the eight pilot observations again.",
        "",
        "### Prefill ablation",
        "",
        "| Run | Phase | Torch ms | Triton scan ms | Sequence matches |",
        "|---|---|---:|---:|---:|",
    ]
    for label, key in [("First pass", "prefill"), ("Warmed by length", "warm")]:
        if key in d:
            for phase, u in d[key].items():
                lines.append(
                    f"| {label} | {phase} | {u['baseline']:.2f} | {u['scan']:.2f} | {u['matches']}/8 |"
                )
    lines += [
        "",
        "The first scan for a previously unseen length can include compilation. The [first pass](../results/v02/ora-prefill.json) retains this overhead. The [second pass](../results/v02/ora-warm.json) explicitly warms each observed length. Neither arm changes the vision encoder. The scanner changes some serial outputs and is an experimental ablation only.",
    ]
    lines += [
        "",
        "## Second Ascend notebook",
        "",
        "The [second probe](../results/v02/gelu-replica.json) returned the same measurements as the first on the same 910B3 / torch_npu 2.1.0.post3 / CANN 8.0.RC2 stack. This does not test a newer release.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    d = collect()
    require(
        set(FILES) == {p.name for p in D.glob("*.json")},
        "check the result manifest for unreferenced evidence",
    )
    html = (
        (ROOT / "scripts/release.html.in")
        .read_text()
        .replace(
            "__DATA__", json.dumps(d, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
        )
    )
    for dest, content in [
        (ROOT / "docs/V02_RESULTS.md", rendering(d)),
        (ROOT / "docs/pulsespec.html", html),
        (D / "SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(FILES.items()))),
    ]:
        if args.check:
            require(dest.read_text() == content, f"stale report or checksum file: {dest}")
        else:
            dest.write_text(content)
    print(len(FILES), "v0.2 records verified")


if __name__ == "__main__":
    main()
