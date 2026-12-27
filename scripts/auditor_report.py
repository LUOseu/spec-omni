"""Recompute the portable audit report and require a closed set of reviewed records."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from pulsespec import audio_matrix
from pulsespec.audio_bench import compare_runs, read_run
from pulsespec.audio_evidence import check_qa, totals
from pulsespec.audit import compare_records, read_traces
from pulsespec.audit_lut import decide
from pulsespec.audit_ssm import CONTINUATION, LURES, fixture
from pulsespec.lut import path_law
from pulsespec.stream_metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/audits"
SEEDS = (17, 41, 97)
RVQ = ("rvq-cpu", "rvq-3090-bfloat16", "rvq-3090-float32", "rvq-gpu", "rvq-a6000-float32")
SPEECH_ARMS = ("stream1", "single1", "single2", "stream2")
PILOTS = {
    f"{method}-r{budget}": (method, budget)
    for method, budget in itertools.product(("uniform", "triage", "tetris"), (50, 25))
}
PILOT_ORDER = ("-full-1", "-1", "-2", "-full-2")
RAW = {
    "race-pilot/telemetry.json",
    *(f"race-pilot/{name}{suffix}.jsonl" for name in PILOTS for suffix in PILOT_ORDER),
    *(f"omni-pilot/{label}-{arm}.jsonl" for label in ("a1", "b1") for arm in SPEECH_ARMS),
    "ssm/sglang-ar.json",
    "ssm/sglang-ngram.json",
    "vocoder/vocoder-factory-base.json",
    "vocoder/vocoder-factory-pr.json",
    *(f"sglang/srt-{mode}-{seed}.json" for mode in ("ar", "ngram") for seed in SEEDS),
    "omni/native.jsonl",
    "omni/full.jsonl",
    "omni/parity.json",
    "ssm/program.json",
    "ssm/hf.json",
    *(f"vllm/vllm-{mode}-{seed}.json" for mode in ("ar", "ngram") for seed in SEEDS),
    *(
        f"{group}/{file}"
        for group in ("fast-codes", "fast-checked")
        for file in ("result.json", "dynamic.jsonl", "fast.jsonl")
    ),
    *(f"packing/{tag}-audio.jsonl" for tag in ("stock", "proposed", "fixed")),
    "fast-stream/streams.jsonl",
    "fast-stream/result.json",
    *(f"hf/{s}.json" for s in SEEDS),
    *(f"{r}.json" for r in RVQ),
    "llama.json",
    "plugin-cache.json",
    "qa-tetris.json",
}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    return "".join(f"{digest(DATA / name)}  {name}\n" for name in sorted(RAW))


def verify():
    actual = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()}
    require(actual == RAW | {"summary.json", "SHA256SUMS"}, "unexpected or missing audit files")
    require((DATA / "SHA256SUMS").read_text() == manifest(), "audit input checksum changed")


def concordant(expected, actual):
    return all(
        type(actual.get(k)) is type(v)
        and (
            math.isclose(v, actual[k], rel_tol=1e-10, abs_tol=1e-12)
            if isinstance(v, float)
            else actual[k] == v
        )
        for k, v in expected.items()
    )


def llama(data):
    require(
        data["case"] == "rng" and data["batch"] == 1 and data["samples"] == 4096,
        "unexpected llama.cpp run settings",
    )
    results = []
    for (arm, seed), run in zip(
        itertools.product(("ar", "draft", "ngram"), SEEDS), data["runs"], strict=True
    ):
        require((arm, seed) == (run["arm"], run["seed"]), "unexpected arm or seed")
        test = decide("rng", run["counts"], 0.001 / 9)
        require(
            concordant(test["pearson"], run["pearson"])
            and test["verdict"] == run["verdict"]
            and math.isclose(test["tv_lower"], run["tv_lower"]),
            "path verdict mismatch",
        )
        metrics = run["metrics"]
        n = test["pearson"]["samples"]
        require(
            n == 4096
            and metrics["generated"] == 3 * n
            and 0 <= metrics["accepted"] <= metrics["proposed"] <= n
            and metrics["proposed"] == metrics["drafts"]
            and (metrics["proposed"] > 0) == (arm != "ar"),
            "unexpected proposal counts",
        )
        results.append(
            dict(arm=arm, seed=seed, metrics=metrics, **test["pearson"], tv_lower=test["tv_lower"])
        )
    return results


def hf():
    results = []
    for seed in SEEDS:
        run = load(f"hf/{seed}.json")
        require(run["seed"] == seed and run["version"] == "5.11.0", "unexpected HF stack")
        for arm in ("ar", "assisted"):
            row = run[arm]
            require(
                all(math.isclose(x, y) for x, y in zip(row["target"], path_law(), strict=True)),
                "wrong analytical target",
            )
            test = decide("residual", row["counts"], 0.0005)
            require(
                concordant(test["pearson"], row) and row["samples"] == 4096,
                "HF results do not match counts",
            )
            q = row["query_lengths"]
            require(
                (arm == "ar" and q == {"1": 8192})
                or (arm == "assisted" and q.get("2") == 4096 and 0 < q["1"] <= 4096),
                "no evidence of the intended target query lengths",
            )
            results.append(
                dict(arm=arm, seed=seed, queries=q, **test["pearson"], tv_lower=test["tv_lower"])
            )
    return results


def residual(data):
    prompts = json.loads((ROOT / "examples/prompts.json").read_text())
    require(
        data["prompts"] == digest(ROOT / "examples/prompts.json") and data["limit"] == 12,
        "unexpected prompts or frame limit",
    )
    results = [
        dict(width=k, exact=0, proposed=0, accepted=0, forwards=0, rejected_blocks=0)
        for k in range(2, 9)
    ]
    for i, (prompt, run) in enumerate(zip(prompts, data["runs"], strict=True)):
        require(
            i == run["prompt_index"]
            and prompt[0] == run["language"]
            and run["capped"] is True
            and run["last_id"] != 2150
            and len(run["frames"]) == 12,
            "missing or incorrectly labeled capped generation",
        )
        for j, row in enumerate(run["frames"]):
            require(
                j == row["frame"]
                and len(row["reference"]) == 15
                and row["serial"] == row["reference"],
                "incorrect serial frame control",
            )
            require(
                all(type(x) is int and 0 <= x < 2048 for x in [row["cb0"], *row["reference"]]),
                "invalid reference code",
            )
            for r, window in zip(results, row["windows"], strict=True):
                require(
                    window["width"] == r["width"]
                    and len(window["codes"]) == 15
                    and all(type(x) is int and 0 <= x < 2048 for x in window["codes"]),
                    "incorrect codebook count, value or verification width",
                )
                f, a, p, m = (
                    window[k] for k in ("forwards", "accepted", "proposed", "rejected_blocks")
                )
                require(
                    all(type(x) is int and x >= 0 for x in (f, a, p, m))
                    and 3 <= f <= 15
                    and f + a in (15, 16)
                    and a + m <= p <= (f - 1) * (r["width"] - 1)
                    and m < f,
                    "inconsistent proposal bookkeeping",
                )
                r["exact"] += window["codes"] == row["reference"]
                for key in ("forwards", "proposed", "accepted", "rejected_blocks"):
                    r[key] += window[key]
    return results


def sglang():
    result = []
    for arm, seed in itertools.product(("ar", "ngram"), SEEDS):
        run = load(f"sglang/srt-{arm}-{seed}.json")
        cfg = run["engine_options"]
        require(
            run["version"] == "1.0.1"
            and run["mode"] == arm
            and run["seed"] == seed == cfg["random_seed"]
            and run["samples"] == 4096
            and cfg["disable_radix_cache"] is True,
            "unexpected SGLang configuration",
        )
        require(
            all(math.isclose(x, y) for x, y in zip(run["target"], path_law(), strict=True)),
            "wrong SGLang law",
        )
        test = decide("residual", run["counts"], 0.0005)
        require(concordant(test["pearson"], run), "incorrect SGLang test")
        metrics = run["metrics"]
        n = 4096 if arm == "ngram" else 0
        require(
            metrics["verified_requests"] == metrics["verifications"] == n
            and metrics["proposed"] == 2 * n
            and 0 <= metrics["accepted"] <= metrics["proposed"],
            "invalid SGLang counters",
        )
        result.append(
            dict(arm=arm, seed=seed, **metrics, **test["pearson"], tv_lower=test["tv_lower"])
        )
    return result


def admission():
    check = compare_runs(DATA / "omni/native.jsonl", DATA / "omni/full.jsonl")
    require(check == load("omni/parity.json"), "stale native-to-full comparison")
    a, b = check["baseline"], check["candidate"]
    require(
        a["method"] == "native"
        and b["method"] == "full"
        and b["usage"]["actual_keep_ratio"] == 1.0,
        "wrong full control",
    )
    return dict(
        requests=a["requests"],
        exact=check["matching_text_and_stop"],
        failed=a["failed"] + b["failed"],
        capped=a["capped"] + b["capped"],
    )


def race_pilot():
    timings = load("race-pilot/telemetry.json")
    require(
        timings.keys() == {name + suffix for name in PILOTS for suffix in PILOT_ORDER},
        "wrong number of pilot launches",
    )
    results, recorded = [], set()
    for name, (method, budget) in PILOTS.items():
        arms = []
        for suffix in PILOT_ORDER:
            baseline = "-full" in suffix
            parent = (
                DATA / "omni/full.jsonl"
                if baseline
                else DATA / f"race-pilot/{name}-full-{suffix[-1]}.jsonl"
            )
            path = DATA / f"race-pilot/{name}{suffix}.jsonl"
            records = list(read_run(path).values())
            pairing = compare_runs(parent, path)
            run = pairing["candidate"]
            require(
                run["requests"] == 7
                and run["method"] == ("full" if baseline else method)
                and run["order"] == "grouped"
                and run["concurrency"] == 1
                and run["ratio"] == (1.0 if baseline else budget / 100)
                and run["run_id"] not in recorded
                and not run["capped"]
                and not run["failed"],
                "incorrect pilot configuration",
            )
            recorded.add(run["run_id"])
            telemetry = audio_matrix.sampled(timings[name + suffix])
            require(
                run["wall_s"] * 1000 <= telemetry["client_window_ms"] + 1,
                "client exceeds measured window",
            )
            arms.append(
                dict(
                    name=name + suffix,
                    requests=len(records),
                    peak=audio_matrix.peak(records),
                    correct=sum(row["correct"] for row in records),
                    changed=len(pairing["changed_ids"]),
                    lost=pairing["qa_regressions"],
                    recovered=pairing["qa_recoveries"],
                    ttft_ms=[round(run["ttft"][k + "_ms"], 2) for k in ("p50", "p95", "p99")],
                    wall_s=round(run["wall_s"], 3),
                    source=run["usage"]["source_tokens"],
                    kept=run["usage"]["kept_tokens"],
                    cached=run["usage"]["cached_tokens"],
                    **telemetry,
                )
            )
        results.append(dict(method=method, budget=budget, arms=arms))
    return results


def validate_stream(rows):
    expected = [("first", 1, "0")] + [
        ("warm", level, str(i)) for level in (1, 2, 4, 8, 16) for i in range(16)
    ]
    require(
        [(r["phase"], r["concurrency"], r["id"]) for r in rows] == expected
        and all(r["arm"] == "candidate" and r["run"] == 0 and r["rate"] == 24000 for r in rows),
        "unexpected speech client or stream count",
    )
    return summarize(rows, check_repeat=True)


def mode_repeats(paths):
    digests, samples = [], set()
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        validate_stream(rows)
        for r in rows[1:]:
            digests.append(r["pcm_sha256"])
            samples.add(sum(n for _, n in r["chunks"]))
    require(len(samples) == 1, "audio length changed between repetitions")
    return dict(
        requests=len(digests),
        unique_pcm=len(set(digests)),
        first_digest=digests[0],
        mismatches=sum(d != digests[0] for d in digests),
        samples=samples.pop(),
    )


def omni_pilot():
    # A tenant joined after the second launch. These results test only repeatability.
    return {
        label: {
            mode: mode_repeats(
                [DATA / f"omni-pilot/{label}-{mode}{repeat}.jsonl" for repeat in (1, 2)]
            )
            for mode in ("stream", "single")
        }
        for label in ("a1", "b1")
    }


def slots():
    program = load("ssm/program.json")
    require(program == json.loads(json.dumps(fixture())), "slot-table program has changed")
    result = load("ssm/hf.json")
    require(
        result["source"] == "transformers"
        and result["version"] == "5.11.0"
        and len(program["steps"]) == result["checks"] == result["matched"]
        and not result["differences"],
        "incomplete slot-table replay",
    )
    return result


def slot_server():
    results = {}
    for mode in ("ar", "ngram"):
        run = load(f"ssm/sglang-{mode}.json")
        require(
            run["expected"] == CONTINUATION
            and run["mode"] == mode
            and run["settings"]["disable_multimodal"] is True,
            "unexpected slot fixture",
        )
        exact = accepted = partial = verified = 0
        for prompt, row in zip(LURES, run["traces"], strict=True):
            require(
                row["prompt"] == prompt and len(row["path"]) == len(CONTINUATION), "missing lure"
            )
            exact += row["path"] == CONTINUATION
            counts = row["counts"]
            if mode == "ar":
                require(not counts, "unexpected speculative counters")
                continue
            hist = counts["spec_correct_drafts_histogram"]
            width = run["settings"]["speculative_num_draft_tokens"] - 1
            require(
                1 <= len(hist) <= width + 1
                and all(type(x) is int and x >= 0 for x in hist)
                and sum(hist) == counts["spec_verify_ct"]
                and width * sum(hist) == counts["spec_num_proposed_drafts"]
                and sum(i * n for i, n in enumerate(hist)) == counts["spec_num_correct_drafts"],
                "incorrect slot verification counters",
            )
            verified += sum(hist)
            partial += sum(hist[1:width])
            accepted += counts["spec_num_correct_drafts"]
        require(exact == len(LURES) and (mode == "ar" or partial > 0), "probe missed its target")
        results[mode] = dict(
            exact=exact, accepted=accepted, verifications=verified, partial_rounds=partial
        )
    return results


def vocoder():
    result = {}
    for tag in ("base", "pr"):
        run = load(f"vocoder/vocoder-factory-{tag}.json")
        require(
            run["source_sha256"] == digest(ROOT / "results/tts-06-bf16.json")
            and run["via_factory"] is True
            and run["deterministic"] == (tag == "pr")
            and run["sample_rate"] == 24000,
            "unsupported vocoder replay",
        )
        distinct = []
        for frames, row in zip([8, 13, 16, 24, 64, 96], run["results"], strict=True):
            n = len(set(row["pcm16"]))
            require(
                row["frames"] == frames
                and row["samples"] == frames * 1920
                and row["runs"] == len(row["pcm16"]) == 10
                and row["distinct_pcm"] == n
                and (n == 1) == (row["max_delta_pcm16"] == 0),
                "vocoder digest mismatch",
            )
            distinct.append(n)
        result[tag] = distinct
    return result


def vllm():
    results = []
    for arm, seed in itertools.product(("ar", "ngram"), SEEDS):
        run = load(f"vllm/vllm-{arm}-{seed}.json")
        require(
            run["version"] == "0.11.0"
            and run["mode"] == arm
            and run["seed"] == seed
            and run["samples"] == 4096,
            "unexpected vLLM configuration",
        )
        require(
            all(math.isclose(x, y) for x, y in zip(run["target"], path_law(), strict=True)),
            "wrong vLLM law",
        )
        test = decide("residual", run["counts"], 0.0005)
        require(concordant(test["pearson"], run), "incorrect vLLM test")
        metrics = run["metrics"]
        proposed = metrics.get("vllm:spec_decode_num_draft_tokens", 0)
        accepted = metrics.get("vllm:spec_decode_num_accepted_tokens", 0)
        require(
            0 <= accepted <= proposed
            and proposed == (4096 if arm == "ngram" else 0)
            and proposed == metrics.get("vllm:spec_decode_num_drafts", 0),
            "invalid draft metrics",
        )
        results.append(
            dict(
                arm=arm,
                seed=seed,
                proposed=proposed,
                accepted=accepted,
                **test["pearson"],
                tv_lower=test["tv_lower"],
            )
        )
    return results


def packing():
    expected = {
        "a": [2],
        "b": [2, 1],
        "aa": [2, 2],
        "bb": [2, 1, 2, 1],
        "ab": [2, 2, 1],
        "ba": [2, 1, 2],
    }
    results = {}
    for tag in ("stock", "proposed", "fixed"):
        records = list(
            map(json.loads, (DATA / "packing" / f"{tag}-audio.jsonl").read_text().splitlines())
        )
        count = 0
        for group, row in zip(expected, records, strict=True):
            require(
                row["group"] == group and row["expected"] == expected[group],
                "invalid packing fixture",
            )
            if "error" in row:
                require(
                    tag == "stock" and group in ("ab", "ba") and "Sizes of tensors" in row["error"],
                    "unexpected packing failure",
                )
                continue
            require(
                row["packed_equal"] is True
                and row["expected_tokens"] == len(expected[group])
                and row["observed_tokens"] == len(row["observed"])
                and sum(row["expected"]) == sum(row["observed"]),
                "invalid packed values",
            )
            count += row["expected"] == row["observed"]
        results[tag] = count
    return results


def speech():
    result = {}
    for group, label in (("fast-codes", "before"), ("fast-checked", "after")):
        report = load(f"{group}/result.json")
        a, b = (read_traces(DATA / group / f"{tag}.jsonl") for tag in ("dynamic", "fast"))
        check = compare_records(a, b)
        require(
            check == report["report"]
            and report["meta"]["do_sample"] is False
            and report["meta"]["seeds"] == [17, 41],
            "unexpected greedy report",
        )
        require(
            set(a) == {f"prompt-{i}/seed-{seed}" for i in range(8) for seed in (17, 41)},
            "missing speech prompt or seed",
        )
        require(
            all(
                r["stop"] == "cap"
                and len(r["tokens"]) == 12
                and len(r["tokens"][0]) == 16
                and type(r["rng_unchanged"]) is bool
                for rows in (a, b)
                for r in rows.values()
            ),
            "incorrect frame probe",
        )

        def stable(rows):
            return sum(
                rows[f"prompt-{i}/seed-17"]["tokens"] == rows[f"prompt-{i}/seed-41"]["tokens"]
                for i in range(8)
            )

        require(
            stable(a) == 8 and all(r["rng_unchanged"] for r in a.values()),
            "dynamic control drifted",
        )
        result[label] = dict(
            stable_across_seeds=stable(b),
            unchanged_rng=sum(r["rng_unchanged"] for r in b.values()),
            dynamic_matches=check["exact"],
            first=next(iter(check["first_differences"]), None),
        )
    with (DATA / "fast-stream/streams.jsonl").open(encoding="utf-8") as file:
        timing = summarize(map(json.loads, file), check_repeat=True)
    require(timing == load("fast-stream/result.json")["report"], "stream replay mismatch")
    result.update(
        stream=timing["curve"],
        first=timing["first_requests"],
        repeat_mismatches=timing["repeat_mismatches"],
    )
    return result


def build():
    require(
        load("plugin-cache.json") == load("../audio_cache.json"),
        "plugin cache differs from archive",
    )
    qa = load("qa-tetris.json")
    require(
        qa["manifest_sha256"] == load("../audio_manifest.json")["sha256"]
        and len(qa["questions"]) == 7,
        "wrong QA inputs",
    )
    measured = totals(check_qa(load("../audio_tokens.json"), qa))
    require(
        {"tetris_25", "tetris_50", "full", "wrong_audio", "text_only"} <= set(measured),
        "missing QA arm",
    )
    summary = dict(
        vllm=vllm(),
        sglang=sglang(),
        admission=admission(),
        race_pilot=race_pilot(),
        slots=slots(),
        slot_server=slot_server(),
        vocoder=vocoder(),
        omni_pilot=omni_pilot(),
        speech=speech(),
        packing=packing(),
        hf=hf(),
        llama=llama(load("llama.json")),
        rvq={name: residual(load(name + ".json")) for name in RVQ},
        qa=measured,
    )

    # libm implementations differ in the last few bits of the chi-square tail.
    # Round only the rendered p-values, after validating full-precision decisions.
    for family in ("vllm", "sglang", "hf", "llama"):
        for record in summary[family]:
            record["p_value"] = float(format(record["p_value"], ".11g"))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="replace reviewed manifest and summary"
    )
    args = parser.parse_args()
    summary = build()
    if args.write:
        (DATA / "SHA256SUMS").write_text(manifest())
        (DATA / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    verify()
    require(load("summary.json") == summary, "audit summary is stale")
    print(f"{len(RAW)} raw records checked")
