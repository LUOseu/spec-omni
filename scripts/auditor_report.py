"""Recompute the portable audit report and require a closed set of reviewed records."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from pulsespec import audio_matrix, audit_cache
from pulsespec.audio_bench import compare_runs, read_run
from pulsespec.audio_evidence import check_qa, totals
from pulsespec.audit import compare_records, read_traces
from pulsespec.audit_lut import decide
from pulsespec.audit_ssm import CONTINUATION, LURES, fixture, vllm_delta
from pulsespec.lut import paired_report, path_law
from pulsespec.stream_metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/audits"
SEEDS = (17, 41, 97)
RVQ = ("rvq-cpu", "rvq-3090-bfloat16", "rvq-3090-float32", "rvq-gpu", "rvq-a6000-float32")
SPEECH_ARMS = ("stream1", "single1", "single2", "stream2")
LAUNCHES = ("a1", "b1", "b2", "a2")
HF_CASES = (
    "residual",
    "presence",
    "repetition",
    "min-tokens",
    "stop",
    "grammar",
    "thinking",
    "rng",
)
PILOTS = {
    f"{method}-r{budget}": (method, budget)
    for method, budget in itertools.product(("uniform", "triage", "tetris"), (50, 25))
}
PILOT_ORDER = ("-full-1", "-1", "-2", "-full-2")
PROCESSORS = (
    ("native", 100),
    ("full", 100),
    *itertools.product(("uniform", "triage", "tetris"), (50, 25)),
)
MATRICES = ("race", "mmau")
RAW = {
    "mmau-manifest.json",
    "race-manifest.json",
    "race-incomplete.json",
    *(
        f"{dataset}-matrix/{name}"
        for dataset in MATRICES
        for name in ("protocol.json", *(run["name"] + ".json.gz" for run in audio_matrix.plan()))
    ),
    "checkpoints.json",
    "segmented/float32.json",
    "segmented/bfloat16.json",
    "segmented/3090-float32.json",
    "segmented/3090-bfloat16.json",
    *(
        f"processor-{stage}/{method}-{ratio}.json"
        for stage in ("before", "after")
        for method, ratio in PROCESSORS
    ),
    "mmau-inputs.json",
    "omni-speech/plan.json",
    *(
        f"omni-speech/{launch}/{item}"
        for launch in LAUNCHES
        for item in (
            "startup.json",
            "primer.json",
            "device.jsonl",
            *(f"{arm}.jsonl" for arm in SPEECH_ARMS),
        )
    ),
    *(
        f"hf-contracts/{case}-{mode}-{seed}.json"
        for case, mode, seed in itertools.product(HF_CASES, ("ar", "assisted"), SEEDS)
    ),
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
    "ssm/vllm-ar.json",
    "ssm/vllm-ngram.json",
    *(f"vllm-current/vllm-{mode}-{seed}.json" for mode in ("ar", "ngram") for seed in SEEDS),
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


def reference(name):
    """Classify the reference independently from the backend that executed a run."""
    family = name.split("/")[0]
    if name == "checkpoints.json" or name.endswith(
        (
            "-manifest.json",
            "/protocol.json",
            "/plan.json",
            "/telemetry.json",
            "/startup.json",
            "/device.jsonl",
        )
    ):
        return "metadata", []
    if family in {"hf", "hf-contracts"}:
        return "analytical_distribution", []
    if family == "vllm-current":
        return "analytical_distribution", ["lookup8"]
    if family in {"vllm", "sglang"}:
        return "analytical_distribution", ["lookup"]
    if name == "llama.json":
        return "analytical_distribution", ["gguf"]
    if family == "ssm":
        return "synthetic_program", [] if name in {"ssm/program.json", "ssm/hf.json"} else [
            "slot-conditional"
        ]
    if name.startswith("rvq-") or family == "segmented":
        return "model_reference", ["tts-06" if "3090" in name else "tts-17"]
    if family in {"fast-codes", "fast-checked"}:
        return "model_reference", ["tts-06"]
    if family == "fast-stream":
        return "measured_response", ["tts-06", "codec"]
    if family in {"omni-pilot", "omni-speech"}:
        return "measured_response", ["tts-17", "codec"]
    if family == "vocoder":
        return "measured_response", ["codec"]
    if family in {"race-pilot", "omni", "race-matrix", "mmau-matrix"} or name in {
        "race-incomplete.json",
        "qa-tetris.json",
    }:
        return "dataset_labels", ["omni-thinker"]
    if name == "mmau-inputs.json":
        return "measured_inputs", []
    if name == "plugin-cache.json":
        return "structural_contract", ["omni-thinker"]
    if family in {"processor-before", "processor-after", "packing"}:
        return "structural_contract", []
    raise ValueError(f"unknown reference provenance for {name}")


def provenance():
    weights = load("checkpoints.json")
    for group in weights.values():
        require(
            all(
                item["bytes"] > 0 and len(bytes.fromhex(item["sha256"])) == 32
                for item in group.values()
            ),
            "invalid checkpoint digest",
        )
    result = {}
    for filename in sorted(RAW):
        source, artifacts = reference(filename)
        require(set(artifacts) <= weights.keys(), "missing checkpoint inventory")
        observed = "verified_separately" if artifacts else "not_applicable"
        if source == "model_reference" and not filename.startswith("fast-"):
            recorded = load(filename)["weights"]
            require(
                recorded == weights[artifacts[0]]["model.safetensors"]["sha256"],
                "model digest differs from the recorded RVQ reference",
            )
            observed = "captured_in_run"
        if filename.startswith(("ssm/vllm-", "vllm-current/")):
            run = load(filename)
            recorded = (
                run["weight_digest"]
                if filename.startswith("ssm/")
                else run["weight_digests"]["target"]
            )
            key = "model.safetensors" if filename.startswith("ssm/") else "target/model.safetensors"
            require(recorded == weights[artifacts[0]][key], "unexpected vLLM fixture digest")
            observed = "captured_in_run"
        result[filename] = dict(
            sha256=digest(DATA / filename),
            ground_truth_type=source,
            artifacts=artifacts,
            weight_evidence=observed,
        )
    return result


def verify():
    actual = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()}
    require(
        actual == RAW | {"summary.json", "SHA256SUMS", "provenance.json"},
        "unexpected or missing audit files",
    )
    require(load("provenance.json") == provenance(), "stale reference provenance")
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


def checked_hf_contract(data, case, mode, seed):
    assisted = mode == "assisted"
    alpha = 0.001 / (len(HF_CASES) * 2 * len(SEEDS))
    result = decide(case, data["counts"], alpha)
    prompt = len(result["settings"]["prompt"])
    first = str(prompt + (result["settings"]["max_tokens"] - 1 if assisted else 0))
    require(
        data["engine"] == "transformers"
        and data["version"] == "5.11.0"
        and data["mode"] == mode
        and data["case"] == case
        and data["seed"] == seed
        and data["rng_seed"] == 100000 + 100 * seed + 10 * HF_CASES.index(case) + int(assisted)
        and data["samples"] == result["pearson"]["samples"] == 4096
        and data["verified_starts"] == (4096 if assisted else 0)
        and data["first_queries"] == {first: 4096}
        and data["query_lengths"].get(first) == 4096
        and data["query_lengths"].keys() <= {first, "1", "2"}
        and all(type(v) is int and v > 0 for v in data["query_lengths"].values()),
        "incorrect HF generation or query coverage",
    )
    require(
        concordant(result["pearson"], data["pearson"])
        and math.isclose(result["tv_lower"], data["tv_lower"])
        and all(data[k] == result[k] for k in ("settings", "paths", "contract", "verdict"))
        and all(math.isclose(x, y) for x, y in zip(result["target"], data["target"], strict=True)),
        "incorrect HF contract or law",
    )
    return dict(
        case=case,
        mode=mode,
        seed=seed,
        verified_starts=data["verified_starts"],
        tv_lower=result["tv_lower"],
        **result["pearson"],
    )


def hf_contracts():
    return [
        checked_hf_contract(load(f"hf-contracts/{case}-{mode}-{seed}.json"), case, mode, seed)
        for case, mode, seed in itertools.product(HF_CASES, ("ar", "assisted"), SEEDS)
    ]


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


def segmented(data):
    """Cross-check full greedy generation against the independent frame replay."""
    if data["device"] == "NVIDIA GeForce RTX 3090":
        original = load(f"rvq-3090-{data['dtype']}.json")
    else:
        original = load("rvq-gpu.json" if data["dtype"] == "bfloat16" else "rvq-a6000-float32.json")
    frame_replay = dict(
        data, runs=[{k: v for k, v in run.items() if k != "segmented"} for run in data["runs"]]
    )
    require(frame_replay == original, "changed frame inputs or control IDs")
    result = dict(serial_exact=0, attempted=0, exact=0, blocked=0, first=[])
    for run in data["runs"]:
        frames = run["frames"]
        codes = [[r["cb0"], *r["reference"]] for r in frames]
        first_blocks = []
        for width, actual in zip([None, *range(2, 9)], run["segmented"], strict=True):
            inner, outer = (actual["stats"][k] for k in ("residual", "outer"))
            require(
                actual["width"] == width and inner["calls"] == outer["steps"],
                "missing decode steps",
            )
            failure = None
            if width:
                result["attempted"] += 1
                failure = next(
                    (
                        dict(frame=row["frame"], book=j, reference=a, candidate=b)
                        for row in frames
                        for j, (a, b) in enumerate(
                            zip(row["reference"], row["windows"][width - 2]["codes"], strict=True),
                            1,
                        )
                        if a != b
                    ),
                    None,
                )
                require(inner["width"] == width, "unverified residual width")
                for field in ("forwards", "proposed", "accepted", "rejected_blocks"):
                    require(
                        inner.get(field, 0)
                        == sum(r["windows"][width - 2][field] for r in frames[: inner["calls"]]),
                        "unexpected verifier counters before first mismatch",
                    )
            else:
                require(inner["captures"] == 1 and inner["active"] == 1, "missing serial capture")
            if failure:
                require(
                    actual["exact"] is False
                    and "codes" not in actual
                    and actual.get("blocked") == failure
                    and inner["calls"] == failure["frame"],
                    "incorrect first blocked ID",
                )
                result["blocked"] += 1
                first_blocks.append(failure)
            else:
                require(
                    actual["exact"] is True
                    and "blocked" not in actual
                    and actual.get("codes") == codes
                    and inner["calls"] == len(codes),
                    "incomplete segmented parity",
                )
                result["exact" if width else "serial_exact"] += 1
        if first_blocks:
            require(
                len(first_blocks) == 7 and all(x == first_blocks[0] for x in first_blocks),
                "the published first mismatch was not shared across all widths",
            )
            result["first"].append(dict(prompt=run["prompt_index"], **first_blocks[0]))
    return result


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


def processor_cache():
    def hashed(*items):
        return hashlib.sha256(json.dumps(items).encode()).hexdigest()

    reference = load("processor-before/native-100.json")["rows"]
    prior = "e754c56fbc0ed44955d11be137f3e4590d7239dd0c1db3897cb24a9e18b5eadd"
    results = {}
    for stage in ("before", "after"):
        docs, keys, hits = [], set(), 0
        for method, budget in PROCESSORS:
            data = load(f"processor-{stage}/{method}-{budget}.json")
            ratio = budget / 100
            namespace = (
                None
                if method == "native"
                else hashed(
                    "pulsespec-v1",
                    method,
                    method,
                    ratio,
                    prior if method == "triage" else None,
                    None,
                )
            )
            require(
                data["namespace"] == namespace
                and data["method"] == method
                and data["ratio"] == ratio
                and data["engine"] == data["omni"] == "0.34.0"
                and data["device"] == "cpu"
                and len(data["rows"]) == 4,
                "unexpected processor cache protocol",
            )
            docs.append(data)
            for i, row in enumerate(data["rows"]):
                clip = reference[i % 2]["audio_id"]
                frames = (11093, 5693)[i % 2]
                source = (1442, 740)[i % 2]
                key = clip if stage == "before" or not namespace else hashed(namespace, clip)
                require(
                    row["audio_id"] == clip
                    and row["media_hash"] == key
                    and row["mel_frames"] == frames
                    and row["source"] == source
                    and row["kept"] == math.ceil(source * ratio)
                    and row["kept"] + 4 == row["prompt"] == row["positions"]
                    and row["delta"] == 0
                    and row["hits"] == max(i - 1, 0)
                    and row["total"] == i + 1,
                    "cache key, hit count or positional length mismatch",
                )
                keys.add(key)
            hits += data["rows"][-1]["hits"]
        comparisons = [
            audit_cache.compare(a, b)["verdict"] for a, b in itertools.combinations(docs, 2)
        ]
        results[stage] = dict(
            keys=len(keys),
            isolated_pairs=comparisons.count("ISOLATED"),
            pairs=len(comparisons),
            hits=hits,
            requests=sum(len(doc["rows"]) for doc in docs),
        )
    return results


def pcm_inputs(data):
    refs, candidates = set(), set()
    for row in data["unequal"]:
        a, b = row["reference_hash"], row["candidate_hash"]
        first = row["first"]
        require(
            a != b
            and a not in refs
            and b not in candidates
            and len(bytes.fromhex(a)) == len(bytes.fromhex(b)) == 32
            and 0 < row["different"] <= row["samples"] <= data["samples"]
            and 0 <= first["offset"] < row["samples"]
            and 0 < abs(first["reference"] - first["candidate"]) <= row["maximum"] <= 65535,
            "invalid PCM discrepancy",
        )
        refs.add(a)
        candidates.add(b)
    require(len(refs) <= data["recordings"] <= data["questions"], "invalid input counts")
    return dict(
        questions=data["questions"],
        recordings=data["recordings"],
        samples=data["samples"],
        changed_recordings=len(refs),
        changed_samples=sum(r["different"] for r in data["unequal"]),
        max_abs=max(r["maximum"] for r in data["unequal"]),
    )


def check_protocol(dataset, plan):
    probe = load("qa-tetris.json")
    metadata = load(f"{dataset}-manifest.json")
    mmau = dataset == "mmau"
    require(
        plan["dataset"] == dataset
        and metadata["subset"] == ("mmau-test-mini" if mmau else "race-rebuilt")
        and (metadata["questions"], metadata["recordings"]) == ((1000, 904) if mmau else (63, 20))
        and plan["manifest"] == metadata["sha256"]
        and (not mmau or metadata["sha256"] == load("mmau-inputs.json")["candidate_sha256"])
        and plan["warmup"] == (probe["manifest_sha256"] if mmau else None)
        and plan["prior"] == probe["prior_sha256"]
        and plan["cpu_offload_gb"] == 30
        and plan["model_config"]
        == load("checkpoints.json")["omni-thinker"]["config.json"]["sha256"],
        "wrong audio dataset, warmup, offload, prior or model",
    )


def interrupted_race():
    """Only compare completed answer sets. No timing or pooling across devices."""
    controls = audio_matrix.read_launch(DATA / "race-matrix", "full-1")["cohorts"]["quality"]
    labels = {r["id"]: r["answer"] for r in controls}
    results = []
    for group, n in zip(load("race-incomplete.json"), (3, 2), strict=True):
        require(
            [r["launch"] for r in group] == ["full-1", "uniform-50-1", "uniform-25-1"][:n],
            "unexpected partial run order",
        )
        counts = {}
        for launch in group:
            answers = launch["answers"]
            require(
                answers.keys() == labels.keys()
                and set(answers.values()) <= set("ABCD")
                and len(bytes.fromhex(launch["source_sha256"])) == 32,
                "inconsistent partial evidence",
            )
            counts[launch["launch"]] = sum(labels[k] == v for k, v in answers.items())
        results.append(counts)
    return results


def matrix_results(dataset):
    folder = f"{dataset}-matrix"
    protocol = load(f"{folder}/protocol.json")
    check_protocol(dataset, protocol)
    result = audio_matrix.assess(DATA / folder, allow_gaps=True)
    require(
        result["recordings"] == (904 if dataset == "mmau" else 16),
        "unexpected evaluation recording count",
    )
    if dataset == "mmau":
        pcm = load("mmau-inputs.json")
        require(
            round(pcm["samples"] / 16000, 3) == result["audio_s"]
            and all(
                protocol["samples"].get(r["candidate_hash"]) == r["samples"] for r in pcm["unequal"]
            ),
            "MMAU audio export mismatch",
        )
    return result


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
                    e2e_ms=[round(run["latency"][k + "_ms"], 2) for k in ("p50", "p95", "p99")],
                    accuracy_ci95=run["accuracy_ci95"],
                    accuracy_delta_ci95=pairing["accuracy_delta_ci95"],
                    requests_per_s=round(run["requests_per_s"], 7),
                    correct_per_s=round(run["correct_per_s"], 7),
                    phases={
                        k: dict(
                            requests=v["requests"],
                            accuracy=v["accuracy"],
                            ttft_ms=[round(v["ttft"][q + "_ms"], 2) for q in ("p50", "p95", "p99")],
                        )
                        for k, v in run["by_phase"].items()
                    },
                    categories={
                        k: dict(requests=v["requests"], accuracy=v["accuracy"])
                        for k, v in run["by_category"].items()
                    },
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


def omni_live():
    plan = load("omni-speech/plan.json")
    require(
        plan["changed"]
        == {
            "models/qwen3_tts/stages.py": [
                "9b8929aa81d11cc3ba37d4a2ac10da31eb78fa9c7230b376e06e91929ecb009e",
                "7b2935780d906371d4fc8844a27d504827376ac337d1109faff3f190979648ca",
            ]
        },
        "expected only the verified vocoder factory change",
    )
    require(
        plan["builds"] == list(LAUNCHES)
        and plan["modes"] == list(SPEECH_ARMS)
        and plan["concurrency"] == [1, 2, 4, 8, 16]
        and plan["seed"] == 17
        and plan["requests"] == 16
        and plan["text"] == "The last train leaves at nine.",
        "incorrect paired speech workload",
    )
    result = {"startup": {}, "a": {}, "b": {}}
    for label in LAUNCHES:
        root = f"omni-speech/{label}"
        boot = load(root + "/startup.json")
        require(
            0 < boot["pipeline_s"] < boot["ready_s"] <= boot["observed_s"]
            and 0 < boot["warmup_s"] < boot["ready_s"],
            "invalid startup timings",
        )
        samples = [json.loads(s) for s in (DATA / root / "device.jsonl").read_text().splitlines()]
        phases, metadata = audio_matrix.device_log(samples, ["primer", *SPEECH_ARMS])
        require(
            all(r["workers"] > 0 for name in SPEECH_ARMS for r in phases[name]),
            "no active model process during speech measurement",
        )
        primers = load(root + "/primer.json")
        require(
            len(primers) == 2
            and all(
                r["rate"] == 24000 and r["phase"] == "first" and 0 < r["chunks"][0][0] <= r["ms"]
                for r in primers
            ),
            "incorrect speech primer",
        )
        result["startup"][label] = dict(
            **boot,
            **metadata,
            primer_ttfa_ms=[round(row["chunks"][0][0], 2) for row in primers],
            device_peak_mib=max(r["used_mib"] for r in samples),
        )
    for build in ("a", "b"):
        for mode in ("stream", "single"):
            paths = [
                DATA / f"omni-speech/{launch}/{arm}.jsonl"
                for launch in LAUNCHES
                if launch.startswith(build)
                for arm in SPEECH_ARMS
                if arm.startswith(mode)
            ]
            identity = mode_repeats(paths)
            warm = [
                dict(json.loads(s), run=i)
                for i, path in enumerate(paths)
                for s in path.read_text().splitlines()[1:]
            ]
            measured = summarize(warm, check_repeat=True)
            require(measured["repeat_mismatches"] == identity["mismatches"], "PCM count mismatch")
            result[build][mode] = dict(**identity, curve=measured["curve"])
            if mode == "stream":
                buffered = summarize(warm, buffer_ms=100)
                result[build][mode]["stalls_with_100_ms"] = [
                    round(r["stall_rate"] * r["requests"]) for r in buffered["curve"]
                ]
    return result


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


def current_runtime(run):
    require(
        run["version"] == "0.36.0"
        and run["torch"] == "2.14.0+cu130"
        and run["hardware"] == "NVIDIA RTX A6000",
        "wrong vLLM runtime",
    )


def checked_current(run, arm, seed):
    current_runtime(run)
    require(
        run["engine"] == "vllm"
        and run["mode"] == arm
        and run["seed"] == seed
        and run["max_model_len"] == run["max_num_seqs"] == 64
        and run["max_logprobs"] == run["vocab_size"] == 8
        and run["draft_sample_method"] == "default"
        and run["weight_digests"]
        == {"target": load("checkpoints.json")["lookup8"]["target/model.safetensors"]},
        "unexpected eight-token configuration",
    )
    expected = paired_report(run["counts"], 0.0005)
    for record, test in ((run, expected), (run["projected"], expected["projected"])):
        require(
            test["samples"] == 4096
            and all(
                math.isclose(a, b) for a, b in zip(test["target"], record["target"], strict=True)
            )
            and concordant(
                {k: v for k, v in test.items() if k not in ("target", "projected")}, record
            ),
            "incorrect fine or projected result",
        )
    metrics = run["metrics"]
    accepted = metrics.get("vllm:spec_decode_num_accepted_tokens", 0)
    proposed = 4096 if arm == "ngram" else 0
    require(
        type(accepted) is int
        and 0 <= accepted <= proposed
        and (
            not metrics
            if arm == "ar"
            else all(
                metrics.get("vllm:spec_decode_num_" + k) == proposed
                for k in ("drafts", "draft_tokens", "verified_tokens", "verified_tokens_per_pos")
            )
        ),
        "incorrect vLLM verification counts",
    )
    return dict(
        arm=arm,
        seed=seed,
        samples=expected["samples"],
        proposed=proposed,
        accepted=accepted,
        **{
            label: {k: test[k] for k in ("verdict", "p_value", "tv", "df", "alpha")}
            for label, test in (("fine", expected), ("projected", expected["projected"]))
        },
    )


def vllm_current():
    return [
        checked_current(load(f"vllm-current/vllm-{mode}-{seed}.json"), mode, seed)
        for mode, seed in itertools.product(("ar", "ngram"), SEEDS)
    ]


def checked_slots(run, mode):
    current_runtime(run)
    cfg = run["settings"]
    require(
        run["mode"] == mode
        and run["expected"] == CONTINUATION
        and run["ground_truth_type"] == "synthetic_program"
        and run["weight_digest"]
        == load("checkpoints.json")["slot-conditional"]["model.safetensors"]
        and cfg["enable_prefix_caching"] is False
        and cfg["language_model_only"] is True
        and cfg["max_logprobs"] == 16
        and cfg["max_num_seqs"] == 1
        and cfg["enforce_eager"] is True
        and cfg["dtype"] == "bfloat16"
        and cfg["seed"] == 17
        and cfg.get("speculative_config")
        == (
            None
            if mode == "ar"
            else dict(
                method="ngram", num_speculative_tokens=2, prompt_lookup_min=1, prompt_lookup_max=4
            )
        ),
        "unexpected vLLM slot configuration",
    )
    origin = dict(rounds=0, proposed=0, accepted=0, per_position=[0, 0])
    totals = dict(rounds=0, proposed=0, accepted=0, partial_min=0)
    for prompt, row in zip(LURES, run["traces"], strict=True):
        counts = row["counts"]
        require(
            row["prompt"] == prompt
            and row["path"] == CONTINUATION
            and row["first_wrong"] is None
            and counts == vllm_delta(origin, counts),
            "invalid slot trace or proposal lengths",
        )
        for field in totals:
            totals[field] += counts[field]
    require(
        run["verdict"] == "MATCHES_CORRECT"
        and (totals["rounds"] == 0 if mode == "ar" else totals["partial_min"] > 0),
        "insufficient partial acceptance coverage",
    )
    return dict(exact=len(LURES), **totals)


def vllm_slots():
    return {mode: checked_slots(load(f"ssm/vllm-{mode}.json"), mode) for mode in ("ar", "ngram")}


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
        vllm_current=vllm_current(),
        vllm_slots=vllm_slots(),
        sglang=sglang(),
        admission=admission(),
        race_pilot=race_pilot(),
        race_interrupted=interrupted_race(),
        mmau_inputs=pcm_inputs(load("mmau-inputs.json")),
        processor_cache=processor_cache(),
        slots=slots(),
        slot_server=slot_server(),
        vocoder=vocoder(),
        omni_pilot=omni_pilot(),
        omni_live=omni_live(),
        speech=speech(),
        packing=packing(),
        hf=hf(),
        hf_contracts=hf_contracts(),
        llama=llama(load("llama.json")),
        rvq={name: residual(load(name + ".json")) for name in RVQ},
        segmented={
            variant: segmented(load(f"segmented/{variant}.json"))
            for variant in ("float32", "bfloat16", "3090-float32", "3090-bfloat16")
        },
        qa=measured,
    )

    for dataset in MATRICES:
        summary[dataset + "_matrix"] = matrix_results(dataset)
    # libm implementations differ in the last few bits of the chi-square tail.
    # Round only the rendered p-values, after validating full-precision decisions.
    for record in summary["vllm_current"]:
        for key in ("fine", "projected"):
            for field in ("p_value", "tv"):
                record[key][field] = float(format(record[key][field], ".11g"))
    for family in ("vllm", "sglang", "hf", "hf_contracts", "llama"):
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
        (DATA / "provenance.json").write_text(
            json.dumps(provenance(), indent=2, allow_nan=False) + "\n"
        )
        (DATA / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    verify()
    require(load("summary.json") == summary, "audit summary is stale")
    print(f"{len(RAW)} raw records checked")
