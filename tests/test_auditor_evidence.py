"""Recompute the real engine checks. Never infer speed or speculation from a match."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from pulsespec.audio_evidence import check_qa, totals

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/audits"


def load(name):
    return json.loads((DATA / name).read_text())


@pytest.fixture
def report():
    spec = importlib.util.spec_from_file_location(
        "auditor_report", ROOT / "scripts/auditor_report.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_checked_tetris():
    trace = load("../audio_tokens.json")
    qa = load("qa-tetris.json")
    table = totals(check_qa(trace, qa))
    assert table["tetris_25"]["correct"] == 3 and table["tetris_50"]["correct"] == 4
    assert table["full"]["correct"] == 5
    with pytest.raises(ValueError):
        check_qa(trace, dict(qa, transition_layer_index=30))
    assert load("plugin-cache.json") == load("../audio_cache.json")


def test_exact_law_and_counters(report):
    data = load("llama.json")
    results = report.llama(data)
    assert len(results) == 9
    for changes in ({"generated": 17}, {"proposed": 0}, {"accepted": 4097}):
        bad = copy.deepcopy(data)
        bad["runs"][3]["metrics"].update(changes)
        with pytest.raises(ValueError):
            report.llama(bad)
    for k, value in (
        ("seed", 41),
        ("verdict", "DEFECT_CONFIRMED"),
        ("tv_lower", 0.5),
        ("counts", [64] * 64),
    ):
        bad = copy.deepcopy(data)
        bad["runs"][0][k] = value
        with pytest.raises(ValueError):
            report.llama(bad)


def test_validate_all_windows_and_negative_controls(report):
    results = report.residual(load("rvq-gpu.json"))
    assert [r["exact"] for r in results] == [56, 55, 55, 55, 55, 55, 55]
    assert [r["exact"] for r in report.residual(load("rvq-cpu.json"))] == [96] * 7
    assert [r["exact"] for r in report.residual(load("rvq-3090-bfloat16.json"))] == [46] * 6 + [47]
    for key, value in (
        ("accepted", 200),
        ("proposed", -1),
        ("codes", [1, 2]),
        ("width", 4),
        ("forwards", 0),
    ):
        bad = load("rvq-gpu.json")
        bad["runs"][0]["frames"][0]["windows"][0][key] = value
        with pytest.raises(ValueError):
            report.residual(bad)


def test_closed_report(report):
    report.verify()
    actual = report.build()
    assert actual == load("summary.json")


def test_replay_measured_faster_cases(report):
    result = report.speech()
    assert (
        result["before"]["stable_across_seeds"] == 0 and result["after"]["stable_across_seeds"] == 8
    )
    assert result["before"]["unchanged_rng"] == 0 and result["after"]["unchanged_rng"] == 16
    assert result["after"]["dynamic_matches"] == 0
    assert [r["concurrency"] for r in result["stream"]] == [1, 2, 4, 8, 16]
    assert all(r["requests"] == 16 for r in result["stream"])


def test_packing_order_and_boundaries(report):
    assert report.packing() == {"stock": 4, "proposed": 2, "fixed": 6}


def test_repeat_vllm(report):
    rows = report.vllm()
    assert len(rows) == 6 and all(r["samples"] == 4096 for r in rows)
    assert sum(r["proposed"] for r in rows) == 12288


def test_gpu_precision_pairs(report):
    for fp32, bf16 in [("rvq-3090-float32", "rvq-3090-bfloat16"), ("rvq-a6000-float32", "rvq-gpu")]:
        a, b = (load(f"{name}.json") for name in (fp32, bf16))
        assert a["device"] == b["device"] and a["weights"] == b["weights"]
        assert a["torch"] == b["torch"] and a["dtype"] == "float32" and b["dtype"] == "bfloat16"
        assert [x["exact"] for x in report.residual(a)] == [96] * 7


def test_sglang_counters_and_native_parity(report):
    rows = report.sglang()
    assert len(rows) == 6 and all(r["samples"] == 4096 for r in rows)
    assert sum(r["proposed"] for r in rows) == 24576
    assert sum(r["accepted"] for r in rows) == 2970
    assert report.admission() == dict(requests=7, exact=7, failed=0, capped=0)


def test_sglang_slot_execution(report):
    results = report.slot_server()
    assert results["ar"]["exact"] == 4 and results["ngram"]["exact"] == 4
    assert results["ar"]["partial_rounds"] == 0 and results["ngram"]["partial_rounds"] == 4
    assert results["ngram"]["verifications"] == 24 and results["ngram"]["accepted"] == 4


def test_vocoder_repeated_digests(report):
    counts = report.vocoder()
    assert counts["base"] == [4, 10, 10, 10, 10, 1] and counts["pr"] == [1] * 6


def test_summary_tolerates_libm_roundoff_without_changing_decision(report, monkeypatch):
    import math

    before = report.build()
    decide = report.decide

    def linux_libm(*args, **kwargs):
        case = decide(*args, **kwargs)
        pearson = case["pearson"]
        pearson["p_value"] = math.nextafter(pearson["p_value"], 1.0)
        return case

    monkeypatch.setattr(report, "decide", linux_libm)
    assert report.build() == before


def test_http_omni_pilot_only_compares_equal_modes(report):
    result = report.omni_pilot()
    assert result["a1"]["stream"]["unique_pcm"] == 1
    assert result["a1"]["single"]["unique_pcm"] == 160
    assert result["b1"]["single"]["unique_pcm"] == 1
    assert result["b1"]["stream"]["unique_pcm"] == 1
    assert result["a1"]["stream"]["first_digest"] == result["b1"]["stream"]["first_digest"]
    assert result["a1"]["stream"]["samples"] == 59520
    assert result["a1"]["single"]["samples"] == 61440
    assert all("ttfa_ms" not in cohort for arm in result.values() for cohort in arm.values())


def test_omni_pilot_rejects_repeated_cohort_or_missing_requests(report):
    raw = DATA / "omni-pilot/a1-single1.jsonl"
    rows = [json.loads(s) for s in raw.read_text().splitlines()]
    assert report.validate_stream(rows)["repeat_mismatches"] == 79
    for bad in (rows[:-1], rows[1:], rows + rows[-1:], [dict(r, rate=48000) for r in rows]):
        with pytest.raises(ValueError):
            report.validate_stream(bad)


def test_development_audio_uses_independent_baselines_and_observed_tokens(report):
    rows = report.race_pilot()
    assert len(rows) == 6
    assert {r["budget"] for r in rows} == {25, 50}
    assert {r["method"] for r in rows} == {"uniform", "triage", "tetris"}
    for row in rows:
        a1, b1, b2, a2 = row["arms"]
        assert a1["correct"] == a2["correct"] == 5
        assert b1["correct"] == b2["correct"]
        assert a1["kept"] == a2["source"] == a1["source"]
        assert b1["source"] == b2["source"] == a1["source"]
        assert b1["kept"] == b2["kept"] < b1["source"]
        assert all(r["peak"] == 1 and r["requests"] == 7 for r in row["arms"])
        assert b1["correct"] == 5 - b1["lost"] + b1["recovered"]
        assert b2["correct"] == 5 - b2["lost"] + b2["recovered"]


def test_real_hf_contract_counters_and_settings(report):
    results = report.hf_contracts()
    assert len(results) == 48
    for row in results:
        assert row["samples"] == 4096 and 0 <= row["p_value"] <= 1
        assert row["verified_starts"] == (4096 if row["mode"] == "assisted" else 0)
    assert sum(r["verified_starts"] for r in results) == 98304


def test_reject_relabelled_known_law_or_missing_assistance(report):
    archived = load("hf-contracts/rng-assisted-17.json")
    for patch in (
        dict(mode="ar"),
        dict(seed=21),
        dict(first_queries={"5": 4096}),
        dict(verified_starts=0),
        dict(settings={}),
        dict(counts=[64] * 64),
    ):
        with pytest.raises(ValueError):
            report.checked_hf_contract({**archived, **patch}, "rng", "assisted", 17)


def test_speech_http_retries_and_control_noise(report):
    result = report.omni_live()
    assert list(result["startup"]) == ["a1", "b1", "b2", "a2"]
    for build in ("a", "b"):
        for mode in ("stream", "single"):
            row = result[build][mode]
            assert row["requests"] == 320
            assert row["unique_pcm"] == (320 if build == "a" and mode == "single" else 1)
            assert [r["peak_inflight"] for r in row["curve"]] == [1, 2, 4, 8, 16]
            assert all(r["runs"] == 4 and r["requests"] == 64 for r in row["curve"])
    assert result["a"]["stream"]["first_digest"] == result["b"]["stream"]["first_digest"]
    assert result["b"]["single"]["samples"] == 61440
    for build in ("a", "b"):
        assert result[build]["stream"]["stalls_with_100_ms"] == [0, 0, 0, 0, 64]
        assert all(r["stall_rate"] == 1 for r in result[build]["stream"]["curve"])


def test_speech_http_rejects_altered_candidate_and_startup(report, monkeypatch):
    original = report.load

    def changed(name):
        data = original(name)
        if name == "omni-speech/plan.json":
            data["changed"]["extra.py"] = ["a", "b"]
        return data

    monkeypatch.setattr(report, "load", changed)
    with pytest.raises(ValueError, match="factory"):
        report.omni_live()


def test_public_dataset_pcm_change_is_local_to_low_sample_bits(report):
    diff = load("mmau-inputs.json")
    assert report.pcm_inputs(diff) == dict(
        questions=1000,
        recordings=904,
        samples=207702234,
        changed_recordings=41,
        changed_samples=9923,
        max_abs=1,
    )
    first = diff["unequal"][0]
    for changes in (
        dict(maximum=0),
        dict(different=first["samples"] + 1),
        dict(reference_hash=first["candidate_hash"]),
    ):
        broken = copy.deepcopy(diff)
        broken["unequal"][0].update(changes)
        with pytest.raises(ValueError):
            report.pcm_inputs(broken)


def test_real_vllm_omni_cache_and_positions(report, monkeypatch):
    result = report.processor_cache()
    assert result["before"]["keys"] == 2
    assert result["after"]["keys"] == 16
    assert result["before"]["isolated_pairs"] == 0 and result["after"]["isolated_pairs"] == 28
    assert result["after"]["hits"] == 16 and result["after"]["requests"] == 32
    original = report.load

    def changed(name):
        data = original(name)
        if name == "processor-after/triage-25.json":
            data["rows"][0]["media_hash"] = data["rows"][0]["audio_id"]
        return data

    monkeypatch.setattr(report, "load", changed)
    with pytest.raises(ValueError, match="cache"):
        report.processor_cache()


def test_integrated_residual_gates_are_bound_to_actual_first_disagreement(report):
    fp32 = load("segmented/float32.json")
    bf16 = load("segmented/bfloat16.json")
    for result, blocked in [(report.segmented(fp32), 0), (report.segmented(bf16), 56)]:
        assert result["blocked"] == blocked and result["attempted"] == 56
        assert result["serial_exact"] == 8 and result["exact"] == 56 - blocked
    assert report.segmented(bf16)["first"][0] == dict(
        prompt=0, frame=3, book=12, reference=659, candidate=1343
    )
    for key in ("candidate", "reference", "frame", "book"):
        invalid = copy.deepcopy(bf16)
        invalid["runs"][0]["segmented"][1]["blocked"][key] += 1
        with pytest.raises(ValueError):
            report.segmented(invalid)
    fp32["runs"][0]["segmented"][1]["codes"][0][3] += 1
    with pytest.raises(ValueError):
        report.segmented(fp32)


def test_each_observation_has_reference_type_and_matching_input_digest(report):
    provenance = report.provenance()
    assert set(provenance) == report.RAW
    for filename, entry in provenance.items():
        assert entry["ground_truth_type"] in {
            "analytical_distribution",
            "synthetic_program",
            "model_reference",
            "measured_response",
            "dataset_labels",
            "measured_inputs",
            "structural_contract",
            "metadata",
        }
        assert entry["sha256"] == report.digest(DATA / filename)
        assert set(entry["artifacts"]) <= load("checkpoints.json").keys()
    assert provenance["hf/17.json"]["ground_truth_type"] == "analytical_distribution"
    assert provenance["fast-stream/streams.jsonl"]["artifacts"] == ["tts-06", "codec"]
    assert provenance["segmented/bfloat16.json"]["ground_truth_type"] == "model_reference"
    assert provenance["race-pilot/triage-r25-1.jsonl"]["ground_truth_type"] == "dataset_labels"
    assert provenance["ssm/sglang-ngram.json"]["artifacts"] == ["slot-conditional"]
    assert provenance["sglang/srt-ar-17.json"]["artifacts"] == ["lookup"]
    assert provenance["llama.json"]["artifacts"] == ["gguf"]


def test_pilot_report_retains_latency_and_recording_cluster_uncertainty(report):
    for group in report.race_pilot():
        for row in group["arms"]:
            assert len(row["accuracy_ci95"]) == 2 and len(row["accuracy_delta_ci95"]) == 2
            assert row["correct_per_s"] == pytest.approx(row["correct"] / row["wall_s"], rel=0.0001)
            assert row["phases"]["first"]["requests"] == 2
            assert row["phases"]["followup"]["requests"] == 5
            assert row["categories"]["race-rebuilt"]["requests"] == 7


def test_segmented_pair_also_matches_the_3090_teacher_forced_replay(report):
    for dtype, blocked in [("float32", 0), ("bfloat16", 56)]:
        result = report.segmented(load(f"segmented/3090-{dtype}.json"))
        assert result["blocked"] == blocked and result["attempted"] == 56
        assert result["serial_exact"] == 8 and result["exact"] == 56 - blocked
    assert result["first"][0] == dict(prompt=0, frame=7, book=6, reference=192, candidate=1244)


def test_vllm_036_recomputes_fine_and_folded_laws_and_partial_rounds(report):
    result = report.vllm_current()
    assert len(result) == 6 and all(item["samples"] == 4096 for item in result)
    assert sum(r["proposed"] for r in result) == 12288
    assert report.vllm_slots()["ngram"]["partial_min"] == 2
    data = load("vllm-current/vllm-ngram-17.json")
    for section, key in [
        ("metrics", "vllm:spec_decode_num_drafts"),
        ("projected", "counts"),
        ("projected", "p_value"),
        ("weight_digests", "target"),
    ]:
        broken = copy.deepcopy(data)
        broken[section][key] = 0
        with pytest.raises(ValueError):
            report.checked_current(broken, "ngram", 17)
    slot = load("ssm/vllm-ngram.json")
    slot["traces"][1]["counts"]["partial_min"] = 1
    with pytest.raises(ValueError):
        report.checked_slots(slot, "ngram")


def test_qa_matrix_checks_model_prior_and_dataset_pairing(report):
    probe = load("qa-tetris.json")
    manifests = load("mmau-inputs.json")
    protocol = dict(
        dataset="mmau",
        cpu_offload_gb=30,
        model_config=load("checkpoints.json")["omni-thinker"]["config.json"]["sha256"],
        prior=probe["prior_sha256"],
        manifest=manifests["candidate_sha256"],
        warmup=probe["manifest_sha256"],
    )
    report.check_protocol("mmau", protocol)
    for field in ("model_config", "prior", "manifest", "warmup", "dataset", "cpu_offload_gb"):
        with pytest.raises(ValueError):
            report.check_protocol("mmau", dict(protocol, **{field: None}))


def test_mmau_qa_matrix_repeats_are_not_pooled(report):
    results = report.matrix_results("mmau")
    clients = results["clients"]
    assert results["recordings"] == 904
    assert len(clients) == 15
    a, b = [clients[f"full-{i}"]["cohorts"]["quality"] for i in [1, 2]]
    assert a["requests"] == b["requests"] == 1000
    assert a["correct"] == b["correct"] == 775
    assert b["changed"] == 4 and b["lost"] == b["recovered"]
    assert a["device_peak_mib"] is None and b["device_peak_mib"] > 0
    assert a["timing_status"] == "client_only"
    assert a["phases"]["followup"]["requests"] == 96
    assert results["repeat_changes"]["full"] == 4
    assert results["repeat_changes"]["tetris-50"] == 1
    assert results["responses"] == 17513
    assert clients["triage-50-2"]["cohorts"]["quality"]["baseline"] == "full-2"
    assert (
        sum(c["cohorts"].get("quality", {}).get("requests", 0) for c in clients.values()) == 14000
    )


def test_long_audio_matrix_preserves_complete_series_and_excludes_interrupted_ones(report):
    result = report.matrix_results("race")
    clients = result["clients"]
    assert result["recordings"] == 16 and result["responses"] == 1866 and result["audio_s"] == 1377
    assert result["repeat_changes"]["tetris-25"] == 6
    assert all(r["telemetry"]["max_interval_ms"] <= 2500 for r in clients.values())
    for i in (1, 2):
        full = clients[f"full-{i}"]["cohorts"]["quality"]
        triage = clients[f"triage-50-{i}"]["cohorts"]["quality"]
        assert full["correct"] == triage["correct"] == 46
        assert triage["lost"] == triage["recovered"] == 1
    assert report.interrupted_race() == [
        {"full-1": 46, "uniform-50-1": 45, "uniform-25-1": 35},
        {"full-1": 46, "uniform-50-1": 45},
    ]
