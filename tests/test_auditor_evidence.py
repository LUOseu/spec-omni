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
