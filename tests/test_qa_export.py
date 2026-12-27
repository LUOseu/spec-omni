"""Public QA rows keep native controls, repeated baselines and telemetry gaps distinct."""

import csv
import importlib.util
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_export_preserves_partial_measurement_and_quantiles_without_pooling():
    spec = importlib.util.spec_from_file_location(
        "audio_results", ROOT / "scripts/audio_results.py"
    )
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    cohort = dict(
        baseline="native",
        requests=8,
        recordings=7,
        correct=5,
        lost=1,
        recovered=0,
        changed=2,
        capped=0,
        source=180,
        kept=90,
        prompt=240,
        cached=51,
        wall_s=8,
        requests_per_s=1,
        correct_per_s=0.625,
        peak_inflight=4,
        timing_status="client_only",
        device_peak_mib=None,
        ttft_ms=[605, 820, 972],
        e2e_ms=[1200, 1520, 1720],
        phases={
            "first": dict(requests=7, prompt=210, cached=25),
            "followup": dict(requests=1, prompt=30, cached=26),
        },
        accuracy_ci95=[0.5, 0.75],
        accuracy_delta_ci95=[-0.25, 0],
    )
    arm = dict(
        ready_s=22.8,
        telemetry=dict(startup_peak_mib=44100, gaps_ms={"c4": [2700, 3400]}),
        cohorts={
            "c4": cohort,
            "quality": dict(cohort, device_peak_mib=43100, timing_status="sampled"),
        },
    )
    data = {"race_matrix": {"clients": {"uniform-50-1": arm}}}
    rows = list(csv.DictReader(io.StringIO(report.export(data))))
    assert len(rows) == 2
    assert rows[0]["cohort"] == "c4" and rows[0]["device_peak_mib"] == ""
    assert rows[0]["gap_count"] == "2" and rows[0]["max_gap_ms"] == "3400"
    assert rows[0]["followup_cached"] == "26" and rows[0]["ttft_p99_ms"] == "972"
    assert rows[1]["cohort"] == "quality" and rows[1]["device_peak_mib"] == "43100"
    assert rows[1]["baseline"] == "native" and rows[1]["startup_peak_mib"] == "44100"
    with pytest.raises(ValueError):
        report.export({})
