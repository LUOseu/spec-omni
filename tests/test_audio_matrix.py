"""Plan identical cold-cache workloads, record actual overlap and fail closed on bad isolation."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pulsespec import audio_matrix

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bench_audio_matrix.py"


def rows(n, questions=1):
    return [
        dict(id=f"q-{i}-{j}", audio_id=f"a-{i}", category=f"cat{i % 3}", task="qa")
        for i in range(n)
        for j in range(questions)
    ]


def test_palindrome_pairs_each_compressor_with_full():
    plan = audio_matrix.plan()
    assert len(plan) == 15
    assert [r["name"] for r in plan[:4]] == ["native", "full-1", "uniform-50-1", "uniform-25-1"]
    assert [r["name"] for r in plan[-2:]] == ["uniform-50-2", "full-2"]
    for first, last in zip(plan[1:8], reversed(plan[8:]), strict=True):
        assert first["method"] == last["method"] and first["ratio"] == last["ratio"]
        if first["method"] != "full":
            assert first["baseline"] == "full-1" and last["baseline"] == "full-2"


def test_first_question_curve_is_disjoint_from_development_and_priming():
    data = rows(20, 3)
    warm, curve, all_qa = audio_matrix.workloads("race", data)
    assert [r["id"] for r in warm] == ["q-2-0", "q-3-0"]
    assert len(curve) == 16 and len(all_qa) == 48
    assert all(r["id"].endswith("-0") for r in curve)
    assert {q["audio_id"] for q in all_qa}.isdisjoint(r["audio_id"] for r in data[:12])
    with pytest.raises(ValueError):
        audio_matrix.workloads("race", rows(19))


def test_balanced_deterministic_mmau_and_external_warmup():
    data = rows(1000)
    warm = [dict(r, audio_id="external" + r["audio_id"]) for r in rows(2)]
    a, b, quality = audio_matrix.workloads("mmau", data, warm)
    assert a == warm and len(quality) == 1000 and len(b) == 48
    assert [r["category"] for r in b] == ["cat0", "cat1", "cat2"] * 16
    assert b == audio_matrix.workloads("mmau", list(reversed(data)), warm)[1]
    with pytest.raises(ValueError, match="overlap"):
        audio_matrix.workloads("mmau", data, data[:1])
    with pytest.raises(ValueError):
        audio_matrix.workloads("mmau", rows(36), warm)


def test_peak_inflight_excludes_repeated_clip_overlap_and_out_of_bound_counts():
    records = [
        dict(audio_id="a", start_ms=1, e2e_ms=6, concurrency=2),
        dict(audio_id="b", start_ms=3, e2e_ms=2, concurrency=2),
        dict(audio_id="b", start_ms=5, e2e_ms=4, concurrency=2),
    ]
    assert audio_matrix.peak(records) == 2
    for extra in [dict(records[0], audio_id="c"), records[1]]:
        with pytest.raises(ValueError):
            audio_matrix.peak(records + [extra])


def test_matrix_plan_does_not_create_output(tmp_path):
    out = tmp_path / "run"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dataset",
            "race",
            "--gpu",
            "0",
            "--model",
            "weights",
            "--prior",
            "prior",
            "--out",
            str(out),
            "--manifest",
            "data",
            "--cpu-offload-gb",
            "30",
        ],
        capture_output=True,
        env=dict(os.environ, PYTHONPATH=str(SCRIPT.parents[1] / "src")),
        check=True,
    )
    plan = json.loads(proc.stdout)
    assert plan["runs"] == audio_matrix.plan() and plan["levels"] == [1, 2, 4, 8, 16]
    assert plan["cpu_offload_gb"] == 30 and not out.exists()


def test_flush_cache_checks_response_and_closes_connection(monkeypatch):
    spec = importlib.util.spec_from_file_location("matrix_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = []
    response = SimpleNamespace(status=200, read=lambda: b"Cache flushed.\n")

    class Session:
        def request(self, method, path):
            events.append((method, path))

        def getresponse(self):
            return response

        def close(self):
            events.append("closed")

    monkeypatch.setattr(module.http.client, "HTTPConnection", lambda *a, **k: Session())
    module.flush(30001)
    assert events == [("POST", "/flush_cache?timeout=30"), "closed"]
    for status in (200, 400):
        response.status = status
        response.read = lambda: b"Flush cache failed."
        with pytest.raises(RuntimeError):
            module.flush(30001)
        assert events[-1] == "closed"


def test_sampled_peaks_distinguish_startup_and_active_and_reject_gaps():
    timings = dict(
        ready_ms=2000,
        before_ms=2200,
        done_ms=4200,
        device=[
            [500, 40000, 10],
            [1000, 43000, 20],
            [1500, 41000, 12],
            [2000, 41200, 2],
            [2500, 40300, 49],
            [3000, 38000, 95],
            [3500, 41000, 90],
            [4000, 38000, 89],
        ],
    )
    assert audio_matrix.sampled(timings) == dict(
        ready_ms=2000,
        client_window_ms=2000,
        load_peak_mib=43000,
        active_peak_mib=41000,
        samples=8,
        max_interval_ms=500,
    )
    for change in [
        dict(device=timings["device"][:4]),
        dict(device=timings["device"][:1] + timings["device"][-1:]),
        dict(device=timings["device"] + [[4100, -3, 100]]),
        dict(device=timings["device"] + [[4010, 5, 111]]),
        dict(ready_ms=2700),
    ]:
        with pytest.raises(ValueError):
            audio_matrix.sampled({**timings, **change})


def test_launch_fingerprint_must_cover_all_raw_inputs(tmp_path):
    spec = importlib.util.spec_from_file_location("matrix_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    paths = [
        "startup.json",
        "device.jsonl",
        "quality.jsonl",
        "warmup.jsonl",
        *[f"c{level}.jsonl" for level in [1, 2, 4, 8, 16]],
    ]
    for path in paths:
        (tmp_path / path).write_text("{}")
    (tmp_path / "completed.json").write_text(
        json.dumps({k: module.digest(tmp_path / k) for k in paths})
    )
    module.check_completed(tmp_path)
    (tmp_path / "c1.jsonl").write_text("stale")
    with pytest.raises(ValueError):
        module.check_completed(tmp_path)


def test_native_is_a_serial_admission_control_only(tmp_path):
    spec = importlib.util.spec_from_file_location("matrix_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    warm, curve, qa = audio_matrix.workloads("race", rows(20, 2))
    control = module.cohorts("native", (warm, curve, qa))
    assert control == [("warmup", warm, 1), ("c1", curve, 1)]
    for method in ["full", "uniform", "triage", "tetris"]:
        groups = module.cohorts(method, (warm, curve, qa))
        assert groups == [
            ("warmup", warm, 1),
            *[(f"c{level}", curve, level) for level in (1, 2, 4, 8, 16)],
            ("quality", qa, 16),
        ]


def test_validate_packed_records_and_recompute_exact_pair():
    from pulsespec import audio_bench

    source = SCRIPT.parents[1] / "docs/audits/omni"
    native = audio_bench.read_run(source / "native.jsonl")
    full = audio_bench.read_run(source / "full.jsonl")
    rows = list(full.values())
    assert audio_bench.validate_rows(rows) == full
    paired = audio_bench.compare_rows(native, full)
    assert paired == audio_bench.compare_runs(source / "native.jsonl", source / "full.jsonl")
    with pytest.raises(ValueError):
        audio_bench.validate_rows(rows[1:])
    with pytest.raises(ValueError):
        audio_bench.validate_rows([dict(rows[0], correct=not rows[0]["correct"]), *rows[1:]])


def test_matrix_summary_requires_active_process_and_consistent_fields():
    from pulsespec import audio_bench

    folder = SCRIPT.parents[1] / "docs/audits/omni"
    rows = list(audio_bench.read_run(folder / "full.jsonl").values())
    native = audio_bench.read_run(folder / "native.jsonl")
    samples = [
        dict(ms=i * 500, phase="c1", used_mib=42000 + i, util_pct=60, workers=1, foreign=0)
        for i in range(1, 63)
    ]
    result = audio_matrix.measurement(rows, native, samples, level=1, method="full", ratio=None)
    assert result["correct"] == 5 and result["changed"] == 0 and result["requests"] == 7
    assert result["peak_inflight"] == 1 and result["device_peak_mib"] == 42062
    assert result["kept"] == result["source"] == 7286
    assert result["categories"] == {"race-rebuilt": [5, 7]}
    for bad in ([], [dict(s, foreign=1) for s in samples], [dict(s, workers=0) for s in samples]):
        with pytest.raises(ValueError):
            audio_matrix.measurement(rows, native, bad, level=1, method="full", ratio=None)
    with pytest.raises(ValueError):
        audio_matrix.measurement(rows, native, samples, level=2, method="full", ratio=None)
    with pytest.raises(ValueError):
        audio_matrix.measurement(rows, native, samples, level=1, method="triage", ratio=0.5)


def test_pack_one_launch_only_contains_measurements_and_is_reproducible(tmp_path):
    import gzip
    import shutil

    spec = importlib.util.spec_from_file_location("matrix_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "native"
    path.mkdir()
    (path / "startup.json").write_text('{"ready_s":99.0}')
    (path / "device.jsonl").write_text(
        '{"ms":1000,"phase":"startup","workers":0,"foreign":0,"used_mib":98,"util_pct":0}\n'
    )
    for name in ("warmup", "c1"):
        shutil.copyfile(
            SCRIPT.parents[1] / "docs/audits/omni/native.jsonl", path / (name + ".jsonl")
        )
    (path / "completed.json").write_text(
        json.dumps({p.name: module.digest(p) for p in path.iterdir()})
    )
    (path / "server.log").write_text("private cloud information")
    outs = [tmp_path / "first.json.gz", tmp_path / "second.json.gz"]
    for out in outs:
        module.pack_launch(path, out)
    assert outs[0].read_bytes() == outs[1].read_bytes()
    serial = gzip.decompress(outs[0].read_bytes())
    assert b"private" not in serial
    raw = json.loads(serial)
    assert sorted(raw) == ["cohorts", "device", "name", "ready_s"]
    assert sorted(raw["cohorts"]) == ["c1", "warmup"] and len(raw["cohorts"]["c1"]) == 7
    assert raw["ready_s"] == 99 and raw["name"] == "native"
    with pytest.raises(FileExistsError):
        module.pack_launch(path, outs[0])
    (path / "warmup.jsonl").write_text("stale")
    with pytest.raises(ValueError):
        module.pack_launch(path, tmp_path / "bad.json.gz")


def test_device_log_for_archived_matrix_must_be_contiguous_and_owned():
    samples = [
        dict(
            ms=i * 500,
            phase="startup" if i < 2 else "c1",
            used_mib=42000 + i,
            util_pct=60,
            workers=int(i >= 2),
            foreign=0,
        )
        for i in range(1, 63)
    ]
    phases, summary = audio_matrix.device_log(samples, ["c1"])
    assert len(phases["c1"]) == 61
    assert summary == {"max_interval_ms": 500, "samples": 62, "startup_peak_mib": 42001}
    for bad in (
        samples[1:],
        samples[:1],
        samples[:1] + samples[9:],
        [dict(s, foreign=1) for s in samples],
        list(reversed(samples)),
    ):
        with pytest.raises(ValueError):
            audio_matrix.device_log(bad, ["c1"])


def test_release_metadata_excludes_paths_and_checks_manifest(tmp_path):
    import hashlib
    import os
    import wave

    from pulsespec import audio_bench

    wav = tmp_path / "test.wav"
    with wave.open(str(wav), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(b"\0\0" * 8000)
    manifest = tmp_path / "input.jsonl"
    record = dict(
        id="demo",
        audio_id=hashlib.sha256(wav.read_bytes()).hexdigest(),
        audio=wav.name,
        task="qa",
        question="private text",
        choices=["speaker", "music"],
        answer="A",
        category="speech",
    )
    manifest.write_text(json.dumps(record) + "\n")
    spec = importlib.util.spec_from_file_location("matrix_runner", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = audio_bench.read_manifest(manifest)
    actual = module.inventory(rows)
    assert actual == {record["audio_id"]: 8000}
    assert "private" not in json.dumps(actual) and os.fspath(tmp_path) not in json.dumps(actual)
    with pytest.raises(ValueError):
        module.inventory([dict(rows[0], audio_id="other")])


def test_matrix_catches_a_curve_artificially_reusing_quality_ids():
    folder = SCRIPT.parents[1] / "docs/audits/omni"
    records = [json.loads(s) for s in (folder / "full.jsonl").read_text().splitlines()]
    sorted_first = list({r["audio_id"]: r for r in records}.values())
    for bad in [
        records[:2],
        sorted_first[:-1],
        [dict(sorted_first[0], prompt_sha256="changed"), *sorted_first[1:]],
    ]:
        with pytest.raises(ValueError):
            audio_matrix.verify_curve(bad, records, expected_count=2)
    audio_matrix.verify_curve(sorted_first, records, expected_count=2)


def test_protocol_and_closed_launch_set_checked_before_replay(tmp_path):
    protocol = dict(
        dataset="race",
        levels=[1, 2, 4, 8, 16],
        runs=audio_matrix.plan(),
        quality_concurrency=16,
        native_concurrency=1,
        cache="on, flushed between runs",
        records=[2, 16, 50],
        cpu_offload_gb=30,
        samples={f"{k:064x}": 80_000 for k in range(18)},
    )
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    with pytest.raises(ValueError, match="incomplete"):
        audio_matrix.assess(tmp_path)
    for name in audio_matrix.plan():
        (tmp_path / (name["name"] + ".json.gz")).touch()
    for change in (
        dict(levels=[1]),
        dict(runs=protocol["runs"][:-1]),
        dict(quality_concurrency=8),
        dict(cache="off"),
        dict(samples={"a": -1}),
        dict(native_concurrency=4),
    ):
        (tmp_path / "protocol.json").write_text(json.dumps(dict(protocol, **change)))
        with pytest.raises(ValueError, match="protocol"):
            audio_matrix.assess(tmp_path)


def test_matrix_loader_uses_first_control_for_noise_and_never_relaxes_id_pairing(tmp_path):
    import gzip

    label = "native"
    records = [
        json.loads(s)
        for s in (SCRIPT.parents[1] / "docs/audits/omni/native.jsonl").read_text().splitlines()
    ]
    launch = dict(name=label, ready_s=101.2, device=[], cohorts={"warmup": records, "c1": records})
    path = tmp_path / (label + ".json.gz")
    for changes in (dict(name="full-1"), dict(ready_s=-1), dict(cohorts={"warmup": records})):
        path.write_bytes(gzip.compress(json.dumps(dict(launch, **changes)).encode()))
        with pytest.raises(ValueError, match="launch"):
            audio_matrix.read_launch(tmp_path, label)
    path.write_bytes(gzip.compress(json.dumps(launch).encode()))
    assert audio_matrix.read_launch(tmp_path, label) == launch


def test_partial_telemetry_marks_both_edges_without_accepting_missing_or_shared_phases():
    def event(ms, phase):
        return dict(ms=ms, phase=phase, used_mib=35000, util_pct=60, workers=1, foreign=0)

    rows = [event(500, "startup"), event(3700, "c1"), event(7200, "c1"), event(7700, "c2")]
    cohorts = ["c1", "c2"]
    with pytest.raises(ValueError):
        audio_matrix.device_log(rows, cohorts)
    _, summary = audio_matrix.device_log(rows, cohorts, allow_gaps=True)
    assert summary["max_interval_ms"] == 3500
    assert summary["startup_peak_mib"] is None
    assert summary["gaps_ms"] == {"startup": [3200], "c1": [3200, 3500]}
    for bad in (
        rows[:-1],
        [*rows, dict(rows[-1], foreign=1)],
        rows[::-1],
        [*rows, event(8000, "typo")],
    ):
        with pytest.raises(ValueError):
            audio_matrix.device_log(bad, cohorts, allow_gaps=True)


def test_measured_qa_keeps_repeat_cache_evidence_and_suppresses_gapped_peaks():
    from pulsespec import audio_bench

    folder = SCRIPT.parents[1] / "docs/audits/omni"
    rows = list(audio_bench.read_run(folder / "full.jsonl").values())
    control = audio_bench.read_run(folder / "native.jsonl")
    samples = [dict(used_mib=42000, workers=1, foreign=0, util_pct=50)]
    args = dict(level=1, method="full", ratio=None)
    measured = audio_matrix.measurement(rows, control, samples, **args)
    assert measured["timing_status"] == "sampled"
    assert measured["phases"]["first"]["requests"] == 2
    follow = [r for r in rows if r["phase"] == "followup"]
    assert measured["phases"]["followup"]["cached"] == sum(r["cached_tokens"] for r in follow)
    gapped = audio_matrix.measurement(rows, control, samples, partial=True, **args)
    assert gapped["timing_status"] == "client_only" and gapped["device_peak_mib"] is None
    assert gapped["ttft_ms"] == measured["ttft_ms"] and gapped["correct"] == measured["correct"]
    with pytest.raises(ValueError):
        audio_matrix.measurement(rows, control, [dict(samples[0], foreign=1)], partial=True, **args)
    with pytest.raises(ValueError):
        audio_matrix.measurement(
            [dict(r, phase="first") for r in rows],
            {k: dict(v, phase="first") for k, v in control.items()},
            samples,
            **args,
        )
