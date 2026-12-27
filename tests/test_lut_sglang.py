"""Preserve speculative coverage counts, including requests without a match."""

from pathlib import Path

import pytest


def test_sglang_count_and_coverage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from bench_lut_sglang import summarize

    data = [
        dict(
            output_ids=[0, 1], meta_info=dict(finish_reason={"type": "length"}, completion_tokens=2)
        ),
        dict(
            output_ids=[3, 3],
            meta_info=dict(
                finish_reason={"type": "length"},
                completion_tokens=2,
                spec_verify_ct=1,
                spec_num_correct_drafts=1,
                spec_num_proposed_drafts=2,
            ),
        ),
    ]
    record = summarize(data, "ngram", 2, 17)
    assert record["samples"] == 2 and record["counts"][1] == record["counts"][15] == 1
    assert record["metrics"] == dict(verified_requests=1, verifications=1, accepted=1, proposed=2)
    for mode, rows in [
        ("ngram", data[:1]),
        ("ar", data),
        ("ar", [dict(data[0], output_ids=[1])]),
        ("ngram", [dict(data[1], meta_info=dict(data[1]["meta_info"], spec_verify_ct=0))]),
    ]:
        with pytest.raises(ValueError):
            summarize(rows, mode, len(rows), 17)


def test_sglang_slot_results(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from bench_ssm_sglang import assess

    from pulsespec.audit_ssm import CONTINUATION, LURES, ids

    rows = [
        dict(
            output_ids=ids(CONTINUATION),
            meta_info=dict(
                finish_reason={"type": "length"},
                completion_tokens=8,
                spec_verify_ct=5,
                spec_num_correct_drafts=2,
                spec_num_proposed_drafts=10,
            ),
        )
        for _ in LURES
    ]
    assert assess(rows, "ngram")["verdict"] == "MATCHES_CORRECT"
    rows[0]["output_ids"][4] += 1
    bad = assess(rows, "ngram")
    assert bad["verdict"] == "DEFECT_CONFIRMED" and bad["traces"][0]["first_wrong"] == 4
    with pytest.raises(ValueError):
        assess(rows[:1], "ngram")
    with pytest.raises(ValueError):
        assess(rows, "ar")
