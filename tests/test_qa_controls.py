"""Portable integrity checks for paired first-token runs."""

from copy import deepcopy

import pytest

from pulsespec.audio_evidence import BF16_KV_BYTES, CHECKPOINT, check_qa, combine_runs, totals


def pair():
    trace = {
        "model": CHECKPOINT,
        "prior_sha256": "prior",
        "clips": [{"audio_id": "clip-1", "source_tokens": 13}],
    }
    full = dict(
        audio_tokens=13,
        predicted="B",
        correct=True,
        choice_logits=[-2.0, 0.9, 0.8, 0.1],
        raw_token=33,
        raw_matches_choice=True,
    )
    text = {**full, "audio_tokens": 0, "raw_token": 100, "raw_matches_choice": False}
    reduced = dict(
        audio_tokens=7,
        predicted="A",
        correct=False,
        choice_logits=[0.6, 0.5, 0.2, 0.0],
        raw_token=32,
        raw_matches_choice=True,
    )
    qa = dict(
        model=CHECKPOINT,
        prior_sha256="prior",
        layers=48,
        evaluation="first-token choice rankings",
        questions=[
            dict(
                id="q",
                audio_id="clip-1",
                audio_sha256="clip-1",
                prompt_sha256="x",
                reference="B",
                arms=dict(full=full, text_only=text, uniform_50=reduced),
            )
        ],
    )
    return trace, qa


def test_budget_sweeps_only_join_same_questions_and_control_tensors():
    trace, first = pair()
    more = deepcopy(first)
    arms = more["questions"][0]["arms"]
    arms["merge_25"] = dict(arms.pop("uniform_50"), audio_tokens=4)
    joined = combine_runs([first, more])
    assert "merge_25" not in first["questions"][0]["arms"]
    report = totals(check_qa(trace, joined))
    assert report["merge_25"] == dict(correct=0, lost=1, gained=0, changed=1)
    assert report["uniform_50"] == report["merge_25"]
    assert report["full"] == dict(correct=1, lost=0, gained=0, changed=0)
    assert BF16_KV_BYTES == 96 * 1024
    arms["full"]["choice_logits"][2] -= 0.01
    with pytest.raises(ValueError, match="changed"):
        combine_runs([first, more])


@pytest.mark.parametrize(
    "changes",
    [
        dict(audio_tokens=6),
        dict(correct=True),
        dict(predicted="C"),
        dict(raw_token=33),
        dict(choice_logits=[0.0, 0.2, 0.3, float("nan")]),
    ],
)
def test_bad_row_rejected(changes):
    trace, qa = pair()
    qa["questions"][0]["arms"]["uniform_50"].update(changes)
    with pytest.raises(ValueError):
        check_qa(trace, qa)
