"""Portable checks for the Qwen3-Omni CPU choice probe and KV estimate."""

from __future__ import annotations

import math
import string
from collections import Counter

from .audio_budget import METHODS, RATIOS, SERVING_METHODS, keep_count

CHECKPOINT = "Qwen3-Omni-30B-A3B-Instruct"
# Text decoder only. No replication, padding, allocator overhead or shared prefixes.
BF16_KV_BYTES = 48 * 2 * 4 * 128 * 2


def combine_runs(runs):
    """Allow separate budget sweeps only when prompts and repeated controls agree."""
    first, *rest = runs
    header = {k: v for k, v in first.items() if k != "questions"}
    merged = [{**row, "arms": dict(row["arms"])} for row in first["questions"]]
    for other in rest:
        if header != {k: v for k, v in other.items() if k != "questions"}:
            raise ValueError("unpaired model, stack or input manifest")
        for row, update in zip(merged, other["questions"], strict=True):
            fields = ("id", "audio_id", "reference", "prompt_sha256", "audio_sha256")
            if any(row[k] != update[k] for k in fields):
                raise ValueError("unpaired question or recording")
            if not {"full", "text_only"}.issubset(update["arms"]) or not {
                "full",
                "text_only",
            }.issubset(row["arms"]):
                raise ValueError("repeat the full and text-only controls on each sweep")
            for name, result in update["arms"].items():
                if row["arms"].setdefault(name, result) != result:
                    raise ValueError(f"{name} control changed across runs")
    return {**header, "questions": merged}


def check_qa(trace, qa):
    """Match the two runs by recording, model and prior. Return safe fields for HTML."""
    if (
        qa["model"] != CHECKPOINT
        or trace["model"] != CHECKPOINT
        or qa["layers"] != 48
        or qa["evaluation"] != "first-token choice rankings"
        or not qa["prior_sha256"]
        or qa["prior_sha256"] != trace["prior_sha256"]
    ):
        raise ValueError("incompatible model, score or prior")
    methods = METHODS
    if "transition_layer_index" in qa:
        if qa["transition_layer_index"] != 15:
            raise ValueError("unexpected TETRIS layer for the 32-layer audio encoder")
        methods = SERVING_METHODS
    sizes = {c["audio_id"]: c["source_tokens"] for c in trace["clips"]}
    output = {key: [] for key in sizes}
    seen = set()
    cohort = None
    for q in qa["questions"]:
        key, audio, ref = q["id"], q["audio_id"], q["reference"]
        if (
            not isinstance(key, str)
            or not key
            or key in seen
            or audio not in sizes
            or q["audio_sha256"] != audio
        ):
            raise ValueError("unmatched or duplicate question")
        seen.add(key)
        allowed = {"full": sizes[audio], "text_only": 0, "single_question": sizes[audio]}
        allowed.update(
            {
                f"{method}_{int(ratio * 100)}": keep_count(sizes[audio], ratio)
                for ratio in RATIOS
                if ratio < 1
                for method in methods
            }
        )
        arms = q["arms"]
        actual = set(arms) - {"single_question"}
        if cohort is None:
            cohort = actual
        if actual != cohort or not {"full", "text_only"} <= actual:
            raise ValueError("incomplete set of controls")
        predictions = {}
        for tag, arm in arms.items():
            n = arm["audio_tokens"]
            if tag == "wrong_audio":
                if not any(k != audio and count == n for k, count in sizes.items()):
                    raise ValueError("inconsistent swapped recording")
            elif tag not in allowed or allowed[tag] != n:
                raise ValueError("invalid arm length")
            scores = arm["choice_logits"]
            if not (2 <= len(scores) == len(arms["full"]["choice_logits"]) <= 26) or not all(
                type(x) in (float, int) and math.isfinite(x) for x in scores
            ):
                raise ValueError("invalid option scores")
            labels = list(string.ascii_uppercase[: len(scores)])
            choice = labels[scores.index(max(scores))]
            if (
                ref not in labels
                or choice != arm["predicted"]
                or arm["correct"] is not (ref == choice)
            ):
                raise ValueError("choice or correctness disagrees with logits")
            # In this pinned tokenizer A..Z map to 32..57.
            matched = arm["raw_token"] == labels.index(choice) + 32
            if (
                type(arm["raw_token"]) is not int
                or not 0 <= arm["raw_token"] < 152064
                or matched is not arm["raw_matches_choice"]
            ):
                raise ValueError("invalid first-token control")
            predictions[tag] = choice
        if predictions.get("single_question", predictions["full"]) != predictions["full"]:
            raise ValueError("shared and individual first-choice outcomes disagree")
        output[audio].append(dict(id=key, reference=ref, answers=predictions))
    if not output or not all(output.values()):
        raise ValueError("missing recording")
    return output


def totals(checked):
    """Count correct, lost and gained choices without cancellation across questions."""
    rows = [q for questions in checked.values() for q in questions]
    tags = sorted(set(rows[0]["answers"]) - {"single_question"})
    result = {}
    for tag in tags:
        changes = Counter()
        for row in rows:
            ref, answers = row["reference"], row["answers"]
            baseline, correct = answers["full"] == ref, answers[tag] == ref
            changes.update(
                dict(
                    correct=int(correct),
                    lost=int(baseline and not correct),
                    gained=int(correct and not baseline),
                    changed=int(answers["full"] != answers[tag]),
                )
            )
        result[tag] = dict(changes)
    return result
