"""A deterministic two-slot state probe. Optional model code lives in slot_model."""

import json
from pathlib import Path

from .lut import completions

ALPHABET = "SPXWYVRTabcd01E_"
WRITES = {"X": (0, "a"), "W": (0, "b"), "Y": (1, "c"), "V": (1, "d")}
LURES = ("SPXVWWVS", "SPXYWWVS", "SPWWVS", "SPXVW" * 6 + "WVS")
CONTINUATION = "PXYRaTcE"
# Counts include the known first input. A correction starts a new block.
# Each group starts with a fresh prefill. The slot read after a block is
# diagnostic only: it must never advance the live cache.
PROGRAM = (
    (LURES[0], (("partial", "PXVW", 2), ("correction", "YRaT", 4), ("eos", "cEYW", 2))),
    (LURES[1], (("rollback", "XY", 0), ("partial", "PXYW", 3), ("full", "RaTcE", 5))),
    (LURES[2], (("partial", "PWV", 1), ("correction", "XY", 2))),
    (LURES[3], (("partial", "PXVW", 2), ("flush", "YR", 2), ("full", "aTcE", 4))),
    ("S", (("rollback", "XY", 0), ("full", "PXYR", 4))),
)


def ids(text):
    return [ALPHABET.index(c) for c in text]


def _write(slots, text):
    for token in text:
        if token in WRITES:
            slot, value = WRITES[token]
            slots[slot] = value


def fixture():
    steps = []
    for group, (prefill, rounds) in enumerate(PROGRAM):
        committed = prefill
        for index, (kind, block, n) in enumerate(rounds):
            committed += block[:n]
            slots = list("01")
            _write(slots, committed)
            steps.append(
                dict(
                    id=f"{group}.{index}",
                    prefill=prefill if not index else None,
                    kind=kind,
                    block=block,
                    accepted_inputs=n,
                    expected="".join(slots),
                )
            )
    return dict(
        format="pulsespec.slot-table.v1",
        alphabet=ALPHABET,
        writes=WRITES,
        reads="RT",
        empty="01",
        steps=steps,
        lures=LURES,
        continuation=CONTINUATION,
    )


def _simulate(steps, fault):
    """Snapshot a speculative branch and commit from its per-input history."""
    for step in steps:
        if step["prefill"] is not None:
            slots = list("01")
            _write(slots, step["prefill"])
            checkpoint = slots.copy()
            journal = ""
        history = [slots]
        for c in step["block"]:
            branch = history[-1].copy()
            _write(branch, c)
            history.append(branch)
        n = step["accepted_inputs"]
        if step["kind"] == "partial":
            if fault == "drop-last":
                n -= 1
            if fault == "leak-tail":
                n = len(history) - 1
        slots = history[n]
        journal += step["block"][:n]
        if step["kind"] == "flush":
            if fault != "stale-flush":
                _write(checkpoint, journal)
            slots, journal = checkpoint.copy(), ""
        yield step["id"], "".join(slots)


def _read(path):
    observations = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("expected an observation with a string id")
        slots = row.get("slots")
        if (
            row["id"] in observations
            or not isinstance(slots, str)
            or len(slots) != 2
            or slots[0] not in "0ab"
            or slots[1] not in "1cd"
        ):
            raise ValueError("duplicate observation or invalid slot categories")
        observations[row["id"]] = slots
    return observations


def _live(args):
    differences = []
    for i, prompt in enumerate(LURES):
        (choice,) = completions(
            args.base_url,
            args.model,
            1,
            1,
            iter([17 + i]),
            key="PULSESPEC_SSM_API_KEY",
            temperature=0.0,
            prompt=ids(prompt),
            max_tokens=len(CONTINUATION),
        )
        text = choice.get("text")
        if (
            choice.get("finish_reason") != "length"
            or not isinstance(text, str)
            or len(text) != len(CONTINUATION)
            or any(t not in ALPHABET for t in text)
        ):
            raise ValueError("expected a complete slot-table response from the exported model")
        for j, (reference, observed) in enumerate(zip(CONTINUATION, text, strict=True)):
            if observed != reference:
                differences.append(
                    dict(prompt=prompt, index=j, reference=reference, observed=observed)
                )
                break
    return _result(
        len(LURES),
        differences,
        source="http",
        model=args.model,
        speculation="partial acceptance not attested by HTTP",
    )


def _result(checks, differences, **meta):
    return dict(
        ground_truth_type="synthetic_program",
        verdict="DEFECT_CONFIRMED" if differences else "MATCHES_CORRECT",
        checks=checks,
        matched=checks - len(differences),
        differences=differences,
        **meta,
    )


def add_parser(subs):
    parser = subs.add_parser("audit-ssm", help="test partial commits with a two-slot GDN probe")
    parser.add_argument(
        "--conditional",
        action="store_true",
        help="wrap the exported text probe for conditional SGLang model loading",
    )
    parser.add_argument("--backend", choices=("python", "hf"), default="python")
    parser.add_argument("--export", type=Path, help="write the portable program to a new JSON file")
    parser.add_argument(
        "--export-model", type=Path, help="save a tested Qwen3.5 fixture (needs [lut])"
    )
    parser.add_argument(
        "--observations", type=Path, help="engine slot observations, one JSONL per step"
    )
    parser.add_argument("--fault", choices=("drop-last", "leak-tail", "stale-flush"))
    parser.add_argument("--base-url", help="OpenAI-compatible /v1 serving the exported fixture")
    parser.add_argument("--model")


def run(args):
    if args.conditional and not args.export_model:
        raise ValueError("--conditional requires --export-model")
    hf = args.backend == "hf" or args.export_model
    if (
        bool(args.base_url) != bool(args.model)
        or sum(map(bool, (hf, args.fault, args.observations, args.base_url))) > 1
    ):
        raise ValueError("choose a single backend, observations file, fault or endpoint and model")
    data = fixture()
    if args.export:
        with args.export.open("x", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
    if args.base_url:
        return _live(args)
    steps = data["steps"]
    meta = {}
    if args.observations:
        source = "observations"
        observed = _read(args.observations)
    elif hf:
        from . import slot_model

        source = "transformers"
        observed, meta = slot_model.verify(steps, args.export_model, conditional=args.conditional)
    else:
        source = "negative-control" if args.fault else "simulation"
        observed = dict(_simulate(steps, args.fault))
    if observed.keys() != {s["id"] for s in steps}:
        raise ValueError("missing or extra slot observations")
    differences = []
    for step in steps:
        actual = observed[step["id"]]
        for i, (x, y) in enumerate(zip(step["expected"], actual, strict=True)):
            if x != y:
                differences.append(
                    dict(id=step["id"], kind=step["kind"], slot=i, reference=x, observed=y)
                )
                break
    return _result(len(steps), differences, source=source, **meta)


def vllm_delta(before, after):
    """Conservative lower bound for rounds accepting exactly one of two proposed tokens."""
    rounds, proposed, accepted = (
        after[key] - before[key] for key in ("rounds", "proposed", "accepted")
    )
    first, second = (
        end - start
        for start, end in zip(before["per_position"], after["per_position"], strict=True)
    )
    if (
        any(type(n) is not int for n in (rounds, proposed, accepted, first, second))
        or not 0 <= second <= first <= rounds <= proposed <= 2 * rounds
        or second > proposed - rounds
        or first + second != accepted
    ):
        raise ValueError("inconsistent vLLM proposal counters")
    # At most 2*rounds-proposed rounds had just one proposal. An acceptance
    # at slot 0 in any such round may be a full acceptance, not a partial.
    partial = max(0, first - second - (2 * rounds - proposed))
    return dict(
        rounds=rounds,
        proposed=proposed,
        accepted=accepted,
        per_position=[first, second],
        partial_min=partial,
    )
