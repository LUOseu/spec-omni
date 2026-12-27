"""Complete-path probes for the exported ABCD lookup model, with synthetic controls."""

import itertools
import json
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .law import goodness, probabilities
from .lut import ALPHABET, completions, fold_counts, matrix, path_law

CONTRACTS = {
    "residual": "resampling",
    "presence": "processors",
    "repetition": "processors",
    "min-tokens": "processors",
    "stop": "processors",
    "grammar": "processors",
    "thinking": "processors",
    "vocab": "vocabulary",
    "padding": "vocabulary",
    "rng": "independence",
}
# The last two require explicit server-side extensions. The thinking adapter
# interprets D as the forced boundary at the second generation position.
PROCESSORS = {
    "presence": {"presence_penalty": 1.0},
    "repetition": {"repetition_penalty": 1.8},
    "min-tokens": {"min_tokens": 2, "stop_token_ids": [3]},
    "stop": {"stop": "C"},
    "grammar": {"structured_outputs": {"regex": "[AB][CD]"}},
    "thinking": {"thinking_token_budget": 1},
}
HTTP_DEFAULTS = ["residual", "presence", "stop", "vocab", "padding", "rng"]
TARGET, DRAFT = matrix(), matrix(True)


def settings(case):
    prompt = {"padding": [0, 1, 2, 3], "repetition": [0, 1, 0], "vocab": [2, 0, 2]}
    return dict(
        prompt=prompt.get(case, [0, 1, 2, 3, 0]),
        max_tokens=3 if case == "rng" else 2,
        temperature=2.0 if case == "rng" else 1.0,
        **PROCESSORS.get(case, {}),
    )


def _softmax(logits):
    weights = [math.exp(x) for x in logits]
    return tuple(x / math.fsum(weights) for x in weights)


@lru_cache(maxsize=256)
def _transition(case, prefix):
    """Evaluate processors only on the committed path, before normalization."""
    cfg = settings(case)
    generated = [ALPHABET.index(c) for c in prefix]
    context = cfg["prompt"] + generated
    logits = list(TARGET[context[-1]])
    if case == "presence":
        for i in set(generated):
            logits[i] -= cfg["presence_penalty"]
    if case == "repetition":
        for i in set(context):
            logits[i] *= cfg["repetition_penalty"]  # all fixture logits are <= 0
    if case == "min-tokens":
        logits[3] = -math.inf
    if case == "grammar":
        for i in (0, 1) if prefix else (2, 3):
            logits[i] = -math.inf
    if case == "thinking" and prefix:
        logits[:3] = [-math.inf] * 3
    return _softmax(x / cfg["temperature"] for x in logits)


def expected(case):
    """Enumerate stopped paths explicitly. Keep forbidden bins for support checks."""
    steps = settings(case)["max_tokens"]
    paths = ["".join(p) for p in itertools.product(ALPHABET, repeat=steps)]
    if case in ("stop", "min-tokens"):
        paths += ["", *ALPHABET]
    weights = dict.fromkeys(paths, 0.0)

    def visit(prefix, mass):
        if len(prefix) == steps:
            weights[prefix] += mass
            return
        for c, p in zip(ALPHABET, _transition(case, prefix), strict=True):
            if case == "stop" and c == "C":
                weights[prefix] += mass * p
            elif p:
                visit(prefix + c, mass * p)

    visit("", 1.0)
    return paths, list(weights.values())


def _simulate(case, rng, broken):
    """One draw via rejection sampling. Inject just one fault in each control."""
    cfg = settings(case)
    previous = cfg["prompt"][-1]
    prefix = ""
    reused = rng.random() if broken and case == "rng" else None
    for _ in range(cfg["max_tokens"]):
        if broken and case in PROCESSORS:
            p = _softmax(TARGET[previous])
        else:
            p = _transition(case, prefix)
        if broken and case == "vocab":
            p = _softmax([*TARGET[previous][:3], -math.inf])
        # A narrower draft is embedded into the target vocabulary with zero mass.
        draft = DRAFT[previous]
        q = _softmax([*draft[:3], -math.inf] if case == "vocab" else draft)
        i = rng.choices(range(4), q)[0]
        if (rng.random() if reused is None else reused) * q[i] >= p[i]:
            residual = [max(0, x - y) for x, y in zip(p, q, strict=True)]
            weights = p if broken and case == "residual" else residual
            i = rng.choices(range(4), weights)[0]
        if broken and case == "padding" and not prefix:
            i = 0
        if case == "stop" and not broken and i == 2:
            break
        prefix += ALPHABET[i]
        previous = i
    return prefix


def _observations(case, args, seeds):
    cfg = settings(case)
    for choice in completions(args.base_url, args.model, args.samples, args.batch, seeds, **cfg):
        text = choice.get("text")
        reason = choice.get("finish_reason")
        if not isinstance(text, str) or any(c not in ALPHABET for c in text):
            raise ValueError("expected ABCD fixture text")
        if reason == "length" and len(text) == cfg["max_tokens"]:
            yield text
        elif case in ("stop", "min-tokens") and reason == "stop" and len(text) < 2:
            yield text
        else:
            raise ValueError("unexpected path length or finish reason")


def _decision(case, counts, alpha, paths, target):
    test = goodness(target, counts, alpha)
    # TV = max_A (p_hat(A)-p(A)). Apply one-sided Hoeffding to all 2**k
    # subsets simultaneously. A loose bound is preferable to a fitted cutoff.
    radius = math.sqrt((len(paths) * math.log(2) - math.log(alpha)) / (2 * test["samples"]))
    verdict = {
        "NOT_REJECTED": "MATCHES_CORRECT",
        "REJECT": "DEFECT_CONFIRMED",
        "OFF_SUPPORT": "DEFECT_CONFIRMED",
        "INSUFFICIENT_COUNTS": "INCONCLUSIVE",
    }[test["verdict"]]
    return dict(
        contract=CONTRACTS[case],
        ground_truth_type="analytical_distribution",
        verdict=verdict,
        settings=settings(case),
        paths=paths,
        counts=counts,
        target=target,
        pearson=test,
        tv_lower=max(0.0, test["tv"] - radius),
    )


def decide(case, counts, alpha):
    return _decision(case, counts, alpha, *expected(case))


def _validate_table(data, case, paths, target):
    if data.get("case", case) != case or data.get("paths", paths) != paths:
        raise ValueError("input case or path ordering differs from the fixture")
    if data.get("settings", settings(case)) != settings(case):
        raise ValueError("input settings differ from the selected case")
    if "target" in data:
        given = probabilities(data["target"])
        if len(given) != len(target) or any(
            abs(x - y) > 1e-10 for x, y in zip(given, target, strict=True)
        ):
            raise ValueError("input target differs from the fixture")


def _wide_residual(data, alpha):
    paths = ["".join(pair) for pair in itertools.product("ABCDEFGH", repeat=2)]
    target = path_law(width=8)
    _validate_table(data, "residual", paths, target)
    fine = _decision("residual", data["counts"], alpha / 2, paths, target)
    folded = fold_counts(data["counts"])
    if "projected" in data:
        supplied = data["projected"]
        if (
            not isinstance(supplied, dict)
            or supplied.get("counts") != folded
            or supplied.get("samples", sum(folded)) != sum(folded)
        ):
            raise ValueError("projection differs from the measured counts")
        _validate_table(supplied, "residual", *expected("residual"))
    fine["projected"] = decide("residual", folded, alpha / 2)
    return fine


def add_parser(subs):
    parser = subs.add_parser("audit-lut", help="probe complete ABCD paths and processor contracts")
    parser.add_argument("--case", action="append", choices=CONTRACTS, help="repeat to select cases")
    parser.add_argument("--samples", type=int, default=4096, help="paths per case")
    parser.add_argument("--alpha", type=float, default=0.001, help="family-wise level")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--input", type=Path, help="one count table, defaults to residual")
    parser.add_argument("--base-url", help="OpenAI-compatible /v1 serving the exported fixture")
    parser.add_argument("--model")
    parser.add_argument("--negative-control", action="store_true", help="simulate faults locally")


def run(args):
    if (
        args.samples < 1
        or args.batch < 1
        or not 0 < args.alpha < 1
        or bool(args.base_url) != bool(args.model)
        or sum(map(bool, (args.input, args.base_url, args.negative_control))) > 1
    ):
        raise ValueError("choose simulation, --input or --base-url with --model and valid sizes")
    selected = args.case or (HTTP_DEFAULTS if args.base_url else list(CONTRACTS))
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate case")
    rng = random.Random(args.seed)
    meta = {}
    if args.input:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "counts" not in data:
            raise ValueError("provide a JSON object with counts")
        selected = args.case or [data.get("case", "residual")]
        if len(selected) != 1 or selected[0] not in list(CONTRACTS):
            raise ValueError("one known case per input file")
        case = selected[0]
        width = data.get("vocab_size", 4)
        if type(width) is not int or width not in (4, 8) or (width == 8 and case != "residual"):
            raise ValueError("the eight-token fixture supports only two-step residual counts")
        if width == 4:
            _validate_table(data, case, *expected(case))
        source = "counts"
    elif args.base_url:
        source = "http"
        meta.update(
            model=args.model, seed=args.seed, batch=args.batch, speculation="not attested by HTTP"
        )
        batches = (args.samples + args.batch - 1) // args.batch
        seeds = iter(rng.sample(range(2**31), batches * len(selected)))
    else:
        source = "negative-control" if args.negative_control else "simulation"
        meta["seed"] = args.seed
    alpha = args.alpha / len(selected)
    cases = {}
    for case in selected:
        if args.input:
            counts = data["counts"]
        else:
            paths, _ = expected(case)
            draws = (
                _observations(case, args, seeds)
                if args.base_url
                else (_simulate(case, rng, args.negative_control) for _ in range(args.samples))
            )
            observed = Counter(draws)
            counts = [observed[path] for path in paths]
        cases[case] = (
            _wide_residual(data, alpha)
            if args.input and width == 8
            else decide(case, counts, alpha)
        )
        if (
            args.input
            and "samples" in data
            and (type(data["samples"]) is not int or data["samples"] != sum(counts))
        ):
            raise ValueError("input sample count differs from total observed counts")
    priority = ("MATCHES_CORRECT", "INCONCLUSIVE", "DEFECT_CONFIRMED")
    verdicts = [x["verdict"] for x in cases.values()]
    verdicts.extend(x["projected"]["verdict"] for x in cases.values() if "projected" in x)
    overall = max(verdicts, key=priority.index)
    return dict(verdict=overall, source=source, alpha=args.alpha, cases=cases, **meta)
