"""Fit an audio-only risk ensemble on paired multiple-choice inference traces."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn

from pulsespec.audio_budget import (
    FEATURES,
    METHODS,
    POLICY_FORMAT,
    BudgetPolicy,
    choose_ratio,
    validate_features,
)

BUDGETS = (0.5, 0.75, 1.0)
SEEDS = (17, 23, 42)


def records(path):
    from pulsespec.audio_bench import read_run

    with path.open(encoding="utf-8") as file:
        first = json.loads(file.readline())
        if not isinstance(first, dict):
            raise ValueError(f"{path}: expected a JSONL object")
        if "run_size" in first or "run_id" in first:
            # The server benchmark carries enough information to recheck the labels.
            try:
                yield from read_run(path).values()
            except (TypeError, KeyError) as exc:
                raise ValueError(f"{path}: invalid benchmark run: {exc}") from exc
        else:
            yield first
            for line in file:
                row = json.loads(line)
                if not isinstance(row, dict) or "run_id" in row or "run_size" in row:
                    raise ValueError(f"{path}: expected consistent training records")
                yield row


def paired(paths, method, *, source_tokens=None):
    """Make one training example per question. Never silently drop failed arms."""
    features, scores, clips, identities = {}, {}, {}, {}
    for path in paths:
        for line_num, row in enumerate(records(path), 1):
            try:
                audio, q, ratio = row["audio_id"], row["id"], row["ratio"]
                if not all(isinstance(s, str) and s.strip() for s in (audio, q)):
                    raise ValueError("empty audio_id or id")
                if type(ratio) not in (int, float) or ratio not in BUDGETS:
                    raise ValueError("expected nominal ratio 0.5, 0.75 or 1.0")
                allowed = (method, "full") if ratio == 1 else (method,)
                if row.get("method", method) not in allowed:
                    raise ValueError("mixed selectors")
                if row.get("error") or type(row["correct"]) is not bool:
                    raise ValueError("expected a scored multiple-choice answer")
                identity = tuple(
                    row.get(field)
                    for field in (
                        "audio_sha256",
                        "prompt_sha256",
                        "answer",
                        "task",
                        "model",
                        "temperature",
                        "max_tokens",
                        "concurrency",
                        "order",
                    )
                )
                if identities.setdefault(q, identity) != identity:
                    raise ValueError("unpaired input, label or inference settings")
                if source_tokens is not None:
                    n = row.get("trace", {}).get("source_tokens")
                    if n is not None and (type(n) is not int or n <= 0):
                        raise ValueError("invalid source token count")
                    if source_tokens.setdefault(q, n) != n:
                        raise ValueError("unpaired source token count")
                values = validate_features(row["features"])
                if features.setdefault(audio, values) != values:
                    raise ValueError("features changed for the same recording")
                if clips.setdefault(q, audio) != audio:
                    raise ValueError("question id changed recording")
                arms = scores.setdefault(q, {})
                if ratio in arms:
                    raise ValueError("duplicate question and ratio")
                arms[ratio] = row["correct"]
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_num}: {exc}") from exc
    if not scores or not all(len(arms) == 3 for arms in scores.values()):
        raise ValueError("expected complete 50/75/100% pairs for every question")
    if len(features) < 5:
        raise ValueError("need at least five distinct recordings for a grouped split")
    # Stable 80/20 split. All questions from a recording stay on the same side.
    order = sorted(features, key=lambda a: hashlib.sha256(a.encode()).digest())
    held = set(order[: math.ceil(len(order) / 5)])
    ids = sorted(scores)
    x = torch.tensor([features[clips[q]] for q in ids], dtype=torch.float32)
    answers = torch.tensor([[scores[q][r] for r in BUDGETS] for q in ids])
    validation = torch.tensor([clips[q] in held for q in ids])
    return x, answers, validation, held, len(features)


def fit(x, y, epochs, method, *, length_only):
    if length_only:
        x = x.clone()
        x[:, 1:] = 0
    center = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-5)
    z = (x - center) / scale
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(z.size(1), 16), nn.Tanh(), nn.Linear(16, 2))
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(net(z), y)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
        nets.append(net.eval())
    policy = {
        "format": POLICY_FORMAT,
        "method": method,
        "features": list(FEATURES),
        "ratios": list(BUDGETS[:2]),
        "threshold": -1.0,
        "center": center.tolist(),
        "scale": scale.tolist(),
    }
    for name, param in zip(
        ("w1", "b1", "w2", "b2"), zip(*(n.parameters() for n in nets), strict=True), strict=True
    ):
        tensor = torch.stack(param)
        if length_only and name == "w1":
            tensor[:, :, 1:] = 0
        policy[name] = tensor.tolist()
    return policy


def metrics(ratios, answers):
    n = len(answers)
    indices = [BUDGETS.index(r) for r in ratios]
    chosen = [arms[i] for i, arms in zip(indices, answers, strict=True)]
    lost = sum(arms[2] and not ok for arms, ok in zip(answers, chosen, strict=True))
    return {
        "accuracy": sum(chosen) / n,
        "lost_correct_fraction": lost / n,
        "mean_nominal_ratio": sum(ratios) / n,
        "counts": {str(r): ratios.count(r) for r in BUDGETS},
    }


def calibrate(risks, answers, max_loss):
    """Sweep all breakpoints in O(Q log Q), even for nonmonotone loss rates."""
    events = sorted((risk, i, j) for i, pair in enumerate(risks) for j, risk in enumerate(pair))
    selected = [2] * len(answers)
    cost, lost = 4 * len(answers), 0  # cost is measured in quarter budgets
    best = cost, lost, -1.0
    for pos, (score, i, j) in enumerate(events):
        old = selected[i]
        if j < old:
            selected[i] = j
            cost -= old - j
            if answers[i][2]:
                lost += int(answers[i][old]) - int(answers[i][j])
        next_score = events[pos + 1][0] if pos + 1 < len(events) else 1.0
        if pos + 1 < len(events) and next_score == score:
            continue
        if lost <= max_loss * len(answers):
            best = min(best, (cost, lost, (score + next_score) / 2))
    threshold = best[2]
    ratios = [choose_ratio(pair, threshold) for pair in risks]
    return {"threshold": threshold, **metrics(ratios, answers)}


def train(paths, method, epochs, max_loss):
    x, answers, validation, held, audio_count = paired(paths, method)
    # A regression means a correct full answer turns wrong. Gains on other
    # questions cannot cancel losses on those examples.
    y = (answers[:, 2:] & ~answers[:, :2]).float()
    observed = answers[validation].tolist()
    report = {
        "torch": torch.__version__,
        "seeds": SEEDS,
        "method": method,
        "epochs": epochs,
        "max_loss": max_loss,
        "questions": len(x),
        "recordings": audio_count,
        "calibration_questions": len(observed),
        "calibration_audio_ids": sorted(held),
        "fixed": {str(r): metrics([r] * len(observed), observed) for r in BUDGETS},
    }
    policies = {}
    for key in ("length_only", "adaptive"):
        policy = fit(
            x[~validation], y[~validation], epochs, method, length_only=key == "length_only"
        )
        predict = BudgetPolicy(policy)
        risks = [predict.risks(values) for values in x[validation].tolist()]
        report[key] = calibrate(risks, observed, max_loss)
        policy["threshold"] = report[key]["threshold"]
        policies[key] = policy
    return policies, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--max-loss", type=float, default=0.02)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--length-out", type=Path, help="save the duration-only control for deployment"
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.max_loss <= 1:
        parser.error("epochs must be positive and --max-loss in [0,1]")
    dest = [args.out, args.report] + ([args.length_out] if args.length_out else [])
    outputs = {p.resolve() for p in dest}
    if len(outputs) != len(dest) or outputs.intersection(p.resolve() for p in args.traces):
        parser.error("use distinct input and output paths")
    torch.set_num_threads(1)
    try:
        policies, report = train(args.traces, args.method, args.epochs, args.max_loss)
    except ValueError as exc:
        parser.error(str(exc))
    records = [policies["adaptive"], report] + (
        [policies["length_only"]] if args.length_out else []
    )
    for path, data in zip(dest, records, strict=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["adaptive"]))


if __name__ == "__main__":
    main()
