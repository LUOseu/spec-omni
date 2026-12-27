"""Fit a constrained three-action audio policy using all observed QA outcomes."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from pulsespec.audio_budget import (
    BANDIT_FORMAT,
    FEATURES,
    METHODS,
    BanditPolicy,
    BudgetPolicy,
    keep_count,
)

if __package__:
    from . import train_budget as sl
else:
    import train_budget as sl


def token_counts(x, lengths):
    """Match paired()'s sorted question order. Tagged lengths take precedence."""
    raw = [lengths[q] for q in sorted(lengths)] if lengths else [None] * len(x)
    counts = []
    for traced, log_frames in zip(raw, x[:, 0].tolist(), strict=True):
        if traced is None:
            # The extractor stores log(T). Reject ambiguity at FP32 precision.
            if not 0 <= log_frames <= math.log(1_000_000):
                raise ValueError("invalid log frame count, provide a source_tokens trace")
            estimate = math.exp(log_frames)
            frames = round(estimate)
            if abs(estimate - frames) > 1e-6 * frames or frames >= 500_000:
                raise ValueError("ambiguous frame count, provide a source_tokens trace")
            traced = frames // 100 * 13 + (frames % 100 + 7) // 8
        counts.append([keep_count(traced, r) for r in sl.BUDGETS])
    return torch.tensor(counts, dtype=torch.int64)


def objective(logits, costs, lost, dual, max_loss, entropy_bonus):
    """Minimize the exact categorical expectation of the negative regularized return."""
    logp = logits.log_softmax(dim=1)
    p = logp.exp()
    cost = (p * costs).sum(1).mean()
    regression = (p * lost).sum(1).mean()
    entropy = -(p * logp).sum(1).mean()
    loss = cost + dual * (regression - max_loss) - entropy_bonus * entropy
    return loss, cost, regression, entropy


def reinforce(logits, costs, lost, dual, entropy_bonus, actions=None):
    """Score-function gradient with a detached per-context baseline."""
    dist = torch.distributions.Categorical(logits=logits)
    if actions is None:
        actions = dist.sample()
    rewards = -costs - dual * lost
    with torch.no_grad():
        baseline = (dist.probs * rewards).sum(1)
        advantage = rewards.gather(1, actions[:, None]).squeeze(1) - baseline
    loss = -(dist.log_prob(actions) * advantage + entropy_bonus * dist.entropy()).mean()
    return loss, lost.gather(1, actions[:, None]).mean()


def fit_actor(x, counts, lost, method, epochs, max_loss, dual_lr, entropy_bonus, estimator):
    center = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-5)
    z = (x - center) / scale
    costs = counts.float() / counts[:, -1].float().mean()
    policy = {
        "format": BANDIT_FORMAT,
        "method": method,
        "features": list(FEATURES),
        "ratios": list(sl.BUDGETS),
        "threshold": 0.0,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "w1": [],
        "b1": [],
        "w2": [],
        "b2": [],
    }
    history = []
    for seed in sl.SEEDS:
        torch.manual_seed(seed)
        actor = nn.Sequential(nn.Linear(x.size(1), 16), nn.Tanh(), nn.Linear(16, 3))
        optimizer = torch.optim.AdamW(actor.parameters(), lr=0.01)
        dual = 1.0
        for step in range(epochs + 1):
            logits = actor(z)
            loss, cost, regression, entropy = objective(
                logits, costs, lost, dual, max_loss, entropy_bonus
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite bandit objective")
            if step in (0, epochs) or step % 10 == 0:
                history.append(
                    dict(
                        seed=seed,
                        step=step,
                        dual=dual,
                        expected_keep_ratio=cost.item(),
                        expected_regression=regression.item(),
                        entropy_nats=entropy.item(),
                        constraint_met=regression.item() <= max_loss,
                    )
                )
            if step < epochs:
                if estimator == "reinforce":
                    loss, regression = reinforce(logits, costs, lost, dual, entropy_bonus)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                dual = max(0.0, dual + dual_lr * (regression.item() - max_loss))
        for field, value in zip(("w1", "b1", "w2", "b2"), actor.parameters(), strict=True):
            policy[field].append(value.tolist())
    return policy, history


def confidence_threshold(probabilities, answers, counts, max_loss):
    """Admit high-confidence greedy actions first, preserving tied groups."""
    events = []
    for row, labels, tokens in zip(probabilities, answers, counts, strict=True):
        confidence = max(row)
        action = row.index(confidence)
        saved = tokens[-1] - tokens[action]
        regression = int(labels[-1] and not labels[action])
        events.append((confidence, saved, regression))
    events.sort(reverse=True)
    threshold, saved, regressions = 1.01, 0, 0
    best_savings = 0
    for i, (confidence, gain, error) in enumerate(events):
        saved += gain
        regressions += error
        if i + 1 < len(events) and events[i + 1][0] == confidence:
            continue
        if regressions / len(events) > max_loss:
            break
        if saved > best_savings:
            # A midpoint leaves headroom for small differences on another CPU.
            lower = events[i + 1][0] if i + 1 < len(events) else 0.0
            threshold = (confidence + lower) / 2
            best_savings = saved
    return threshold


def evaluate(ratios, answers, counts, max_loss):
    result = sl.metrics(ratios, answers)
    kept = sum(c[sl.BUDGETS.index(r)] for c, r in zip(counts, ratios, strict=True))
    source = sum(c[-1] for c in counts)
    return {
        **result,
        "source_tokens": source,
        "kept_tokens": kept,
        "actual_keep_ratio": kept / source,
        "constraint_met": result["lost_correct_fraction"] <= max_loss,
    }


def train(
    paths, method, epochs=80, max_loss=0.02, dual_lr=1.0, entropy_bonus=0.02, estimator="exact"
):
    if estimator not in ("exact", "reinforce"):
        raise ValueError("estimator must be exact or reinforce")
    if (
        epochs < 1
        or not 0 <= max_loss <= 1
        or not 0 < dual_lr < math.inf
        or not 0 <= entropy_bonus < math.inf
    ):
        raise ValueError("invalid epochs, regression bound, dual rate or entropy bonus")
    lengths = {}
    x, answers, validation, held, audio_count = sl.paired(paths, method, source_tokens=lengths)
    counts = token_counts(x, lengths)
    lost = (answers[:, -1:] & ~answers).float()
    fit = ~validation
    policy, history = fit_actor(
        x[fit], counts[fit], lost[fit], method, epochs, max_loss, dual_lr, entropy_bonus, estimator
    )
    observed = answers[validation].tolist()
    inputs = x[validation].tolist()
    costs = counts[validation].tolist()

    def compare(ratios):
        return evaluate(ratios, observed, costs, max_loss)

    controls = {f"fixed_{r}": compare([r] * len(inputs)) for r in sl.BUDGETS}
    # Fit the exact supervised reference using the same split and epoch budget.
    supervised = sl.fit(x[fit], lost[fit, :2], epochs, method, length_only=False)
    predictor = BudgetPolicy(supervised)
    risks = [predictor.risks(row) for row in inputs]
    threshold = sl.calibrate(risks, observed, max_loss)["threshold"]
    controls["supervised"] = {
        "threshold": threshold,
        **compare([sl.choose_ratio(row, threshold) for row in risks]),
    }
    actor = BanditPolicy(policy)
    raw = [actor(row) for row in inputs]
    probabilities = [actor.probabilities(row) for row in inputs]
    policy["threshold"] = confidence_threshold(probabilities, observed, costs, max_loss)
    actor = BanditPolicy(policy)
    selected = [actor(row) for row in inputs]
    result = compare(selected)
    if not result["constraint_met"]:
        raise ValueError("deployment policy violates the calibration constraint")
    best = min(
        (k for k in controls if controls[k]["constraint_met"]),
        key=lambda k: controls[k]["kept_tokens"],
    )
    report = {
        "torch": torch.__version__,
        "seeds": sl.SEEDS,
        "method": method,
        "estimator": estimator,
        "epochs": epochs,
        "max_loss": max_loss,
        "dual_lr": dual_lr,
        "entropy_bonus": entropy_bonus,
        "questions": len(x),
        "recordings": audio_count,
        "source_tokens_from_trace": sum(v is not None for v in lengths.values()),
        "calibration_questions": len(observed),
        "calibration_audio_ids": sorted(held),
        "training": history,
        "controls": controls,
        "uncalibrated": compare(raw),
        "bandit": {
            **result,
            "threshold": policy["threshold"],
            "overrides_to_full": sum(a != b for a, b in zip(raw, selected, strict=True)),
            "full_cost_only": result["kept_tokens"] == result["source_tokens"],
            "best_feasible_control": best,
            "extra_tokens_saved_vs_control": controls[best]["kept_tokens"] - result["kept_tokens"],
        },
    }
    return policy, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--estimator", choices=["exact", "reinforce"], default="exact")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--max-loss", type=float, default=0.02)
    parser.add_argument("--dual-lr", type=float, default=1.0)
    parser.add_argument("--entropy-bonus", type=float, default=0.02)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    outputs = {args.out.resolve(), args.report.resolve()}
    if len(outputs) != 2 or outputs.intersection(p.resolve() for p in args.traces):
        parser.error("use distinct input and output paths")
    torch.set_num_threads(1)
    try:
        policy, report = train(
            args.traces,
            args.method,
            args.epochs,
            args.max_loss,
            args.dual_lr,
            args.entropy_bonus,
            args.estimator,
        )
        for path, data in ((args.out, policy), (args.report, report)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["bandit"]))


if __name__ == "__main__":
    main()
