"""Measure eight known path laws with actual Transformers AR and assisted generation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import transformers

from pulsespec.audit_lut import decide, expected, settings
from pulsespec.lut import ALPHABET, build

CASES = ("residual", "presence", "repetition", "min-tokens", "stop", "grammar", "thinking", "rng")
SEEDS = (17, 41, 97)
ALPHA = 0.001 / (2 * len(CASES) * len(SEEDS))


def path(case, ids):
    if not ids or any(type(i) is not int or not 0 <= i < len(ALPHABET) for i in ids):
        raise ValueError("invalid lookup IDs")
    stop = {"stop": 2, "min-tokens": 3}.get(case)
    if stop in ids[:-1] or len(ids) > settings(case)["max_tokens"]:
        raise ValueError("continued past stop or cap")
    if stop == ids[-1]:
        ids = ids[:-1]
    elif len(ids) != settings(case)["max_tokens"]:
        raise ValueError("incomplete generation")
    return "".join(ALPHABET[i] for i in ids)


def options(case, cfg):
    n = len(cfg["prompt"])
    if case == "stop":
        return dict(eos_token_id=2)
    if case == "min-tokens":
        return dict(eos_token_id=3, min_new_tokens=2)
    if case == "repetition":
        return dict(repetition_penalty=cfg["repetition_penalty"])
    if case == "grammar":
        return dict(prefix_allowed_tokens_fn=lambda batch, ids: [0, 1] if len(ids) == n else [2, 3])
    if case == "presence":

        def presence(input_ids, scores):
            seen = torch.zeros_like(scores, dtype=torch.bool)
            seen.scatter_(1, input_ids[:, n:], True)
            return scores - cfg["presence_penalty"] * seen

        return dict(logits_processor=[presence])
    if case == "thinking":

        def boundary(input_ids, scores):
            if input_ids.shape[1] == n + 1:
                scores = scores.clone()
                scores[:, :3] = -torch.inf
            return scores

        return dict(logits_processor=[boundary])
    return {}


@torch.inference_mode()
def probe(target, draft, case, samples, seed):
    if case not in CASES or samples < 1 or seed not in SEEDS:
        raise ValueError("unexpected probe configuration")
    cfg = settings(case)
    n = len(cfg["prompt"])
    x = torch.tensor([cfg["prompt"]])
    if draft is not None:
        draft.generation_config.num_assistant_tokens = cfg["max_tokens"] - 1
        draft.generation_config.num_assistant_tokens_schedule = "constant"
        draft.generation_config.assistant_confidence_threshold = 0.0
    kw = dict(
        attention_mask=torch.ones_like(x),
        max_new_tokens=cfg["max_tokens"],
        do_sample=True,
        top_k=0,
        top_p=1.0,
        temperature=cfg["temperature"],
        use_cache=True,
        disable_compile=True,
        pad_token_id=0,
        assistant_model=draft,
        **options(case, cfg),
    )
    starts = Counter()
    lengths = Counter()

    def observe(module, args, kwargs):
        lengths[kwargs["input_ids"].shape[-1]] += 1

    rng_seed = 100000 + 100 * seed + 10 * CASES.index(case) + int(draft is not None)
    observed = Counter()
    with (
        torch.random.fork_rng(devices=[]),
        target.register_forward_pre_hook(observe, with_kwargs=True),
    ):
        torch.manual_seed(rng_seed)
        for _ in range(samples):
            before = lengths.copy()
            result = target.generate(x, **kw)
            calls = lengths - before
            first = max(calls)
            if first < n or first > n + cfg["max_tokens"] - 1:
                raise RuntimeError("unexpected first target call")
            starts[first] += 1
            observed[path(case, result[0, n:].tolist())] += 1
    verified = sum(v for k, v in starts.items() if k > n)
    if verified != (samples if draft is not None else 0):
        raise RuntimeError("requested assistant coverage was not observed")
    support, _ = expected(case)
    counts = [observed[p] for p in support]
    if sum(counts) != samples:
        raise RuntimeError("unexpected path outside histogram")
    result = decide(case, counts, ALPHA)
    return dict(
        engine="transformers",
        version=transformers.__version__,
        torch=torch.__version__,
        mode="assisted" if draft else "ar",
        case=case,
        seed=seed,
        rng_seed=rng_seed,
        samples=samples,
        first_queries=dict(starts),
        query_lengths=dict(lengths),
        verified_starts=verified,
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seeds", type=int, choices=SEEDS, nargs="+", default=SEEDS)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    if (
        args.samples < 1
        or len(set(args.seeds)) != len(args.seeds)
        or len(set(args.cases)) != len(args.cases)
    ):
        parser.error("use positive samples and unique cases and seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    target, draft = build(), build(True)
    failed = False
    for seed in args.seeds:
        for case in args.cases:
            for helper in (None, draft):
                result = probe(target, helper, case, args.samples, seed)
                name = f"{case}-{result['mode']}-{seed}"
                with (args.out / (name + ".json")).open("x") as f:
                    json.dump(result, f, indent=2, allow_nan=False)
                    f.write("\n")
                print(name, result["verdict"], result["pearson"]["p_value"], flush=True)
                failed |= result["verdict"] != "MATCHES_CORRECT"
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
