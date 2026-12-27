"""Generate the four recurrent-state lures in a fresh vLLM engine with two proposal slots."""

import argparse
import json
from pathlib import Path

from pulsespec.audit_ssm import ALPHABET, CONTINUATION, LURES, ids
from pulsespec.audit_ssm import vllm_delta as delta
from pulsespec.provenance import fingerprint

METRICS = {
    "num_drafts": "rounds",
    "num_draft_tokens": "proposed",
    "num_accepted_tokens": "accepted",
    "num_accepted_tokens_per_pos": "per_position",
}


def metrics(snapshot):
    """Use one engine with one label set. Refuse to merge disjoint counter streams."""
    result = {}
    for metric in snapshot:
        key = METRICS.get(metric.name.removeprefix("vllm:spec_decode_"))
        if not key:
            continue
        if key in result:
            raise ValueError(f"multiple vLLM counter sets for {key}")
        result[key] = list(metric.values) if key == "per_position" else metric.value
    if not result:
        return dict(rounds=0, proposed=0, accepted=0, per_position=[0, 0])
    if set(result) != set(METRICS.values()) or len(result["per_position"]) != 2:
        raise ValueError("expected the vLLM counters for exactly two positions")
    return result


def assess(rows, mode):
    traces = []
    for prompt, row in zip(LURES, rows, strict=True):
        tokens, counts = row["output_ids"], row["counts"]
        if (
            row["prompt"] != prompt
            or row["finish_reason"] != "length"
            or len(tokens) != len(CONTINUATION)
            or any(type(i) is not int or not 0 <= i < len(ALPHABET) for i in tokens)
            or counts != delta(metrics([]), counts)
            or mode == "ar"
            and counts["rounds"]
        ):
            raise ValueError("invalid generation or counter evidence")
        path = "".join(ALPHABET[i] for i in tokens)
        wrong = next(
            (i for i, (a, b) in enumerate(zip(path, CONTINUATION, strict=True)) if a != b), None
        )
        traces.append(dict(prompt=prompt, path=path, counts=counts, first_wrong=wrong))
    verdict = "MATCHES_CORRECT"
    if any(t["first_wrong"] is not None for t in traces):
        verdict = "DEFECT_CONFIRMED"
    elif mode == "ngram" and not any(t["counts"]["partial_min"] for t in traces):
        verdict = "INCONCLUSIVE"
    return dict(mode=mode, expected=CONTINUATION, verdict=verdict, traces=traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("ar", "ngram"), required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    import torch
    import vllm

    options = dict(
        max_model_len=128,
        max_logprobs=len(ALPHABET),
        skip_tokenizer_init=True,
        language_model_only=True,
        enable_prefix_caching=False,
        max_num_seqs=1,
        gpu_memory_utilization=0.18,
        enforce_eager=True,
        dtype="bfloat16",
        disable_log_stats=False,
        seed=17,
    )
    if args.mode == "ngram":
        options["speculative_config"] = dict(
            method="ngram",
            num_speculative_tokens=2,
            prompt_lookup_min=1,
            prompt_lookup_max=4,
        )
    engine = vllm.LLM(model=str(args.model.resolve()), **options)
    params = vllm.SamplingParams(
        temperature=0, max_tokens=len(CONTINUATION), ignore_eos=True, detokenize=False
    )
    rows = []
    for prompt in LURES:
        before = metrics(engine.get_metrics())
        (result,) = engine.generate([{"prompt_token_ids": ids(prompt)}], params, use_tqdm=False)
        after = metrics(engine.get_metrics())
        (out,) = result.outputs
        rows.append(
            dict(
                prompt=prompt,
                output_ids=list(out.token_ids),
                finish_reason=out.finish_reason,
                counts=delta(before, after),
            )
        )
    report = assess(rows, args.mode)
    report.update(
        ground_truth_type="synthetic_program",
        weight_digest=fingerprint(args.model / "model.safetensors"),
        version=vllm.__version__,
        torch=torch.__version__,
        hardware=torch.cuda.get_device_name(),
        settings=options,
    )
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")
    print(report["verdict"], flush=True)
    return int(report["verdict"] != "MATCHES_CORRECT")


if __name__ == "__main__":
    raise SystemExit(main())
