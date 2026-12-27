"""Offline vLLM known-law test. Use one fresh process per arm."""

import argparse
import json
from pathlib import Path

from pulsespec.lut import histogram, paired_report, report
from pulsespec.provenance import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["ar", "ngram", "draft_model"], required=True)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--probabilistic", action="store_true", help="vLLM 0.22.1 draft_model only")
    parser.add_argument("--max-model-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.samples < 1 or args.out.exists():
        parser.error("use positive samples and a new output file")
    width = json.loads((args.root / "target/config.json").read_text())["vocab_size"]
    if width not in (4, 8):
        parser.error("expected a four- or eight-token lookup export")
    import torch
    import vllm

    spec = None
    if args.mode == "ngram":
        spec = dict(
            method="ngram", num_speculative_tokens=1, prompt_lookup_min=1, prompt_lookup_max=2
        )
    if args.mode == "draft_model":
        spec = dict(method="draft_model", model=str(args.root / "draft"), num_speculative_tokens=1)
    if args.probabilistic:
        if args.mode != "draft_model":
            parser.error("--probabilistic requires --mode draft_model")
        spec["draft_sample_method"] = "probabilistic"
    llm = vllm.LLM(
        model=str(args.root / "target"),
        speculative_config=spec,
        max_model_len=args.max_model_len,
        # MRV2 sizes prompt-logprob workspaces at this cap during startup.
        max_logprobs=width,
        enable_prefix_caching=False,
        max_num_seqs=64,
        gpu_memory_utilization=0.18,
        dtype="float16",
        enforce_eager=True,
        disable_log_stats=False,
        seed=args.seed,
    )
    # A previous A is followed by B. The last A gives n-gram a deterministic proposal.
    prompts = [{"prompt_token_ids": [0, 1, 2, 3, 0]} for _ in range(args.samples)]
    params = vllm.SamplingParams(
        temperature=1.0, top_p=1.0, top_k=-1, max_tokens=2, ignore_eos=True, detokenize=False
    )
    results = llm.generate(prompts, params, use_tqdm=False)
    counts = histogram((list(x.outputs[0].token_ids) for x in results), width=width)
    if sum(counts) != args.samples:
        raise RuntimeError("incomplete generation")
    metrics = {
        m.name: m.value
        for m in llm.get_metrics()
        if "spec_decode" in m.name and hasattr(m, "value")
    }
    evaluate = paired_report if width == 8 else report
    payload = evaluate(
        counts,
        0.0005,
        engine="vllm",
        vocab_size=width,
        max_logprobs=width,
        weight_digests={
            role: fingerprint(args.root / role / "model.safetensors")
            for role in (("target", "draft") if args.mode == "draft_model" else ("target",))
        },
        version=vllm.__version__,
        hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,
        mode=args.mode,
        draft_sample_method="probabilistic" if args.probabilistic else "default",
        max_model_len=args.max_model_len,
        max_num_seqs=64,
        seed=args.seed,
        metrics=metrics,
    )
    with args.out.open("x", encoding="utf-8") as file:
        file.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(payload)
    if args.mode != "ar" and not any("num_draft" in k and v > 0 for k, v in metrics.items()):
        raise RuntimeError("no draft metrics, cannot attest speculation")
    if (
        payload["verdict"] != "NOT_REJECTED"
        or payload.get("projected", payload)["verdict"] != "NOT_REJECTED"
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
