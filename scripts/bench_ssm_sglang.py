"""Replay the slot-table lures in a native SGLang process and retain counters."""

import argparse
import json
from pathlib import Path

from pulsespec.audit_ssm import ALPHABET, CONTINUATION, LURES, ids
from pulsespec.provenance import fingerprint


def assess(rows, mode):
    traces = []
    for prompt, row in zip(LURES, rows, strict=True):
        tokens = row["output_ids"]
        meta = row["meta_info"]
        if (
            len(tokens) != len(CONTINUATION)
            or meta["finish_reason"]["type"] != "length"
            or meta["completion_tokens"] != len(CONTINUATION)
            or any(type(i) is not int or not 0 <= i < len(ALPHABET) for i in tokens)
        ):
            raise ValueError("invalid or incomplete slot output")
        path = "".join(ALPHABET[i] for i in tokens)
        wrong = next(
            (i for i, (a, b) in enumerate(zip(path, CONTINUATION, strict=True)) if a != b), None
        )
        counts = {k: v for k, v in meta.items() if k.startswith("spec_")}
        verifications = counts.get("spec_verify_ct", 0)
        accepted = counts.get("spec_num_correct_drafts", 0)
        proposed = counts.get("spec_num_proposed_drafts", 0)
        if (
            (mode != "ar") != (verifications > 0)
            or not 0 <= accepted <= proposed
            or (verifications == 0) != (proposed == 0)
        ):
            raise ValueError("missing or inconsistent speculation metrics")
        traces.append(dict(prompt=prompt, path=path, first_wrong=wrong, counts=counts))
    mismatch = any(r["first_wrong"] is not None for r in traces)
    return dict(
        verdict="DEFECT_CONFIRMED" if mismatch else "MATCHES_CORRECT",
        expected=CONTINUATION,
        mode=mode,
        traces=traces,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("ar", "ngram"), required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    import sglang
    import torch

    cfg = dict(
        model_path=str(args.model.resolve()),
        random_seed=17,
        skip_tokenizer_init=True,
        disable_multimodal=True,
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True,
        attention_backend="triton",
        dtype="bfloat16",
        context_length=128,
        max_running_requests=4,
        max_total_tokens=2048,
        mem_fraction_static=0.15,
        disable_radix_cache=True,
        log_level="warning",
    )
    if args.mode == "ngram":
        cfg.update(
            speculative_algorithm="NGRAM",
            speculative_num_draft_tokens=3,
            speculative_ngram_min_bfs_breadth=1,
            speculative_ngram_max_bfs_breadth=1,
        )
    engine = sglang.Engine(**cfg)
    try:
        rows = engine.generate(
            input_ids=[ids(prompt) for prompt in LURES],
            sampling_params=dict(temperature=0, max_new_tokens=len(CONTINUATION), ignore_eos=True),
        )
        result = assess(rows, args.mode)
        result.update(
            ground_truth_type="synthetic_program",
            weight_digest=fingerprint(args.model / "model.safetensors"),
            version=sglang.__version__,
            hardware=torch.cuda.get_device_name(),
            torch=torch.__version__,
            settings={k: v for k, v in cfg.items() if k != "model_path"},
        )
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
        print(result["verdict"])
        return int(result["verdict"] != "MATCHES_CORRECT")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
