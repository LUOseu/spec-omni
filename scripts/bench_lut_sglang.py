"""Audit native SGLang generation using integer paths and per-request counters."""

import argparse
import json
from pathlib import Path

from pulsespec.lut import histogram, report
from pulsespec.provenance import fingerprint


def summarize(rows, mode, samples, seed):
    if not isinstance(rows, list) or len(rows) != samples:
        raise ValueError("incomplete generation")
    totals = dict(verified_requests=0, verifications=0, accepted=0, proposed=0)
    for row in rows:
        meta = row["meta_info"]
        if meta["finish_reason"]["type"] != "length" or meta["completion_tokens"] != 2:
            raise ValueError("incomplete lookup path")
        v, p, a = (
            meta.get(key, 0)
            for key in ("spec_verify_ct", "spec_num_proposed_drafts", "spec_num_correct_drafts")
        )
        if any(type(x) is not int or x < 0 for x in (v, p, a)) or a > p or (v == 0) != (p == 0):
            raise ValueError("inconsistent SGLang counters")
        totals["verified_requests"] += int(v > 0)
        totals["verifications"] += v
        totals["accepted"] += a
        totals["proposed"] += p
    if (mode == "ngram") != (totals["verifications"] > 0):
        raise ValueError("no evidence for requested verification mode")
    counts = histogram(row["output_ids"] for row in rows)
    return report(counts, 0.0005, engine="sglang", mode=mode, seed=seed, metrics=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("ar", "ngram"), required=True)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or args.out.exists():
        parser.error("use positive samples and a new output file")
    import sglang
    import torch

    options = dict(
        model_path=str((args.root / "target").resolve()),
        random_seed=args.seed,
        skip_tokenizer_init=True,
        max_running_requests=32,
        mem_fraction_static=0.15,
        max_total_tokens=4096,
        attention_backend="triton",
        dtype="float16",
        context_length=64,
        disable_radix_cache=True,
        disable_prefill_cuda_graph=True,
        disable_decode_cuda_graph=True,
        log_level="warning",
    )
    if args.mode == "ngram":
        options.update(
            speculative_algorithm="NGRAM",
            speculative_num_draft_tokens=3,
            speculative_ngram_min_bfs_breadth=1,
            speculative_ngram_max_bfs_breadth=1,
        )
    engine = sglang.Engine(**options)
    try:
        rows = engine.generate(
            input_ids=[[0, 1, 2, 3, 0] for _ in range(args.samples)],
            sampling_params=dict(
                temperature=1.0, top_p=1.0, top_k=-1, max_new_tokens=2, ignore_eos=True
            ),
        )
        record = summarize(rows, args.mode, args.samples, args.seed)
        record.update(
            weight_digests={"target": fingerprint(args.root / "target/model.safetensors")},
            version=sglang.__version__,
            hardware=torch.cuda.get_device_name(),
            torch=torch.__version__,
            engine_options={k: v for k, v in options.items() if k != "model_path"},
        )
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(record, file, allow_nan=False, indent=2)
            file.write("\n")
        print(record["metrics"], record["verdict"], flush=True)
        return int(record["verdict"] != "NOT_REJECTED")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
