"""One-token cached counterfactuals at the actual Talker call site.

An alternative to the faster full-prefix batched scan. For every position,
temporarily append one edited embedding to the live KV cache, measure the
next logit, and crop *before* running the real frame. Qwen3-TTS has ordinary
attention in the Talker. This crop is not valid for recurrent architectures.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from bench_tts import prepare, sha, valid_logits
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import greedy_graph


def probe(engine, record, limit, books):
    talker = engine.model.talker
    codes = torch.tensor(record["codes"], device="cuda")
    tables = [talker.get_input_embeddings(), *talker.code_predictor.get_input_embeddings()]
    rows = []
    pad = None
    index = -1

    def before(module, args, kw):
        nonlocal index
        index += 1
        i = index - 1  # prefill consumes no codes
        if i < 1:
            return
        cache = kw["past_key_values"]
        length = cache.get_seq_length()
        trials = []
        for book in [None, *books]:
            if book is None:
                x = kw["inputs_embeds"]
            else:
                ids = codes[i : i + 1].clone()
                ids[0, book] = codes[i - 1, book]
                embeds = [table(ids[:, j : j + 1]) for j, table in enumerate(tables)]
                x = torch.cat(embeds, dim=1).sum(1, keepdim=True) + pad
            try:
                # Direct forward intentionally bypasses this module's pre-hook.
                hidden = module.forward(**{**kw, "inputs_embeds": x}).last_hidden_state
                trials.append(talker.codec_head(hidden)[:, -1])
            finally:
                cache.crop(length)
        rows.append((i, trials))

    def after(module, args, out):
        nonlocal pad
        pad = out.tts_pad_embed
        if index >= 2:
            rows[-1][1].append(out.logits[:, -1])

    kwargs = prepare(engine, record["prompt"], limit)
    with (
        talker.model.register_forward_pre_hook(before, with_kwargs=True),
        talker.register_forward_hook(after),
    ):
        actual = engine.model.generate(**kwargs)[0][0]
    if not torch.equal(actual, codes) or len(rows) != len(codes) - 1:
        raise ValueError("unmodified generation diverged from reference")
    results = []
    for i, values in rows:
        if not torch.equal(values[0], values[-1]):
            raise ValueError("cached no-op logit drift")
        y = valid_logits(talker, torch.cat(values[:-1]))
        probs = y.softmax(-1)
        results.append(
            dict(
                frame=i,
                top=y.argmax(-1).tolist(),
                tv=((probs[1:] - probs[:1]).abs().sum(-1) * 0.5).tolist(),
            )
        )
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--books", nargs="+", type=int, default=[1, 15])
    args = parser.parse_args()
    if any(b not in range(16) for b in args.books):
        parser.error("book outside 0..15")
    source = args.reference.read_bytes()
    data = json.loads(source)
    if sha(args.model / "model.safetensors") != data["weights"]:
        raise ValueError("checkpoint mismatch")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Qwen3TTSModel.from_pretrained(
        str(args.model),
        device_map="cuda:0",
        dtype=getattr(torch, data["dtype"]),
        attn_implementation="sdpa",
    )
    engine.model.eval()
    report = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        reference_sha256=hashlib.sha256(source).hexdigest(),
        books=args.books,
        runs=[],
    )
    with greedy_graph(engine.model.talker):
        for run in data["runs"]:
            report["runs"].append(probe(engine, run, data["limit"], args.books))
            print(len(report["runs"]), len(report["runs"][-1]), flush=True)
    args.out.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
