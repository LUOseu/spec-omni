"""Audit greedy code generation and intervene on individual Qwen3-TTS codebooks."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import torch
from qwen_tts import Qwen3TTSModel

from pulsespec.rvq import Captured, greedy_graph, parallel_step, refine, serial


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - start) * 1000


def prepare(engine, prompt, limit):
    language, speaker, text = prompt
    tokens = engine._tokenize_texts([engine._build_assistant_text(text)])
    return dict(
        input_ids=tokens,
        languages=[language],
        speakers=[speaker],
        non_streaming_mode=True,
        do_sample=False,
        subtalker_dosample=False,
        repetition_penalty=1.0,
        max_new_tokens=limit + 1,
    )


def collect(model, kwargs):
    """Observe exactly what reaches the Talker and its residual predictor."""
    inputs, frames, logits, pads = [], [], [], []
    talker = model.talker

    def before(module, args, kw):
        frames.append(kw["inputs_embeds"].detach())

    def predictor(module, args, kw):
        x = kw.get("inputs_embeds")
        if x is not None and x.shape[1] == 2:
            inputs.append(x.detach())

    def after(module, args, out):
        logits.append(out.logits[:, -1].detach())
        if not pads:
            pads.append(out.tts_pad_embed)

    hooks = [
        talker.model.register_forward_pre_hook(before, with_kwargs=True),
        talker.code_predictor.register_forward_pre_hook(predictor, with_kwargs=True),
        talker.register_forward_hook(after),
    ]
    try:
        codes = model.generate(**kwargs)[0][0]
    finally:
        for hook in hooks:
            hook.remove()
    if len(inputs) != len(codes) or len(frames) != 1 + len(codes):
        raise RuntimeError(f"unexpected predictor trace {len(inputs)}, {len(frames)}, {len(codes)}")
    return codes, inputs, frames, logits, pads[0]


def valid_logits(talker, x):
    # Same suppression as upstream after the first token. Never suppress EOS.
    eos = talker.config.codec_eos_token_id
    valid = torch.arange(x.shape[-1], device=x.device)
    return x.float().masked_fill(
        (valid >= talker.config.vocab_size - 1024) & (valid != eos), -torch.inf
    )


def interventions(talker, codes, frames, logits, pad, stride):
    """Paired, same-shape next-token distributions. No sampled continuations."""
    tables = [talker.get_input_embeddings(), *talker.code_predictor.get_input_embeddings()]
    n = len(tables)
    idx = torch.arange(n, device=codes.device)
    rows = []
    for i in range(1, len(codes), stride):
        # 0 = original, 1 = identical control, 2..17 = one edit per row.
        replicas = codes[i].repeat(2 + n, 1)
        replicas[2 + idx, idx] = codes[i - 1]
        parts = [table(replicas[:, j : j + 1]) for j, table in enumerate(tables)]
        x = torch.cat(parts, dim=1).sum(1, keepdim=True) + pad
        if not torch.equal(x[:1], frames[i + 1]):
            raise RuntimeError("failed to reconstruct the real frame input")
        prefix = torch.cat(frames[: i + 1], dim=1).expand(len(x), -1, -1)
        h = talker.model(
            inputs_embeds=torch.cat([prefix, x], dim=1), use_cache=False, return_dict=True
        ).last_hidden_state
        y = valid_logits(talker, talker.codec_head(h[:, -1]))
        probs = y.softmax(-1)
        tv = 0.5 * (probs[1:] - probs[:1]).abs().sum(-1)
        rows.append(
            dict(
                frame=i,
                ar=int(valid_logits(talker, logits[i + 1]).argmax()),
                top=y.argmax(-1).tolist(),
                tv=tv.tolist(),
            )
        )
    return rows


def component(predictor, inputs, codes, graph, count):
    """At fixed AR contexts compare upstream, direct cached forward, graph and Jacobi."""

    def upstream(x):
        return predictor.generate(
            inputs_embeds=x,
            max_new_tokens=15,
            do_sample=False,
            top_p=1.0,
            top_k=50,
            temperature=0.9,
            output_hidden_states=True,
            return_dict_in_generate=True,
        ).sequences

    sweep = Captured(lambda x, d: parallel_step(predictor, x, d), inputs[0], codes[:1, 1:])
    for fn in (upstream, lambda x: serial(predictor, x), graph):
        fn(inputs[0])
    rows = []
    for i in range(1, min(count + 1, len(inputs))):
        x = inputs[i]
        draft = codes[i - 1 : i, 1:]
        methods = {
            "upstream": lambda x=x: upstream(x),
            "serial": lambda x=x: serial(predictor, x),
            "graph": lambda x=x: graph(x),
            "jacobi": lambda x=x, draft=draft: refine(lambda d: sweep(x, d), draft),
        }
        row = dict(frame=i, ms={}, outputs={})
        order = list(methods)
        for label in order[i % 4 :] + order[: i % 4]:
            result, ms = timed(methods[label])
            if label == "jacobi":
                result, row["sweeps"] = result
            row["ms"][label] = ms
            row["outputs"][label] = result[0].tolist()
        # One sweep on the *gold* residual sequence isolates target query-shape
        # drift from errors in the previous-frame draft or the stopping test.
        gold = codes[i : i + 1, 1:]
        actual = torch.tensor([row["outputs"]["jacobi"]], device=x.device)
        row["teacher_parallel"] = sweep(x, gold)[0].tolist()
        row["fixed_point"] = torch.equal(sweep(x, actual), actual)
        rows.append(row)
    return rows


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("examples/prompts.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--component", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = parser.parse_args()
    if min(args.limit - 1, args.count, args.stride, args.component, args.repeats) < 1:
        parser.error("positive sizes required, limit must be at least two")
    prompts = json.loads(args.prompts.read_text())[: args.count]
    if not prompts:
        parser.error("empty prompt list")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = dict(
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        transformers=importlib.metadata.version("transformers"),
        qwen_tts=importlib.metadata.version("qwen-tts"),
        dtype=args.dtype,
        weights=sha(args.model / "model.safetensors"),
        limit=args.limit,
        stride=args.stride,
        component=args.component,
        repeats=args.repeats,
        runs=[],
    )
    print("loading", result, flush=True)
    engine = Qwen3TTSModel.from_pretrained(
        str(args.model),
        device_map="cuda:0",
        dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa",
    )
    model = engine.model.eval()
    talker = model.talker
    if talker.config.num_code_groups != 16:
        raise ValueError("only 16-book Qwen3-TTS models supported")
    result["eos"] = talker.config.codec_eos_token_id
    warm = prepare(engine, prompts[0], 4)
    model.generate(**warm)
    # Construct one reusable graph. Use a scoped override for complete utterances.

    for p, prompt in enumerate(prompts):
        kwargs = prepare(engine, prompt, args.limit)
        codes, inputs, frames, logits, pad = collect(model, kwargs)
        next_id = int(valid_logits(talker, logits[-1]).argmax())
        print("trace", p, len(codes), next_id, flush=True)
        run = dict(prompt=prompt, codes=codes.tolist(), last_prediction=next_id, measurements=[])
        if p == 0:
            graph, setup = timed(
                lambda example=inputs[0]: Captured(
                    lambda x: serial(talker.code_predictor, x), example
                )
            )
            result["capture_ms"] = setup
        run["components"] = component(talker.code_predictor, inputs, codes, graph, args.component)
        run["edits"] = interventions(talker, codes, frames, logits, pad, args.stride)
        for rep in range(args.repeats):
            for mode in ["upstream", "graph"] if (rep + p) % 2 == 0 else ["graph", "upstream"]:
                with greedy_graph(talker) if mode == "graph" else contextlib.nullcontext() as cache:
                    if cache is not None:
                        cache["decode"] = graph
                    out, ms = timed(lambda kw=kwargs: model.generate(**kw)[0][0])
                    if cache is not None and cache.get("calls", 0) != len(out):
                        raise RuntimeError("expected one graph replay per frame")
                    same = torch.equal(codes, out)
                    row = dict(mode=mode, ms=ms, frames=len(out), equal=same)
                    row["sha256"] = hashlib.sha256(
                        json.dumps(out.tolist(), separators=(",", ":")).encode()
                    ).hexdigest()
                    if not same:
                        row["actual"] = out.tolist()
                    run["measurements"].append(row)
                print(p, rep, mode, round(ms, 2), same, flush=True)
        result["runs"].append(run)
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        temp = args.out.with_suffix(".partial")
        temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(args.out)


if __name__ == "__main__":
    main()
