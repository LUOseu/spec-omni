"""Qwen3-TTS residual codebooks, for qwen-tts 0.1.1.

The graph changes dispatch only. The optional block verifier changes query
shapes, so compare it separately against serial greedy decoding.
"""

import math
from collections import OrderedDict
from contextlib import contextmanager
from types import SimpleNamespace

import torch


def filter_logits(logits, temperature, top_k, top_p):
    """Match Transformers 4.57.3 warper order, ties and ascending tail cutoff."""
    scores = logits.float()
    if temperature != 1.0:
        scores = scores / temperature
    if top_k:
        cutoff = torch.topk(scores, min(top_k, scores.shape[-1])).values[:, -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    if top_p < 1.0:
        values, indices = torch.sort(scores, descending=False)
        remove = values.softmax(dim=-1).cumsum(dim=-1) <= (1.0 - top_p)
        remove[..., -1:] = False
        scores = scores.masked_fill(remove.scatter(1, indices, remove), -torch.inf)
    return scores


def serial(predictor, inputs, *, sample=False, temperature=0.9, top_k=50, top_p=1.0):
    """Use the predictor's own cached forward for all residuals."""

    def select(logits):
        if not sample:
            return logits[:, -1:].argmax(-1)
        scores = filter_logits(logits[:, -1, :], temperature, top_k, top_p)
        return torch.multinomial(scores.softmax(-1), num_samples=1)

    outputs = predictor(inputs_embeds=inputs, use_cache=True, return_dict=True)
    codes = [select(outputs.logits)]
    for i in range(1, len(predictor.lm_head)):
        outputs = predictor(
            input_ids=codes[-1],
            past_key_values=outputs.past_key_values,
            generation_steps=i,
            use_cache=True,
            return_dict=True,
        )
        codes.append(select(outputs.logits))
    return torch.cat(codes, dim=1)


def parallel_step(predictor, inputs, draft):
    """One teacher-forced sweep. Logit j may see only inputs and draft[:j]."""
    embeds = [inputs]
    for i in range(len(predictor.lm_head) - 1):
        embeds.append(predictor.get_input_embeddings()[i](draft[:, i : i + 1]))
    logits = predictor.forward_finetune(
        inputs_embeds=torch.cat(embeds, dim=1), use_cache=False
    ).logits
    return logits.argmax(-1)


def refine(step, draft):
    """Jacobi verification for a deterministic causal step, one frame per row.

    The first differing token is corrected and the rest become new guesses.
    After k sweeps at least k tokens are final. Stop when every row is final.
    A stable last token need not be checked once all predecessors were stable.
    """
    if draft.ndim != 2 or min(draft.shape) < 1:
        raise ValueError("expected a nonempty [batch, residual] draft")
    for sweep in range(1, draft.shape[1] + 1):
        updated = step(draft)
        if updated.shape != draft.shape:
            raise ValueError("verifier changed draft shape")
        if sweep == draft.shape[1] or torch.equal(updated[:, :-1], draft[:, :-1]):
            return updated, sweep
        draft = updated


class Captured:
    """Fixed shapes, single device and stream, fresh output per replay."""

    def __init__(self, fn, *example):
        if not example or not all(x.is_cuda and x.device == example[0].device for x in example):
            raise ValueError("expected CUDA inputs on a single device")
        self.device = example[0].device
        self.buffers = tuple(x.contiguous().clone() for x in example)
        self.owner = torch.cuda.current_stream(self.device)
        self.fn = fn  # retain weights referenced by the graph
        with torch.cuda.device(self.device):
            side = torch.cuda.Stream()
            side.wait_stream(self.owner)
            with torch.cuda.stream(side):
                for _ in range(3):
                    fn(*self.buffers)
            self.owner.wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=side):
                self.out = fn(*self.buffers)
            self.owner.wait_stream(side)

    def __call__(self, *args):
        if torch.cuda.current_stream(self.device) != self.owner:
            raise RuntimeError("replay on the capture owner's stream")
        for dst, src in zip(self.buffers, args, strict=True):
            if (src.shape, src.dtype, src.device) != (dst.shape, dst.dtype, dst.device):
                raise ValueError("graph input shape, dtype or device changed")
            dst.copy_(src)
        self.graph.replay()
        if isinstance(self.out, tuple):
            return tuple(y.clone() for y in self.out)
        return self.out.clone()


@contextmanager
def residual_graph(talker, *, sample=False, max_graphs=4, strict=False):
    """Capture cached residuals for a single private CustomVoice talker.

    Captures are keyed by the exact sampler tuple to preserve the same scalar
    arithmetic and RNG offsets as eager generation. LRU eviction bounds memory.
    Unsupported calls delegate with an observable counter or fail in strict mode.
    """
    predictor = talker.code_predictor
    if predictor.training or not torch.is_inference_mode_enabled():
        raise RuntimeError("requires eval() and torch.inference_mode()")
    if type(max_graphs) is not int or max_graphs < 1 or type(sample) is not bool:
        raise ValueError("use positive integer max_graphs and boolean sample")
    original = predictor.generate
    previous = vars(predictor).get("generate")
    cache = {}
    graphs = OrderedDict()
    allowed = {
        "inputs_embeds",
        "max_new_tokens",
        "do_sample",
        "top_p",
        "top_k",
        "temperature",
        "output_hidden_states",
        "return_dict_in_generate",
    }

    def generate(*args, **kw):
        def delegate(reason):
            if strict:
                raise ValueError(f"residual_graph: {reason}")
            cache["fallbacks"] = cache.get("fallbacks", 0) + 1
            cache["last_fallback"] = reason
            return original(*args, **kw)

        x = kw.get("inputs_embeds")
        if (
            args
            or set(kw) != allowed
            or kw.get("do_sample") is not sample
            or not kw["return_dict_in_generate"]
            or kw["max_new_tokens"] != len(predictor.lm_head)
        ):
            return delegate("unsupported generation contract")
        if not isinstance(x, torch.Tensor) or not x.is_cuda or x.ndim != 3 or x.shape[:2] != (1, 2):
            return delegate("expected one CUDA frame")
        key = (kw["temperature"], kw["top_k"], kw["top_p"]) if sample else ()
        if sample:
            temp, k, p = key
            if (
                type(temp) not in (int, float)
                or not math.isfinite(temp)
                or temp <= 0
                or type(k) is not int
                or k < 0
                or type(p) not in (int, float)
                or not 0 <= p <= 1
            ):
                return delegate("invalid sampling parameters")
        if key not in graphs:
            # Backwards compatibility for callers reusing a default capture.
            if not graphs and "decode" in cache and key in ((), (0.9, 50, 1.0)):
                graphs[key] = cache["decode"]
            else:
                if len(graphs) >= max_graphs:
                    graphs.popitem(last=False)
                    cache["evictions"] = cache.get("evictions", 0) + 1

                def run(data):
                    return serial(
                        predictor,
                        data,
                        sample=sample,
                        **dict(
                            zip(("temperature", "top_k", "top_p"), key, strict=True)
                            if sample
                            else []
                        ),
                    )

                with torch.random.fork_rng(devices=[x.device.index], enabled=sample):
                    graphs[key] = Captured(run, x)
                cache["captures"] = cache.get("captures", 0) + 1
        graphs.move_to_end(key)
        cache["calls"] = cache.get("calls", 0) + 1
        cache["decode"] = graphs[key]
        cache["active"] = len(graphs)
        return SimpleNamespace(sequences=graphs[key](x))

    predictor.generate = generate
    try:
        yield cache
    finally:
        if previous is None:
            del predictor.generate
        else:
            predictor.generate = previous


def greedy_graph(talker):
    """Only intercept greedy residual generation."""
    return residual_graph(talker, sample=False)
