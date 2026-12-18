"""Qwen3-TTS residual codebooks, for qwen-tts 0.1.1.

The graph changes dispatch only. The optional block verifier changes query
shapes, so compare it separately against serial greedy decoding.
"""

from contextlib import contextmanager
from types import SimpleNamespace

import torch


def serial(predictor, inputs, *, sample=False):
    """Use the predictor's own cached forward for all residuals.

    Sampling implements the pinned CustomVoice defaults: temperature .9,
    top-k 50 (including ties), top-p 1 and no repetition penalty in this head.
    """

    def select(logits):
        if not sample:
            return logits[:, -1:].argmax(-1)
        scores = logits[:, -1, :].float() / 0.9
        cutoff = torch.topk(scores, 50).values[:, -1:]
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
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
        return self.out.clone()


@contextmanager
def residual_graph(talker, *, sample=False):
    """Temporarily accelerate the internal qwen-tts residual generation call.

    Use a private, frozen, eval-mode talker in inference_mode. Only the exact
    internal call is intercepted. Set sample=True for the default sampled
    CustomVoice preset. All other sampling parameters delegate to upstream.
    Not thread safe. Do not mutate/replace the weights while active.
    """
    predictor = talker.code_predictor
    if predictor.training or not torch.is_inference_mode_enabled():
        raise RuntimeError("requires eval() and torch.inference_mode()")
    original = predictor.generate
    previous = vars(predictor).get("generate")
    cache = {}

    def generate(*args, **kw):
        x = kw.get("inputs_embeds")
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
        if (
            args
            or set(kw) != allowed
            or kw.get("do_sample") is not sample
            or (sample and (kw["temperature"], kw["top_k"], kw["top_p"]) != (0.9, 50, 1.0))
            or not kw["return_dict_in_generate"]
            or kw["max_new_tokens"] != len(predictor.lm_head)
            or x is None
            or not x.is_cuda
            or x.shape[:2] != (1, 2)
        ):
            return original(*args, **kw)
        if "decode" not in cache:
            # Warm-up runs must not consume the request's random stream.
            with torch.random.fork_rng(devices=[x.device.index], enabled=sample):
                cache["decode"] = Captured(lambda data: serial(predictor, data, sample=sample), x)
        cache["calls"] = cache.get("calls", 0) + 1
        return SimpleNamespace(sequences=cache["decode"](x))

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
