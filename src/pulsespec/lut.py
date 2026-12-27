"""Known-law Llama fixtures for end-to-end categorical sampler checks.

No dependency on a serving framework. HTTP assumes a dedicated deployment of
the exported target. It cannot infer whether a remote assistant actually ran.
"""

import json
import math
import random
from collections import Counter
from pathlib import Path

from .endpoint import post
from .law import goodness

ALPHABET = "ABCD"
LOGITS = (0, -1, -1, -2)


def matrix(draft=False, *, width=4):
    if type(width) is not int or width not in (4, 8):
        raise ValueError("use a four- or eight-token lookup")
    row = LOGITS[::-1] if draft else LOGITS
    return [[row[(j - i) % 4] for j in range(width)] for i in range(width)]


def path_law(*, width=4):
    table = matrix(width=width)
    z = math.fsum(math.exp(v) for v in table[0])
    return [math.exp(table[0][i] + table[i][j]) / z**2 for i in range(width) for j in range(width)]


def build(draft=False, *, narrow=False, width=4):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    table = matrix(draft, width=width)
    if narrow and width != 4:
        raise ValueError("the narrow draft requires a four-token target")
    if draft and narrow:
        width = 3
    config = LlamaConfig(
        vocab_size=width,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        rms_norm_eps=1e-12,
        max_position_embeddings=64,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).float().eval()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        # One-hot inputs bypass both zero residual branches. Final RMSNorm
        # multiplies by sqrt(64), so dividing the table by eight recovers logits.
        model.model.embed_tokens.weight[:, :width].copy_(torch.eye(width))
        model.model.norm.weight.fill_(1)
        expected = torch.tensor(table, dtype=torch.float32)[:width, :width]
        model.lm_head.weight[:, :width].copy_(expected.T / 8)
        out = model(input_ids=torch.arange(width)[None]).logits[0]
        if not torch.equal(out, expected):
            raise RuntimeError("lookup fixture failed FP32 self-test")
    return model


def tokenizer(alphabet, max_length):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({v: i for i, v in enumerate(alphabet)}))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, model_max_length=max_length)
    if (
        tok.encode(alphabet) != list(range(len(alphabet)))
        or tok.decode(list(range(len(alphabet)))) != alphabet
    ):
        raise RuntimeError("lookup tokenizer failed round trip")
    return tok


def export(root, *, narrow=False, width=4):
    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("use an empty export directory")
    target = matrix(width=width)
    if narrow and width != 4:
        raise ValueError("use a narrow draft only with a four-token target")
    alphabet = "ABCDEFGH"[:width]
    draft_alphabet = alphabet[:3] if narrow else alphabet
    for role in ["target", "draft"]:
        folder = root / role
        tok = tokenizer(draft_alphabet if role == "draft" else alphabet, 64)
        model = build(role == "draft", narrow=narrow, width=width)
        model.save_pretrained(folder, safe_serialization=True)
        tok.save_pretrained(folder)
    k = len(draft_alphabet)
    return dict(
        directory=str(root),
        alphabet=alphabet,
        draft_alphabet=draft_alphabet,
        target=target,
        draft=[row[:k] for row in matrix(True, width=width)[:k]],
    )


def histogram(paths, *, width=4):
    if type(width) is not int or width not in (4, 8):
        raise ValueError("use a four- or eight-token lookup")
    counts = [0] * (width * width)
    for path in paths:
        if len(path) != 2 or any(type(i) is not int or not 0 <= i < width for i in path):
            raise ValueError("expected two IDs per path from the selected fixture")
        counts[width * path[0] + path[1]] += 1
    return counts


def report(counts, alpha, **meta):
    probs = path_law()
    return dict(
        ground_truth_type="analytical_distribution",
        **meta,
        counts=counts,
        target=probs,
        **goodness(probs, counts, alpha),
    )


def fold_counts(counts):
    """Project validated two-step ABCDEFGH counts to ABCD."""
    folded = [0] * 16
    for k, n in enumerate(counts):
        first, second = divmod(k, 8)
        folded[4 * (first % 4) + second % 4] += n
    return folded


def paired_report(counts, alpha, **meta):
    """Test all 64 paths and their projection onto the original four-token alphabet."""
    law = path_law(width=8)
    test = goodness(law, counts, alpha / 2)
    return dict(
        ground_truth_type="analytical_distribution",
        **meta,
        counts=counts,
        target=law,
        projected=report(fold_counts(counts), alpha / 2),
        **test,
    )


def hf(samples, seed, alpha):
    import torch
    import transformers

    target = build()
    draft = build(True)
    draft.generation_config.num_assistant_tokens = 1
    draft.generation_config.num_assistant_tokens_schedule = "constant"
    draft.generation_config.assistant_confidence_threshold = 0.0
    result = dict(
        engine="transformers", version=transformers.__version__, torch=torch.__version__, seed=seed
    )
    x = torch.tensor([[0]])
    for mode in ["ar", "assisted"]:
        lengths = Counter()

        def observe(module, args, kwargs, lengths=lengths):
            lengths[kwargs["input_ids"].shape[-1]] += 1

        helper = None if mode == "ar" else draft

        def generate(helper=helper):
            out = target.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=2,
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                assistant_model=helper,
                use_cache=True,
                disable_compile=True,
            )
            return out[0, 1:].tolist()

        with (
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(),
            target.register_forward_pre_hook(observe, with_kwargs=True),
        ):
            torch.manual_seed(seed + int(mode == "assisted"))
            counts = histogram(generate() for _ in range(samples))
        if (mode == "assisted") != (lengths[2] > 0):
            raise RuntimeError(f"target calls did not exercise expected path: {lengths}")
        result[mode] = report(counts, alpha / 2, query_lengths=dict(lengths))
    return result


def completions(base, model, samples, batch, seeds, *, key="PULSESPEC_LUT_API_KEY", **settings):
    """Yield every requested choice once. Never drop malformed or short batches."""
    if not model or not model.strip() or batch < 1 or samples < 1:
        raise ValueError("need a model name and positive samples and batch size")
    for start in range(0, samples, batch):
        n = min(samples - start, batch)
        body = dict(model=model, top_p=1.0, seed=next(seeds), n=n, stream=False, **settings)
        with post(base.rstrip("/") + "/completions", body, key) as response:
            payload = json.load(response)
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or len(choices) != n:
            raise ValueError("incomplete response")
        if not all(isinstance(choice, dict) for choice in choices):
            raise ValueError("expected completion objects")
        if any("index" in choice for choice in choices):
            indices = [choice.get("index") for choice in choices]
            if any(type(i) is not int for i in indices) or sorted(indices) != list(range(n)):
                raise ValueError("missing or duplicate choice indices")
        yield from choices


def http(base, model, samples, seed, alpha, batch=32):
    rng = random.Random(seed)
    paths = []
    for choice in completions(
        base,
        model,
        samples,
        batch,
        iter(lambda: rng.randrange(2**30), None),
        prompt=[0, 1, 2, 3, 0],
        temperature=1.0,
        max_tokens=2,
    ):
        s = choice.get("text")
        if (
            choice.get("finish_reason") != "length"
            or not isinstance(s, str)
            or len(s) != 2
            or any(ch not in ALPHABET for ch in s)
        ):
            raise ValueError("unexpected path or stop reason. Use the exported four-token model")
        paths.append([ALPHABET.index(ch) for ch in s])
    return report(
        histogram(paths),
        alpha,
        engine="http",
        seed=seed,
        batch=batch,
        model=model,
        speculation="not attested by HTTP",
    )
