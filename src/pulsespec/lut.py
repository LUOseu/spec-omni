"""Known-law Llama fixtures for end-to-end categorical sampler checks.

No dependency on a serving framework. HTTP assumes a dedicated deployment of
the exported target. It cannot infer whether a remote assistant actually ran.
"""

import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .law import goodness

ALPHABET = "ABCD"
LOGITS = (0, -1, -1, -2)


def matrix(draft=False):
    row = LOGITS[::-1] if draft else LOGITS
    return [[row[(j - i) % 4] for j in range(4)] for i in range(4)]


def path_law():
    table = matrix()
    z = math.fsum(math.exp(v) for v in table[0])
    return [math.exp(table[0][i] + table[i][j]) / z**2 for i in range(4) for j in range(4)]


def build(draft=False):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=4,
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
        model.model.embed_tokens.weight[:, :4].copy_(torch.eye(4))
        model.model.norm.weight.fill_(1)
        expected = torch.tensor(matrix(draft), dtype=torch.float32)
        model.lm_head.weight[:, :4].copy_(expected.T / 8)
        out = model(input_ids=torch.arange(4)[None]).logits[0]
        if not torch.equal(out, expected):
            raise RuntimeError("lookup fixture failed FP32 self-test")
    return model


def export(root):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("use an empty export directory")
    backend = Tokenizer(models.WordLevel({v: i for i, v in enumerate(ALPHABET)}))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, model_max_length=64)
    if tok.encode(ALPHABET) != [0, 1, 2, 3] or tok.decode([0, 1, 2, 3]) != ALPHABET:
        raise RuntimeError("lookup tokenizer failed round trip")
    for role in ["target", "draft"]:
        folder = root / role
        model = build(role == "draft")
        model.save_pretrained(folder, safe_serialization=True)
        tok.save_pretrained(folder)
    return dict(directory=str(root), alphabet=ALPHABET, target=matrix(), draft=matrix(True))


def histogram(paths):
    counts = [0] * 16
    for path in paths:
        if len(path) != 2 or any(type(i) is not int or not 0 <= i < 4 for i in path):
            raise ValueError("expected two IDs per path from the four-token fixture")
        counts[4 * path[0] + path[1]] += 1
    return counts


def report(counts, alpha, **meta):
    probs = path_law()
    return dict(**meta, counts=counts, target=probs, **goodness(probs, counts, alpha))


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


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("use the final completion endpoint directly")


def http(base, model, samples, seed, alpha, batch=32):
    opener = build_opener(_NoRedirect())
    parts = urlparse(base)
    if (
        parts.scheme not in ("http", "https")
        or not parts.netloc
        or parts.username
        or parts.query
        or parts.fragment
    ):
        raise ValueError("provide a base URL ending in /v1 without credentials or query")
    if not model or batch < 1:
        raise ValueError("need a model name and a positive batch size")
    headers = {"Content-Type": "application/json"}
    # Never implicitly attach general OpenAI credentials to a user-supplied server.
    token = os.environ.get("PULSESPEC_LUT_API_KEY")
    if token:
        if parts.scheme != "https" and parts.hostname not in ["localhost", "127.0.0.1", "::1"]:
            raise ValueError("use HTTPS for a remote authenticated endpoint")
        headers["Authorization"] = "Bearer " + token
    rng = random.Random(seed)
    paths = []
    while len(paths) < samples:
        n = min(samples - len(paths), batch)
        body = dict(
            model=model,
            prompt=[0, 1, 2, 3, 0],
            temperature=1.0,
            top_p=1.0,
            max_tokens=2,
            seed=rng.randrange(2**30),
            n=n,
            stream=False,
        )
        request = Request(
            base.rstrip("/") + "/completions", data=json.dumps(body).encode(), headers=headers
        )
        with opener.open(request, timeout=120) as response:
            payload = json.load(response)
            if not isinstance(payload, dict):
                raise ValueError("invalid completion response")
            choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != n:
            raise ValueError("incomplete response")
        for choice in choices:
            if not isinstance(choice, dict):
                raise ValueError("expected a completion object")
            s = choice.get("text")
            if (
                choice.get("finish_reason") != "length"
                or not isinstance(s, str)
                or len(s) != 2
                or any(ch not in ALPHABET for ch in s)
            ):
                raise ValueError(
                    "unexpected path or stop reason. Use the exported four-token model"
                )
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
