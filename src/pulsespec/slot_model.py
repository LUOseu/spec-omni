"""Generate a small Qwen3.5 text checkpoint whose GDN heads implement two slots."""

from copy import deepcopy

import torch
import transformers

from .audit_ssm import ALPHABET, CONTINUATION, LURES, WRITES, ids


def _input(text):
    return torch.tensor([ids(text)])


def _decode(logits):
    return "".join(ALPHABET[i] for i in logits[0].argmax(-1).tolist())


def _build():
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5TextConfig,
    )

    dim = 128
    config = Qwen3_5TextConfig(
        vocab_size=len(ALPHABET),
        hidden_size=dim,
        intermediate_size=dim,
        num_hidden_layers=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=dim,
        linear_key_head_dim=dim,
        linear_value_head_dim=dim,
        linear_num_key_heads=1,
        linear_num_value_heads=1,
        max_position_embeddings=128,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [8, 4, 4],
            "partial_rotary_factor": 0.25,
        },
        tie_word_embeddings=False,
    )
    model = Qwen3_5ForCausalLM(config).float().eval()
    for parameter in model.parameters():
        parameter.zero_()
    vocab = len(ALPHABET)
    model.model.embed_tokens.weight[:, :vocab].copy_(torch.eye(vocab))
    # With no slot response, the residual stream alone determines the next token.
    transitions = dict(zip(ALPHABET, "PXYVRR01TTEETESS", strict=True))
    for token, following in transitions.items():
        model.lm_head.weight[ALPHABET.index(following), ALPHABET.index(token)] = 1
    for layer in model.model.layers[:3]:
        mixer = layer.linear_attn
        # The last convolution tap preserves one-hot addresses. Decay rounds
        # to one, and beta saturates for writes. Reads have an all-zero key.
        mixer.conv1d.weight[:, 0, -1] = 1
        mixer.A_log.fill_(-80)
        mixer.norm.weight.fill_(1)
        projection = mixer.in_proj_qkv.weight
        for token, (slot, value) in WRITES.items():
            col = ALPHABET.index(token)
            channel = "abcd".index(value)
            mixer.in_proj_b.weight[:, col] = 4
            projection[dim + slot, col] = 2
            projection[2 * dim + channel, col] = 1
            mixer.out_proj.weight[vocab + channel, channel] = 1
            model.lm_head.weight[ALPHABET.index(value), vocab + channel] = 2
        for slot, token in enumerate("RT"):
            col = ALPHABET.index(token)
            projection[slot, col] = 2
            mixer.in_proj_z.weight[:, col] = 1
    return model


def _check_serial(model):
    # Exercise cached decode and distinct readouts before permitting an export.
    for prompt in LURES:
        output = model(_input(prompt), use_cache=True)
        for token in CONTINUATION:
            if _decode(output.logits[:, -1:]) != token:
                raise ValueError(f"slot-table self-test failed at {token}")
            output = model(_input(token), past_key_values=output.past_key_values, use_cache=True)
    for prompt, expected in (("RT", "01"), ("XYRT", "ac"), ("WVRT", "bd"), ("WVXRT", "ad")):
        if _decode(model(_input(prompt)).logits[:, -2:]) != expected:
            raise ValueError("slot-table overwrite check failed")


def _trial(model, steps):
    from .hybrid import Trial, greedy_round, prepare_cache_

    observed = {}
    for step in steps:
        if step["prefill"] is not None:
            prefix = step["prefill"]
            cache = prepare_cache_(model(_input(prefix), use_cache=True).past_key_values)
        tokens = _input(step["block"])
        if step["kind"] == "rollback":
            branch = Trial(model.model, cache, mode="portable")
            branch.verify(tokens)
            branch.commit_(0)
        else:
            committed, _ = greedy_round(
                model.model,
                model.lm_head,
                cache,
                tokens[:, :1],
                tokens[:, 1:],
                mode="portable",
                eos=ALPHABET.index("E"),
            )
            if committed.size(1) != step["accepted_inputs"]:
                raise ValueError(f"probe accepted an unexpected prefix at {step['id']}")
            prefix += step["block"][: committed.size(1)]
        if step["kind"] == "flush":
            # Reconstruct the committed prefix as a fresh prefill.
            cache = prepare_cache_(model(_input(prefix), use_cache=True).past_key_values)
        reads = model(_input("RT"), past_key_values=deepcopy(cache), use_cache=True)
        observed[step["id"]] = _decode(reads.logits)
    return observed


def _conditional(model):
    """SGLang registers the joint architecture. Only text tokens enter this probe."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    # SGLang derives the recurrent layer IDs from the interval even when
    # Transformers already serialized all four layer types.
    model.config.full_attention_interval = 4
    cfg = Qwen3_5Config(
        text_config=model.config,
        vision_config=dict(
            depth=1,
            hidden_size=128,
            intermediate_size=128,
            num_heads=2,
            out_hidden_size=128,
            patch_size=2,
            num_position_embeddings=16,
        ),
    )
    container = Qwen3_5ForConditionalGeneration(cfg).float().eval()
    for parameter in container.parameters():
        parameter.zero_()
    container.model.language_model = model.model
    container.lm_head = model.lm_head
    _check_serial(container)
    return container


def verify(steps, directory, *, conditional=False):
    if transformers.__version__ != "5.11.0":
        raise ValueError("install the [lut] extra for Transformers 5.11.0")
    if directory and directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError("use an empty export directory")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode(), torch.random.fork_rng(devices=[]):
            model = _build()
            _check_serial(model)
            observed = _trial(model, steps)
            meta = dict(version=transformers.__version__, torch=torch.__version__)
            if directory and all(observed[s["id"]] == s["expected"] for s in steps):
                from .lut import tokenizer

                if conditional:
                    model = _conditional(model)
                meta["architecture"] = type(model).__name__
                tok = tokenizer(ALPHABET, 128)
                model.save_pretrained(directory, safe_serialization=True)
                tok.save_pretrained(directory)
                meta["directory"] = str(directory)
            return observed, meta
    finally:
        torch.set_num_threads(threads)
