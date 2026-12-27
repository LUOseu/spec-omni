"""Opt-in SRT hooks. Importing the entry point is safe without SGLang or torch."""

import hashlib
import json
import os
import re
from importlib.metadata import entry_points

from pulsespec.sglang_audio import CONFIG, SPAN, encode_audio, prepare_request, runtime

NAME = "pulsespec_audio"
PROCESS = "sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor.process_mm_data_async"
ENCODE = (
    "sglang.srt.models.qwen3_omni_moe.Qwen3OmniMoeThinkerForConditionalGeneration.get_audio_feature"
)


def check_version(version):
    match = re.fullmatch(r"1\.0\.(\d+)(?:\+[a-zA-Z0-9._-]+)?", version)
    if not match or int(match[1]) < 1:
        raise ValueError(f"expected stable SGLang >=1.0.1,<1.1, got {version}")


async def process(original, processor, image_data, input_text, request_obj, *args, **kwargs):
    output = await original(processor, image_data, input_text, request_obj, *args, **kwargs)
    if (
        processor.model_type != "qwen3_omni_moe"
        or output is None
        or not any(item.is_audio() for item in output.mm_items)
    ):
        return output
    salt = getattr(request_obj, "cache_salt", None)
    if not hasattr(request_obj, "cache_salt") or (salt is not None and not isinstance(salt, str)):
        raise ValueError("expected a single generation request with scalar cache_salt")
    prepared = prepare_request(output, request_obj.rid, processor.model_type)
    # SGLang derives its tokenized request only after awaiting this processor.
    # Preserve the caller's isolation boundary, including in the full arm.
    span = prepared.mm_items[0].model_specific_data.get(SPAN)
    key = ["pulsespec-audio-v1", salt, runtime().namespace, span]
    request_obj.cache_salt = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    return prepared


def encode(original, thinker, items):
    return encode_audio(thinker.audio_tower, items)


def register():
    if not os.environ.get(CONFIG):
        return
    import sglang
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    check_version(sglang.__version__)
    runtime()  # Validate the policy and prior before installing either hook.
    HookRegistry.register(PROCESS, process, HookType.AROUND)
    HookRegistry.register(ENCODE, encode, HookType.AROUND)


def preflight():
    """Catch missing entry points and SRT 1.0.1's log-and-continue load failures."""
    if not os.environ.get(CONFIG):
        raise ValueError(f"set {CONFIG} before checking the plugin")
    matches = list(entry_points(group="sglang.srt.plugins", name=NAME))
    if len(matches) != 1 or matches[0].load() is not register:
        raise ValueError("install exactly one pulsespec-sglang-audio entry point")
    allowed = os.environ.get("SGLANG_PLUGINS")
    if allowed and NAME not in {name.strip() for name in allowed.split(",")}:
        raise ValueError(f"include {NAME} in SGLANG_PLUGINS")
    import sglang
    from sglang.srt.plugins import load_plugins
    from sglang.srt.plugins.hook_registry import HookRegistry

    check_version(sglang.__version__)
    runtime()
    load_plugins()
    for path, callback in ((PROCESS, process), (ENCODE, encode)):
        if path not in HookRegistry._patched or not any(
            fn is callback for _, fn, _ in HookRegistry._hooks.get(path, ())
        ):
            raise ValueError(f"PulseSpec hook not active: {path}")
    return sglang.__version__
