# PulseSpec audio for SGLang

This optional plugin shortens Qwen3-Omni audio spans before tokenizer validation
and KV allocation. The encoder still processes the entire clip. Use a clean
Linux SGLang 1.0.1 environment with the Python frontend, CPU feature transport,
one clip per generation request, and local encoding.

From the Spec-Omni root, install both distributions in one transaction.

```bash
python -m pip install . ./plugins/sglang
python scripts/sglang_audio.py check
python scripts/sglang_audio.py serve --model "$MODEL" --method uniform --ratio 0.5
```

SGLang discovers the `pulsespec_audio` entry point. Without
`PULSESPEC_AUDIO_CONFIG`, the callback registers no hooks. The launcher
validates discovery and config, then starts a new process. For a direct
SGLang launch, set `SGLANG_RUST_SERVER=0` and
`PULSESPEC_AUDIO_CONFIG='{"method":"uniform","ratio":0.5}'` in the server
environment. Include `pulsespec_audio` in any existing `SGLANG_PLUGINS` allowlist.
Restart workers to change budgets or remove the variable to disable the plugin.
Use an unmodified engine installation instead of layering the plugin on old
PulseSpec source edits.

The compatibility guard allows stable 1.0.x releases from 1.0.1. Only 1.0.1
was inspected. Request salts incorporate caller isolation and selector
configuration. Raw media identity and budget metadata also determine embedding
cache keys. Audio compression may change answers. Verify budget traces and
compare with a full-input control before interpreting a timing difference.

[Setup, measurements and limitations](https://github.com/LUOseu/spec-omni/blob/main/docs/SGLANG.md)
