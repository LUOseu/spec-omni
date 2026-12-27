# PulseSpec audio for vLLM-Omni

Experimental adapter for the Python processor and eager Qwen3-Omni Thinker
in **vLLM-Omni 0.34.0 with vLLM 0.34.0**. Its contracts are tested with CPU
fixtures. A real vLLM-Omni GPU launch has yet to be verified.

Install in an isolated compatible Linux environment. From the repository root,
run `python -m pip install . ./plugins/vllm-omni`. The
`vllm.general_plugins` entry point is named `pulsespec_omni_audio`. Include
it in any existing `VLLM_PLUGINS` allowlist. On every frontend and worker set

```bash
export PULSESPEC_VLLM_AUDIO_CONFIG='{"method":"uniform","ratio":0.5}'
```

Use one audio clip and text per request, raw audio input, text output, native
Python processing and eager audio encoding. Disable encoder CUDA graphs. Use
fixed `uniform`, `merge`, `triage` (with the prior) or `tetris` budgets.
Restart all workers when changing the configuration. Unset the variable
before launch to disable the adapter. The package wraps methods in memory
and never edits installed engine files. Prefix and embedding keys include
the selector namespace in the multimodal hash. Existing request salts stay
intact. Custom media UUIDs must uniquely identify the supplied recording.
