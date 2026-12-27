# PulseSpec audio for vLLM-Omni

Experimental adapter for the Python processor and eager Qwen3-Omni Thinker
in **vLLM-Omni 0.34.0 with vLLM 0.34.0**. The [CPU replay](../../docs/AUDIT_REPORT.md#processor-cache-identity)
exercises the installed entry point, processor cache and position logic
on real audio. A full GPU service launch has yet to be verified.

Install in an isolated compatible Linux environment. From the repository root,
run `python -m pip install . ./plugins/vllm-omni`. The
`vllm.general_plugins` entry point is named `pulsespec_omni_audio`. Include
it in any existing `VLLM_PLUGINS` allowlist, alongside
`vllm_omni_register_models`. On every frontend and worker set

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

### Check the live processor on CPU

Use two recordings from [the integration manifest](../../docs/AUDIO_DATA.md)
and a local checkpoint with tokenizer and processor files. The script keeps
CUDA devices hidden. It runs each configuration in a fresh process.

```bash
mkdir -p runs/processor
for method in native full; do
  python scripts/check_vllm_audio.py --model "$MODEL" --manifest "$RACE" \
    --method "$method" --out "runs/processor/$method-100.json"
done
for ratio in 50 25; do
  for method in uniform tetris; do
    python scripts/check_vllm_audio.py --model "$MODEL" --manifest "$RACE" \
      --method "$method" --ratio "0.$ratio" --out "runs/processor/$method-$ratio.json"
  done
  python scripts/check_vllm_audio.py --model "$MODEL" --manifest "$RACE" \
    --method triage --ratio "0.$ratio" --prior "$PRIOR" --out "runs/processor/triage-$ratio.json"
done
pulsespec audit-cache runs/processor/uniform-50.json runs/processor/uniform-25.json
```

With the cache enabled, the Qwen processor can call
`ProcessorInputs.get_mm_hashes` directly. We wrap that method on a shallow
copy of each request before applying prompt updates. The caller's UUIDs
remain untouched. The checked result contains the budget-specific key
that the processor actually stored and passed downstream.
