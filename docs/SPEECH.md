# Qwen3-TTS adapter guide

## Supported calls

Test with a local CustomVoice checkpoint, a dedicated CUDA stream, PyTorch 2.8.0, matching torchaudio, qwen-tts 0.1.1 and Transformers 4.57.3. The plugin attaches only for the lifetime of the Python context. Keep an instance private to one worker. Do not mix this environment with qwen-tts-hf, which exposes the same import name.

```python
import torch
from qwen_tts import Qwen3TTSModel
from pulsespec.rvq import residual_graph
from pulsespec.talker import talker_graph

tts = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
)
tts.model.eval()
talker = tts.model.talker
with torch.inference_mode(), residual_graph(
    talker, sample=True, max_graphs=4, strict=True
) as residual, talker_graph(talker) as outer:
    for text, temp, k, p in [
        ("The last train leaves at nine.", 0.9, 50, 1.0),
        ("Can you read that to me?", 0.7, 20, 0.85),
    ]:
        audio, rate = tts.generate_custom_voice(
            text=text, language="English", speaker="Ryan",
            do_sample=True, subtalker_dosample=True, non_streaming_mode=True,
            subtalker_temperature=temp, subtalker_top_k=k, subtalker_top_p=p,
        )
    print(residual["captures"], residual["calls"], outer["steps"])
```

This changes sampling **inside the residual decoder**. The first codebook's sampler still belongs to the outer model and has its own settings. The short form `with accelerate(tts):` from `pulsespec.talker` enables both paths in strict mode. For greedy residuals, call `greedy_graph(talker)` and set `subtalker_dosample=False`. Use the residual context alone to leave the outer model completely untouched.

## What is captured?

- A residual graph computes all 15 cached predictor steps. Sampling follows temperature, top-k with ties, ascending cumulative top-p with at least one survivor, and multinomial. Zero top-k disables that filter. A top-p of 1 disables truncation. No residual is dropped. Warm-up draws are enclosed in a fork of the device RNG state.
- The LRU key is the full tuple of scalar values. Keeping scalar arithmetic unchanged avoids a hidden change from division by a Python scalar to a tensor operation. This choice adds cold capture cost on each new preset. Use a short list of production presets. A workload changing temperature on every request can spend more time recapturing than it saves.
- Unsupported contracts increment `fallbacks` and set `last_fallback`, or raise when `strict=True`. This includes non-CUDA input, larger batches and unexpected arguments. Do not attach custom logits processors, mutate generation defaults on the predictor or change weights inside the context. The adapter targets the private call pattern of the pinned implementation.
- In segmented mode, attention and KV appends use the true prefix length. Each graph finishes one layer and prepares the next layer's queries, keys and values. The public outer hook requires one unpadded sequence, SDPA and the specified Transformers release. `mode="static"` is a comparison arm. A padded mask can change SDPA dispatch and output. It is not the recommended path.
- All graph setup and initial model loading are excluded from warm timing. The first call may be substantially slower. A graph belongs to the stream where it was created. Capturing graphs changes scheduling and the memory footprint. Re-audit on your exact device and library stack.

## Reproduce

From the repository root in the TTS environment, use the same local checkpoints as [the original protocol](METHODS.md#qwen3-tts).

```bash
python scripts/profile_tts.py --model "$SMALL" --out /tmp/profile.json
python scripts/bench_tts02.py --model "$SMALL" --out /tmp/presets.json
python scripts/bench_routes.py --model "$SMALL" --out /tmp/routes.json
python scripts/bench_wave.py --model "$LARGE" --out /tmp/wave17.json
python scripts/bench_routes.py --model "$SMALL" --prompts examples/transfer_prompts.json \
  --limit 192 --seeds 11 23 --out /tmp/transfer.json
pulsespec rtf /tmp/routes.json --candidate segmented
pulsespec rtf /tmp/wave17.json
```

The profile uses CUDA stream intervals around the model calls. The intervals include dispatch gaps. The remainder is wall time outside those intervals. It is a new run, not a reconstruction of past timestamps. The preset study exercises fixed pairs for each parameter setting, including a return to a previous setting. The default-route test rotates execution order over three seeds. Inspect the counters to ensure the candidate actually ran. Full output equality includes all code IDs, waveform bytes and final RNG state for each pair.

A separate process is required for the optional [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) comparison. Use the same model files, prompt list, GPU and PyTorch version. Install `faster-qwen3-tts==0.5.4 qwen-tts-hf==0.1.1.post1 transformers==5.15.1` there and run `python scripts/bench_competitor.py --model "$SMALL" --out /tmp/faster.json`. Its native graph uses its own sampling implementation. We compare actual wave durations and hashes across the two public APIs. Differences may come from the dependency stack or sampler as well as the graph implementation. Add `--reference` to run the unaccelerated qwen-tts-hf control on the same package stack. This is not a quality ranking.

The transfer check uses ten further fixed prompts and two seeds. The first eight prompts specify Japanese, Korean, Spanish, French, German, Italian, Portuguese and Russian. Two longer prompts use English and Chinese. Each method warms on the first additional prompt with seed 43. The first segmented warm-up includes lazy capture. It measures the entire request, not isolated capture time. The reported timing excludes that request. No listening test was performed.

## Real-time factor

RTF = elapsed seconds / (number of samples / sample rate). For a cohort use sum of elapsed seconds divided by total audio duration, not a mean over prompts. Report nearest-rank p95 separately. A value below 1 means synthesis took less wall time than playback. It says nothing about first-packet latency, queueing or streaming deadlines. Keep capped samples visible.

`pulsespec rtf` accepts a JSON object with a `pairs` array. Each pair contains `upstream` and a named candidate (default `graph`), each with `ms`, `samples` and `rate`. The timing summary is available even without hashes. To report a speedup and exit successfully, every pair must include matching lowercase SHA-256 digests in `codes`, `waveform` and `rng`, and matching duration metadata and optional stop fields. Hashing is the responsibility of the recorder.

For the cross-stack control, run `scripts/bench_routes.py` with the original
environment, then run `scripts/bench_competitor.py` twice, once with
`--reference` and once without, in the alternative environment. All three
commands should use the same local `--model` path. On the A6000 we recorded
matching SHA-256 digests of both model files for all paths. The original 3090
competitor pilot used the same local checkpoint as the other 3090 runs, but did
not record weight digests in that pilot's JSON. Its comparison is reported
separately. The A6000 control is the appropriate one for investigating stack
differences. Identical IDs need not imply identical floating-point codec output.

## Checked, training-free residual verification

[Measured control and failure cases](AUDIT_REPORT.md#can-later-rvq-heads-draft-without-training)
come from a separate greedy experiment. The first residual at a given depth
comes from the correct head. Later heads propose IDs from the same hidden
state. One causal block verifies the guesses. Commit the matching prefix,
crop the rejected KV suffix, then predict the correction from the last
committed hidden state. Verification windows run from 2 through 8. This
changes query shapes and can change BF16 outputs.

```bash
python scripts/bench_rvq_heads.py --model "$LARGE" --device cuda --dtype bfloat16 --out /tmp/rvq-bf16.json
python scripts/bench_rvq_heads.py --model "$LARGE" --device cuda --dtype float32 --out /tmp/rvq-fp32.json
```

The runner writes every measured code ID, including divergences, then exits
1 if any candidate or serial control differs from upstream. Use a matching
checkpoint for both dtypes. On the measured GPUs, BF16 failed and FP32
passed on the tested frames. To check inside the outer segmented graph
use `with accelerate(engine, sample=False, verify_width=2)` and pass
`do_sample=False, subtalker_dosample=False` to generation. This opt-in
path runs the serial residual decoder as a control on every frame. A first
mismatch raises `CodebookMismatch` with the zero-based frame within the
context, residual book 1–15 and both token IDs in `error.detail`. The
unverified frame is never returned. Use a fresh context per utterance to
start counting at frame zero.

To run the outer graph and verify entire greedy utterances, add
`--segmented-check` to the CUDA command. The first entry in `segmented`
uses the serial residual graph. Each subsequent entry tests a window of
2–8, including verification against the serial predictor at every frame.
A blocked run records the mismatch without generating a continuation.
The runner compares completed runs to the unmodified model's entire code
matrix. Treat these runs as correctness diagnostics only.

### Recreate the faster-qwen3-tts observations

Use the isolated 0.5.4 environment described above. Run both commands with
`SMALL` pointing to 0.6B CustomVoice on one available GPU.

```bash
python scripts/bench_faster.py --mode codes --model "$SMALL" --out /tmp/faster-codes
pulsespec audit-tts /tmp/faster-codes/dynamic.jsonl /tmp/faster-codes/fast.jsonl
python scripts/bench_faster.py --mode stream --model "$SMALL" --out /tmp/faster-stream
pulsespec audit-tts --streams /tmp/faster-stream/streams.jsonl --check-repeat
```

Both code commands report disagreement on the measured BF16 stack. Compare
the fast path across seeds separately to isolate the greedy setting.
The first command shares prepared frame inputs up to the start of each
utterance. Subsequent conditioning follows each generator's own history.
The second experiment wraps the installed streaming API in a private
HTTP service with a lock around one model. It excludes model load from
request timings and reports the first lazy capture separately.

To replay the nucleus-filter example, put the target checkout first in
`PYTHONPATH` and keep its sampling file clean.

```bash
PYTHONPATH="$FASTER_CHECKOUT" python scripts/probe_top_p.py --out /tmp/top-p.json
pulsespec law /tmp/top-p.json
```

### Repeat the non-streaming SGLang-Omni vocoder

From an environment with the SGLang-Omni dependencies and qwen-tts 0.1.1,
select an SGLang-Omni checkout. Use separate processes and output paths
for the two revisions. The archived replay used a 1.7B CustomVoice speech
tokenizer on one A6000 with the [existing frame IDs](../results/tts-06-bf16.json).

```bash
PYTHONPATH="$OMNI_CHECKOUT" python scripts/probe_vocoder.py --factory \
  --model "$LARGE" --out /tmp/factory.json
```

The stage factory configures a deterministic vocoder. The recorded
`deterministic` field indicates the actual cuDNN flag. Omit `--factory`
to isolate the scheduler constructor. Always report which route ran.
The program returns 1 for any nonidentical repeat. This isolates a
decoder stage and does not measure the full request pipeline.
