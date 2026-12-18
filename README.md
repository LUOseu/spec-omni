# PulseSpec 0.2

[简体中文](README.zh-CN.md) · [Interactive results](docs/pulsespec.html) · [Raw measurements](docs/V02_RESULTS.md) · [0.1 archive](docs/RESULTS.md)

**Faster speech with a check on every output.** A small CUDA graph plugin for Qwen3-TTS, an engine sampler test with a known answer, and hybrid-state rollback tools for Qwen3.5 and Ora. The audit CLI needs only Python 3.10+.

## From 1.216 to 0.242 RTF

On a GeForce RTX 3090, the segmented graph synthesized **75.52 seconds of audio in 18.25 seconds**. The baseline took 91.86 seconds. All 24 pairs matched on code IDs, waveform bytes, end token and final CUDA RNG state. Each candidate finished in less time than it took to play its audio.

| Qwen3-TTS 0.6B CustomVoice · BF16 | Total time | RTF ↓ | Faster than playback | Output matches |
|---|---:|---:|---:|---:|
| Upstream 0.1.1 | 91.86 s | 1.216 | 0/24 | reference |
| Residual graph | 35.88 s | 0.475 | 24/24 | 24/24 |
| **Segmented graph** | **18.25 s** | **0.242** | **24/24** | **24/24** |

That is **5.03×** on eight fixed prompts × three seeds, one warm request at a time. Timings include text processing, sampling and waveform decode. First capture and loading are excluded. RTF is synthesis time divided by playback duration. This does not measure streaming first-packet latency or concurrency. [All pairs](results/v02/tts-routes.json) · [Reproduce the table](docs/SPEECH.md).

A fixed-capacity attention experiment changed 12/12 outputs in a separate parameter sweep. Keeping attention at the true prefix length and capturing the work between attention calls matched 12/12. The residual sampler supports temperature, top-k and top-p with a bounded graph cache. On an RTX A6000, [1.7B segmented](results/v02/tts-routes-17.json) measured **4.67×** and matched 24/24 pairs including one capped pair. A further [20 input and seed pairs](results/v02/tts-transfer.json) across eight more languages and two longer texts matched 20/20 on the 0.6B model.

The plugin caches sampler settings separately. Cold graph setup is substantial. In the transfer test, the first segmented request took 4.47 s including capture. Check the [independent faster-qwen3-tts comparison](docs/V02_RESULTS.md) for a separate implementation and dependency stack.

## Two other ways to use PulseSpec

- **Test a real sampler.** Export a four-token Llama and check its exact two-step path law. Audited paths include Transformers assisted generation, vLLM n-gram sampling, greedy and probabilistic draft models, and a loopback OpenAI-compatible Completions server. [Commands and interpretation](docs/LUT.md).
- **Check a speculative cache.** Compare full snapshots with prefix replay across recurrent state, convolution and attention KV. Run the [Ora 9B and DFlash2 replay lab](docs/ORA.md) on released three-camera observations. Action drafting uses a separate 4,096-token head because the native 16,384-token proposal table includes zero action IDs.

### Why rollback matters

On all 82 released observation tensors, replay committed an average of 8.75 tokens per round in the 32-token reasoning probe. It matched the serial prefix on 60/82 observations, versus 8/82 with KV crop alone. The 4K action proposal extension accepted **0 of 492 proposals**. Restricting only the serial action head matched all 82 action outputs. Its median latency was 524.86 ms from prepared camera tensors through FSQ decode, above 167 ms in every case. The legal first-token route selected reasoning on all 82 observations, so the action test forces that phase. No robot control was attempted. [Full outcome tables](docs/V02_RESULTS.md#held-out-observation-replay)

## Try it in under a minute

From a source checkout, in a fresh virtual environment, run

```bash
python -m pip install .
pulsespec demo
python scripts/evidence.py --check
python scripts/release.py --check
pulsespec rtf results/v02/tts-routes.json --candidate segmented
python scripts/export_traces.py results/tts-06-bf16.json /tmp/pulse
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/graph.jsonl
# Expected nonzero exit. Locate the first wrong residual in each divergent frame.
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/jacobi.jsonl
```

Open [the 0.2 explorer](docs/pulsespec.html) locally to compare individual speech requests and engine results. The [0.1 explorer](docs/report.html) covers all 16 codebooks and 27 rollback configurations per GPU. Both work offline.

## Check your engine

Write one JSON object per completed request in each file. Use the same nonempty string ID on both sides. Use a flat list of integer IDs for text or actions, or a rectangular array of frames × codebooks for speech. Keep the stop reason explicit. Provide positive `ms` on all records or omit timing entirely.

```json
{"id":"turn-17","tokens":[[21,52,13],[22,78,2]],"stop":"eos","ms":44.2}
```

```bash
pulsespec compare examples/reference.jsonl examples/diverged.jsonl --deadline-ms 167
pulsespec law examples/paths.json
```

Indices start at zero. Exit 0 means the chosen checks passed. Exit 1 means a divergence, candidate deadline miss, distribution rejection or insufficient counts. Exit 2 means invalid input. A deadline is strict. The CLI withholds the speedup on unequal outputs. For sampling, `law` takes fixed target probabilities and independent observed counts over **complete paths**. Default α is 0.001. A non-rejection is only a diagnostic. See [the audit protocol](docs/METHODS.md#trace-and-law-checks).

## Accelerate Qwen3-TTS

Install matching CUDA PyTorch and torchaudio builds, SoX, and `python -m pip install '.[tts]'`. Using the unmodified 0.6B CustomVoice model and a single private stream, run

```python
import torch
from qwen_tts import Qwen3TTSModel
from pulsespec.talker import accelerate

engine = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
)
engine.model.eval()
with accelerate(engine) as stats:
    waves, sample_rate = engine.generate_custom_voice(
        text="The last train leaves at nine.", language="English", speaker="Ryan",
        do_sample=True, subtalker_dosample=True, subtalker_temperature=0.7,
        subtalker_top_k=20, subtalker_top_p=0.85,
    )
```

Keep the context open for multiple sequential requests. Use one private eval-mode model on one stream. The combined context is strict and rejects unsupported calls. To accelerate just residual generation, pass `segmented=False`. Avoid changing weights, altering logits processors or sharing the patched model between threads. Graph capture is lazy and can take seconds per cold worker. [Runnable example](examples/custom_voice.py) · [Scope and parameter cache](docs/SPEECH.md).

## Run the four-token sampler test

```bash
# Separate environment from Qwen3-TTS
python -m pip install -e '.[lut]'
pulsespec lut hf --samples 4096
pulsespec lut export --directory /tmp/pulse-lut
```

Serve the exported target on a private test server, then point `pulsespec lut http` at its Completions API. The offline and loopback runners in [the guide](docs/LUT.md) check real vLLM draft counters. A non-rejection is specific to the tested distribution and sample size.

## Integrate a hybrid decoder

Use a **separate** environment with Transformers 5.11.0. [Trial](src/pulsespec/hybrid.py) runs on a prefilled Qwen3.5 text decoder. The API requires batch one, an ordinary DynamicCache and exclusive access.

```python
from pulsespec.hybrid import prepare_cache_, greedy_round

# In torch.inference_mode(), after an unpadded prefill
cache = prepare_cache_(prefill.past_key_values)
committed, pending = greedy_round(
    decoder, lm_head, cache, first_id, proposal_ids, mode="replay", eos=eos_id
)
```

`first_id` is the known target token of shape [1, 1]. The proposals follow it. `pending` is the next **unconsumed** token, or None after EOS. The block verifier uses its own logits. Test parity against your serial backend before deploying. [Integration tests](tests/test_hybrid.py) cover partial acceptance, corrections and EOS.

## Reproduce or contribute

[Protocols and commands](docs/METHODS.md) · [Raw JSON](results/) · [Contributing](CONTRIBUTING.md) · [Qwen-TTS discussion draft](docs/upstream/qwen-tts.md) · [Apache 2.0](LICENSE)

This independent project builds on the released [Qwen3-TTS implementation](https://github.com/QwenLM/Qwen3-TTS), [Amazon FAR Ora](https://github.com/amazon-far/Ora), [Transformers](https://github.com/huggingface/transformers), and ideas explored in [ReplaySSM](https://arxiv.org/abs/2610.13778), [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) and [The “Lossless” Illusion](https://doi.org/10.5281/zenodo.23621028). No model weights or third-party engine sources are bundled.
