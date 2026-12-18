# PulseSpec

[简体中文](README.zh-CN.md) · [Measurements](docs/RESULTS.md) · [Methods](docs/METHODS.md) · [Offline explorer](docs/report.html)

**Can an accelerated decoder reproduce the output you would have served?** PulseSpec checks token traces, speech codebooks and recurrent state. The audit CLI runs on a laptop with Python 3.10+ and no runtime dependencies. Optional PyTorch modules let you run the same checks inside Qwen3-TTS and Qwen3.5.

## Three results you can reproduce

- **Speech.** Qwen3-TTS 0.6B generated the same waveform hashes on **24/24** paired sampled requests on one RTX 3090. Two runs over those same pairs measured **2.65×** and **2.41×** warm wall-time speedups. The fast path captures the serial residual decoder in a CUDA graph. The separate parallel experiment converged on 96/96 BF16 frames but disagreed with the serial target on **51/96**. [Speech results](docs/RESULTS.md#sampled-speech-from-text-to-waveform)
- **Hybrid state.** Cropping KV alone leaves rejected information in the recurrent and convolution states. On Ora 9B, after 15 synthetic partial commits and a correction, replay reduced median next-token total variation from **0.23036 to 0.00862** vs serial. In a separate full-block comparison without corrections, one of 15 action-restricted winners differed. [Policy workload and limits](docs/RESULTS.md#ora-9b-offline-decoder)
- **Precision.** On one Ascend 910B3 stack, a changed GELU computation took the Ora action codec from **10/480 to 0/480** encoder ID disagreements vs CPU. Reproduce the operator discrepancy without any weights. [Operator report and CPU fallback details](docs/upstream/torch-npu-gelu.md)

The workload is deliberately small. Matching traces do not prove equality for arbitrary prompts or sampling distributions. The Ora tests use synthetic inputs, with no robot or real-time control loop.

## Try it in under a minute

From a source checkout, in a fresh virtual environment, run

```bash
python -m pip install .
pulsespec demo
python scripts/evidence.py --check
python scripts/export_traces.py results/tts-06-bf16.json /tmp/pulse
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/graph.jsonl
# Expected nonzero exit. Locate the first wrong residual in each divergent frame.
pulsespec compare /tmp/pulse/upstream.jsonl /tmp/pulse/jacobi.jsonl
```

Open [docs/report.html](docs/report.html) locally to explore all 16 codebooks and 27 rollback conditions per GPU. Switch to 中文 for Chinese labels. No server, network or model download is needed.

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
from pulsespec.rvq import residual_graph

engine = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa",
)
engine.model.eval()
with torch.inference_mode(), residual_graph(engine.model.talker, sample=True):
    waves, sample_rate = engine.generate_custom_voice(
        text="The last train leaves at nine.", language="English", speaker="Ryan",
        do_sample=True, subtalker_dosample=True, subtalker_temperature=0.9,
        subtalker_top_k=50, subtalker_top_p=1.0,
    )
```

Keep the context open across sequential requests to amortize capture. The adapter temporarily overrides the private predictor's generate method. Do not share that model between threads, change weights, or customize generation processors inside the context. The sampled preset is fixed to the settings above. Other sampling presets fall back to upstream. For greedy residuals, use `greedy_graph` with `subtalker_dosample=False`. See [the runnable WAV example](examples/custom_voice.py).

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
