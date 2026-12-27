# Spec-Omni

[简体中文](README.zh-CN.md) · [Audio token explorer](docs/audio_tokens.html#en) · [RL demo](docs/bandit_demo.html) · [SGLang guide](docs/SGLANG.md) · [Speech results](docs/pulsespec.html) · [Reproduction](docs/METHODS.md)

**How much of a recording does a model need to keep to answer follow-up questions accurately?** Spec-Omni studies two stages of a voice assistant independently.

- **Understanding audio.** Compress Qwen3-Omni audio features inside SGLang. Replay the same questions to measure which answers regress, how long the first token takes, and how many correct answers the server delivers per second.
- **Speaking the answer.** Accelerate Qwen3-TTS with segmented CUDA Graphs. Compare the output of every request and withhold the paired speedup when the generated speech changes.

The Python package and CLI retain the name `pulsespec`.

| Path | Evidence | Status |
|---|---|---|
| Qwen3-Omni audio input | 1,442 → 721 audio tokens for a 110.925 s recording. Three chunked embedding reads matched the reference, including recomputation after cache clearing. | CPU integration check, [raw record](docs/audio_cache.json) |
| Qwen3-TTS speech output | 5.03× warm single-request speedup on RTX 3090. All 24 output pairs matched. | [Archived GPU measurements](docs/V02_RESULTS.md) |
| Gated DeltaNet state rollback | 1.88× / 2.18× median over snapshot verification and commit on RTX 3090 / A6000 | [Triton microbenchmarks](docs/RESULTS.md#isolated-gdn-verify-and-commit) |

## Audio input · SGLang 1.0.1 and Qwen3-Omni

The [patch](patches/sglang-1.0.1.patch) adjusts audio spans before the scheduler allocates KV slots. The audio encoder sees the entire clip. Its projected features are compressed before the language model runs. Compare uniform sampling, temporal merging, [Triage Stage 1](https://github.com/kyoungjunpark/triage), and a small learned budget controller. The controller needs training data from paired runs.

**Can the model still identify the clue that gave a character away?** On question 1882 it chose the right answer with all 740 audio tokens. At a budget of 185 tokens, uniform sampling and Triage lost that answer. Temporal merging preserved it.

| Correct out of seven questions | 100% | 75% | 50% | 25% |
|---|---:|---:|---:|---:|
| Uniform sampling | 5 | 5 | 5 | 3 |
| Temporal merging | 5 | 5 | 5 | 5 |
| Triage Stage 1 | 5 | 5 | 5 | 4 |

The text-only control scored 4/7. This CPU FP32 probe ranks next-token choices for two recordings. It is a small regression check. The first recording at half length needs an estimated 67.6 MiB less unshared BF16 KV storage. End-to-end GPU serving gains remain unmeasured.

[Download the interactive viewer](docs/audio_tokens.html?raw=1) · [50% and controls](docs/audio_qa50.json) · [25% and 75%](docs/audio_qa25_75.json) · [Evaluation protocol](docs/SGLANG.md)

A separate [upstream fix and regression test](docs/upstream/sglang-omni-audio.md) addresses a batch failure when two audio requests arrive with unequal feature widths. The test reproduces both failing orders in SGLang 1.0.1.

<a href="docs/audio_tokens.html#en"><img src="docs/audio_tokens.en.png" width="720" alt="Audio token map and question outcomes, Triage at 25% retention"></a>

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_omni_evidence.py
python scripts/view_audio_tokens.py docs/audio_tokens.json --out /tmp/omni.html --qa docs/audio_qa50.json docs/audio_qa25_75.json
```

[Prepare data](docs/AUDIO_DATA.md) · [Patch and run SGLang](docs/SGLANG.md) · [Compare paired requests](docs/AUDIO_BENCH.md) · [Train the controller](docs/AUDIO_BUDGET.md)

The audio experiments use a dedicated Linux environment. Keep the TTS and hybrid-state environments separate.

## Learning the budget · constrained contextual bandit

The [policy trainer](scripts/train_bandit.py) optimizes the cost of retaining 50%, 75% or 100% of the audio while limiting regressions on questions that the full input answered correctly. It supports exact expectations and sampled REINFORCE updates. [Reproduce the training procedure](docs/AUDIO_RL.md) or inspect the [interactive synthetic example](docs/bandit_demo.html). On this simulated calibration split the supervised control used fewer tokens than either actor. The learned policies still need held-out evaluation on real audio.

A separate [group rollout sampler](docs/AUDIO_ROLLOUTS.md) measures fixed-budget SGLang generation, checks rewards, and flags groups with no reward variation. Neither workflow updates the backbone.

## Speech output · Qwen3-TTS on RTX 3090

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
