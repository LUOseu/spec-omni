# PulseSpec engine audit · December 2026

[中文摘要](#中文摘要) · [Raw records](audits/) · [Computed summary](audits/summary.json) · [Repeat the probes](#reproduction)

**Two different sampling errors can look like voice drift.** In
faster-qwen3-tts the nucleus filter could discard a required token, and a
captured residual predictor could keep sampling during a greedy request.
Neither finding diagnoses the speaker-similarity report for the 1.7B Base
checkpoint. That requires an independent voice-cloning evaluation.

## 中文摘要

- 在 faster-qwen3-tts 中定位到两个可独立复现的采样问题。一个丢掉让累计概率达到 top-p 阈值的词元，另一个在用户关闭采样后仍使用带采样的残差图。已分别提报 [#157](https://github.com/andimarafioti/faster-qwen3-tts/pull/157) 和 [#158](https://github.com/andimarafioti/faster-qwen3-tts/pull/158)。两份补丁分别测试。
- SGLang-Omni 在同一段 13 帧码本上重复 10 次，得到 10 份不同 PCM。复验上游 [#6466](https://github.com/sgl-project/sglang-omni/pull/6466) 的改动后，6 种长度的重复结果各自一致。
- 四种引擎的查表模型检验均未拒绝各自的目标路径分布。统计结果只覆盖表中的版本和输入，不授予引擎整体无损认证。
- 免训练残差验证在两张 NVIDIA 卡的 FP32 对照上逐帧匹配，BF16 下均发生分叉。没有据此前向次数推算速度，也没有把该路径设为默认。
- 单张 RTX A6000 加 30 GiB CPU 权重卸载，完成 24 次 Qwen3-Omni 服务启动和 168 次问答。两条开发录音里，50% Triage 的答案和停止原因全部匹配。均匀采样同样答对 5/7，却改变了一个错误选项。这个小样本无法确定整体精度或速度。

## A sampler that lost a third of the target mass

For the categorical input `[0.6, 0.3, 0.1]`, top-p 0.8 needs the first
two tokens. The distribution after renormalization is `[2/3, 1/3, 0]`.
The old descending cumulative mask removed the second token because the
cumulative probability including that token was already 0.9.

| Torch sampler on CPU | Token 0 | Token 1 | Token 2 |
|---|---:|---:|---:|
| [Before, b35fdc7](../registry/known-regressions/data/top-p-before.json) | 4,096 | 0 | 0 |
| [Proposed change, 19e55a9](../registry/known-regressions/data/top-p-after.json) | 2,724 | 1,372 | 0 |

The [probe](../scripts/probe_top_p.py) recorded both the probability vector
passed to multinomial sampling and the observed counts. Seed 17, PyTorch
2.8.0, Transformers 5.15.1. [Upstream PR 157](https://github.com/andimarafioti/faster-qwen3-tts/pull/157)
retains the crossing token. Top-p 1 bypasses the affected branch.

## Greedy requests that still sampled

RTX 3090, Qwen3-TTS 12 Hz 0.6B CustomVoice, BF16, SDPA, PyTorch 2.8.0+cu128,
Transformers 5.15.1, qwen-tts-hf 0.1.1.post1. Both streaming codec generators
received the same prepared inputs. Eight English and Chinese prompts, seeds
17 and 41 after warmup, greedy decoding, repetition penalty 1, chunk size 8.
All runs were capped at 12 frames. Each codebook row has 16 IDs.

| Implementation | Requests preserving CUDA RNG | Prompts identical across seeds | Exact matches to dynamic output |
|---|---:|---:|---:|
| [Dynamic control](audits/fast-codes/dynamic.jsonl) | 16/16 | 8/8 | reference |
| [Fast 0.5.4](audits/fast-codes/fast.jsonl) | 0/16 | 0/8 | 0/16 |
| [Fast with d2310f1](audits/fast-checked/fast.jsonl) | 16/16 | 8/8 | 0/16 |

On prompt 0, seed 17, the first disagreement moved from [frame 0, book 4](audits/fast-codes/result.json)
to [frame 1, book 13](audits/fast-checked/result.json). The patch makes the
predictor respect greedy decoding. Static and dynamic attention still yielded
different IDs. The [PR](https://github.com/andimarafioti/faster-qwen3-tts/pull/158)
reports both outcomes. This was an ID replay with CustomVoice. Voice cloning,
speaker similarity and perceptual quality were outside the test.

## Fixed IDs, variable audio

For [SGLang-Omni issue 6156](https://github.com/sgl-project/sglang-omni/issues/6156),
freezing the input codes isolates the vocoder from the text and sampling
stages. The probe passes prefixes of [one archived sequence](../results/tts-06-bf16.json)
directly to the non-streaming scheduler. Each cell below counts distinct
24 kHz mono PCM16 digests over ten calls in a fresh process for each build.

| Frames | 8 | 13 | 16 | 24 | 64 | 96 |
|---|---:|---:|---:|---:|---:|---:|
| [Stage factory before](audits/vocoder/vocoder-factory-base.json) | 4 | 10 | 10 | 10 | 10 | 1 |
| [With PR 6466's factory change](audits/vocoder/vocoder-factory-pr.json) | 1 | 1 | 1 | 1 | 1 | 1 |
| Largest absolute sample change before, relative to first call | 33 | 224 | 192 | 224 | 216 | 0 |

The A6000 ran BF16, cuDNN 9.26.0, PyTorch 2.15.0+cu132, Transformers
5.19.0, SGLang 1.0.0 and qwen-tts 0.1.1. Both factory calls requested
deterministic inference. We used the Qwen3-TTS model files from
[4820830](https://github.com/sgl-project/sglang-omni/commit/482083002cae9e4d79bcffc1ba96853567a774d2)
and changed only the factory to [0cc899f](https://github.com/sgl-project/sglang-omni/pull/6466).
The 1.7B CustomVoice speech tokenizer decoded fixed inputs. The recorded
`deterministic` field is the process-wide cuDNN flag after construction.
This check measures repeatability, not audibility or end-to-end speed.

### Does this also affect HTTP requests?

We started the packaged SGLang-Omni 0.3.0 service twice on an RTX A6000.
The second launch replaced only `models/qwen3_tts/stages.py` with the
[candidate factory](https://github.com/sgl-project/sglang-omni/pull/6466).
Both launches enabled deterministic inference. With Ryan, seed 17, English,
a 96-token cap and the same sentence, we requested raw signed PCM16 from
`/v1/audio/speech`. We ran stream → single → single → stream, with one
unscored request followed by 16 warm requests each at 1, 2, 4, 8 and 16
clients for every block.

| HTTP mode | Samples per response | Distinct PCM digests in 160 warm responses, stock | With candidate |
|---|---:|---:|---:|
| Stream | 59,520 | 1 | 1 |
| Single response | 61,440 | 160 | 1 |

The streaming digest also matched across builds. The two modes have different
lengths, so this test compares repetitions **within** a mode. Another job
joined the GPU during startup of the second service. We exclude this
[pilot](audits/omni-pilot/) from latency and throughput comparisons. Replay
the first non-streaming block for each build to reproduce the
[regression](../registry/known-regressions/sglang-omni-vocoder.json).

```bash
pulsespec audit-tts --streams docs/audits/omni-pilot/a1-single1.jsonl --check-repeat
pulsespec audit-tts --streams docs/audits/omni-pilot/b1-single1.jsonl --check-repeat
```

The first command exits 1 with 79 mismatches relative to its first warm
request. The second exits 0. The [live runner](../scripts/bench_omni_streams.py)
adds two further launches for a full ABBA comparison. It checks for a
free device before each launch and rejects timings if it detects another
GPU process during a run. In the environment containing `sgl-omni`, point
`CANDIDATE` to a directory with a modified copy of the installed
`sglang_omni` package. Omit `--execute` to print the plan.

```bash
python scripts/bench_omni_streams.py --gpu 0 --model "$TTS_MODEL" \
  --candidate "$CANDIDATE" --out runs/omni-tts --execute
```

## Did speculation preserve the known law?

Each row summarizes three **separate** histograms at seeds 17, 41 and 97.
Each histogram contains 4,096 complete paths. The ranges show the minimum
and maximum Pearson p-values. All TV lower bounds were zero at the specified
levels. A zero lower bound does not bound the maximum possible drift.

| Engine and backend | Paths | Execution evidence over three seeds | Pearson p range |
|---|---:|---|---:|
| [Transformers 5.11.0](audits/hf/) CPU, AR | 2 tokens | 24,576 length-one target calls | 0.467–0.914 |
| Transformers assisted | 2 tokens | 12,288 length-two target calls | 0.514–0.646 |
| [vLLM 0.11.0](audits/vllm/) RTX 3090, AR | 2 tokens | control | 0.165–0.945 |
| vLLM n-gram | 2 tokens | 2,418 accepted / 12,288 proposed | 0.395–0.889 |
| [SGLang 1.0.1](audits/sglang/) A6000, AR | 2 tokens | control | 0.150–0.389 |
| SGLang n-gram | 2 tokens | 2,970 accepted / 24,576 reported proposal slots | 0.304–0.693 |
| [llama.cpp b13368](audits/llama.json) arm64 CPU, AR | 3 tokens | control | 0.174–0.805 |
| llama.cpp draft-simple | 3 tokens | 1,750 accepted / 12,288 proposed | 0.174–0.805 |
| llama.cpp ngram-simple | 3 tokens | 1,768 accepted / 7,558 proposed | 0.174–0.805 |

The two-token tests start from ABCDA with temperature 1 and α 0.0005
per arm. The three-token test uses temperature 2 and α 0.001/9. Early
llama.cpp trials with a two-token limit recorded zero draft proposals.
The final [runner](../scripts/bench_lut_llama.py) uses a three-token limit
and checks counter deltas. For each seed its three modes returned the same
histogram. They are paired observations. Do not count them as independent
replications. SGLang computes proposal slots from verification count and
the configured draft width. Acceptance rates across engines use different
denominators.

This is a versioned test, not a leaderboard. The vLLM 0.11.0 environment
was available for a fresh GPU replay. The older [0.22.1 draft-model
records](LUT.md#second-model-proposals-in-vllm-0221) remain separate.
The Transformers seed-17 histogram repeats an archived fixture and is counted
once. A non-rejection cannot rule out bugs on other workloads.

### Hybrid state

The [HF run](audits/ssm/hf.json) matched all 13 interventions in the
[slot-table program](audits/ssm/program.json). On SGLang 1.0.1, A6000 BF16,
both [AR](audits/ssm/sglang-ar.json) and [n-gram](audits/ssm/sglang-ngram.json)
generated `PXYRaTcE` for all four prompts. The n-gram histograms recorded
one round accepting one of two proposal slots and five accepting none for
each prompt. The observable category sequence survived these partial
commits. This leaves other state layouts and longer histories untested.

## Can later RVQ heads draft without training?

We reused the current hidden state to predict several residual depths, verified
them in a causal block, and cropped rejected KV before the next step. For each
configuration, the reference and verifier consumed the same upstream frame
inputs. The single-step control matched on all 96 frames in each configuration.
The table reports exact frames out of 96 at each verification width.

| Device · model · precision | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CPU · 1.7B · FP32](audits/rvq-cpu.json) | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| [A6000 · 1.7B · FP32](audits/rvq-a6000-float32.json) | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| [A6000 · 1.7B · BF16](audits/rvq-gpu.json) | 56 | 55 | 55 | 55 | 55 | 55 | 55 |
| [3090 · 0.6B · FP32](audits/rvq-3090-float32.json) | 96 | 96 | 96 | 96 | 96 | 96 | 96 |
| [3090 · 0.6B · BF16](audits/rvq-3090-bfloat16.json) | 46 | 46 | 46 | 46 | 46 | 46 | 47 |

Each device used its own CustomVoice model and PyTorch stack. Every prompt
was capped at 12 frames. The FP32 results are a useful control for the
implementation. They do not prove which kernel caused a BF16 mismatch.
No speed ratio is reported. The optional checked adapter runs a full serial
control and aborts on divergence. It is excluded from the default accelerator.
The upstream [training-free sampling experiment](https://github.com/sgl-project/sglang-omni/issues/3510)
and [trained-draft study](https://github.com/sgl-project/sglang-omni/issues/3583)
used different proposals, workloads and hardware.

## Streaming speech under queueing

One warmed faster-qwen3-tts 0.5.4 model, RTX 3090, 0.6B CustomVoice,
Ryan, seed 17, [first prompt](../examples/prompts.json), 8-frame chunks.
The HTTP harness serializes access with a lock, just as a single private
CUDA graph instance requires. Load took 5.99 s. The first request took
2,679 ms to first audio, including lazy graph capture. The 80 subsequent
requests had the same PCM digest. No playout gap was observed once playback
started. [Chunk arrivals](audits/fast-stream/streams.jsonl) · [Results](audits/fast-stream/result.json).

| Clients | Warm requests | TTFA p50 ms | p95 ms | p99 ms | RTF | Requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 315 | 348 | 348 | 0.409 | 0.727 |
| 2 | 16 | 1,719 | 1,808 | 1,808 | 0.808 | 0.714 |
| 4 | 16 | 4,569 | 4,710 | 4,710 | 1.541 | 0.703 |
| 8 | 16 | 9,990 | 10,537 | 10,537 | 2.652 | 0.704 |
| 16 | 16 | 10,801 | 20,905 | 20,905 | 3.506 | 0.729 |

Clients overlapped, model executions did not. With 16 requests per level
both tail percentiles select the largest observation. This is a queueing
diagnostic on a shared machine, without a speed claim or production SLO.

## Qwen3-Omni audio admission

The unmodified SGLang 1.0.1 wheel loaded both plugin hooks. The CPU
[cache replay](audits/plugin-cache.json) reproduced the earlier 1,442 → 721
selection and three exact reads. On one A6000 with 30 GiB of CPU weight
offload, the [native](audits/omni/native.jsonl) and [instrumented full](audits/omni/full.jsonl)
services matched on all seven answers and stop reasons. Both answered five
correctly. This checks integration without attributing differences in cold
startup or latency to compression.

The separate [CPU choice ranking](audits/qa-tetris.json) tested two
recordings at 50% and 25% retention. The middle-layer transition score
answered 4/7 and 3/7, compared with full 5/7. This uses only the first signal
of [AudioTETRIS](https://arxiv.org/abs/2610.13600). The
[deployment guide](SGLANG.md) describes the other controls. A separate
[packing regression](upstream/sglang-omni-audio.md) retains multiple
recording boundaries within one audio item.

### Seven-question deployment pilot

We ran six independent Full / selection / selection / Full blocks on
SGLang 1.0.1 with the same Qwen3-Omni-30B-A3B-Instruct checkpoint.
Each arm used a fresh process, one RTX A6000, BF16, 30 GiB of CPU weight
offload, disabled CUDA graphs, grouped follow-ups, enabled radix and
embedding caches, c1 and greedy decoding with a 16-token limit.
The [raw pilot](audits/race-pilot/) contains 24 launches and 168 requests.
These are repetitions of seven questions from **two development recordings**.
No request failed or hit its output cap.

| Policy | Kept audio tokens | Correct / 7 | Changed / 7 | TTFT p50 ms | p95 and p99 ms | Peak sampled MiB |
|---|---:|---:|---:|---:|---:|---:|
| Full, range across 12 launches | 7,286 | 5 | 0 | 2,994–3,439 | 3,102–3,626 | 43,317 |
| Uniform 50% | 3,643 | 5 | 1 | 3,190 / 3,208 | 3,273 / 3,406 | 42,999 |
| Uniform 25% | 1,823 | 3 | 3 | 3,275 / 3,030 | 3,420 / 3,088 | 42,967 |
| Triage 50% | 3,643 | 5 | 0 | 3,157 / 3,393 | 3,616 / 3,717 | 42,999 |
| Triage 25% | 1,823 | 4 | 3 | 3,147 / 3,110 | 3,259 / 3,182 | 42,967 |
| TETRIS signal 50% | 3,643 | 4 | 3 | 3,221 / 3,203 | 3,256 / 3,249 | 43,317 |
| TETRIS signal 25% | 1,823 | 3 | 3 | 3,216 / 3,149 | 3,465 / 3,261 | 42,967 |

Both repetitions gave the same answers within each policy. Changed
counts compare text and finish reason to the corresponding Full arm.
The latency pairs follow launch order. With seven observations p95 and
p99 both select the slowest response. Counts include the same clip
each time it occurs in a request. Per-clip rounding explains the extra
tokens at 25%.

Time to the healthy-server marker ranged from 108.36 to 170.25 seconds,
including polling. There was no separate audio primer in this pilot.
We sampled whole-device usage every 500 ms. The longest observed
interval was 711 ms. The reported peaks cover the client window, including
reserved cache memory. A smaller input budget does not imply a
proportional change in allocated memory. The two Full wall times in
one block differed by up to 10.74% of their mean. With that variability
we make no speed claim. See the [reproduction commands](AUDIO_BENCH.md#reproduce-the-seven-question-integration-pilot)
and [per-launch statistics](audits/summary.json).

## Reproduction

Run the offline checks on the reviewed release records.

```bash
python scripts/check_registry.py
python scripts/auditor_report.py
python scripts/evidence.py --check
python scripts/release.py --check
```

[Sampler commands](LUT.md) · [Slot-table export and speech traces](AUDITOR.md) · [Speech runners](SPEECH.md) · [SGLang setup](SGLANG.md) · [Collection plan](../refine-logs/EXPERIMENT_PLAN_20261227_174922.md)

All version comparisons refer to the specific installed packages. The
SGLang runs used PyTorch 2.15.0+cu132 with a kernel package tested by its
maintainers on CUDA 13.4. The engine emitted a compatibility warning. The
SGLang-Omni replay used that same PyTorch build, which differs from its
2.14.1 pin. Retain the versions with any reproduction.
