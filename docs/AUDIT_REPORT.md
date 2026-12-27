# PulseSpec engine audit · December 2026

[中文摘要](#中文摘要) · [离线交互报告](auditor.html) · [Raw records](audits/) · [Computed summary](audits/summary.json) · [Provenance](audits/provenance.json) · [Repeat the probes](#reproduction)

**Two different sampling errors can look like voice drift.** In
faster-qwen3-tts the nucleus filter could discard a required token, and a
captured residual predictor could keep sampling during a greedy request.
Neither finding diagnoses the speaker-similarity report for the 1.7B Base
checkpoint. That requires an independent voice-cloning evaluation.

## 中文摘要

- 在 faster-qwen3-tts 中定位到两个可独立复现的采样问题。一个丢掉让累计概率达到 top-p 阈值的词元，另一个在用户关闭采样后仍使用带采样的残差图。已分别提报 [#157](https://github.com/andimarafioti/faster-qwen3-tts/pull/157) 和 [#158](https://github.com/andimarafioti/faster-qwen3-tts/pull/158)。两份补丁分别测试。
- SGLang-Omni 在同一段 13 帧码本上重复 10 次，得到 10 份不同 PCM。复验上游 [#6466](https://github.com/sgl-project/sglang-omni/pull/6466) 后，6 种长度的重复结果各自一致。4 次独立服务启动的交叉实验中，非流式的 320 份不同 PCM 收敛到 1 份。流式输出保持一致，16 并发时两版仍会卡顿。
- 四种引擎的查表模型检验均未拒绝各自的目标路径分布。统计结果只覆盖表中的版本和输入，不授予引擎整体无损认证。
- 免训练残差验证在两张 NVIDIA 卡的 FP32 对照上逐帧匹配，BF16 下均发生分叉。没有据此前向次数推算速度，也没有把该路径设为默认。
- [MMAU test-mini 实测](#mmau-test-mini-on-a-single-gpu)覆盖 904 条录音和 1,000 题。单张 RTX A6000 加 30 GiB CPU 卸载，完整音频两轮均为 775 分。保留一半时 TETRIS 前置信号为 767 / 768，保留四分之一时 Triage 为 731 / 731。即使两次完整音频总分相同，也有 4 道题换了选项。没有一种压缩策略保持全部答案不变。
- [较长录音多轮测试](#longer-multi-question-recordings)覆盖 16 条录音和 50 题，首问和追问分开统计。50% Triage 和完整音频两轮均为 46/50，每轮都丢掉一道原本答对的题，又改对了另一道。服务实测最高达到 16 条不同录音的并发请求。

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
pulsespec audit-tts --streams docs/audits/omni-speech/a1/single1.jsonl --check-repeat
pulsespec audit-tts --streams docs/audits/omni-speech/b1/single1.jsonl --check-repeat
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

### Four fresh launches, same PCM test

We repeated the workload in [A1](audits/omni-speech/a1/),
[B1](audits/omni-speech/b1/), [B2](audits/omni-speech/b2/),
[A2](audits/omni-speech/a2/) order. A is stock 0.3.0. B changes only the
factory in [PR 6466](https://github.com/sgl-project/sglang-omni/pull/6466).
No other GPU process was observed. The longest sample interval was 1.53 s.
The [source hashes and workload](audits/omni-speech/plan.json) are recorded.
Each process ran a server warmup, one client primer per mode, then four
measurement blocks as in the pilot. The first request of each block stays
separate. That leaves **1,280 warm HTTP requests** across the four launches.

| Launch | Server ready s | Reported warmup s | First stream TTFA ms | First single TTFA ms | Peak sampled MiB |
|---|---:|---:|---:|---:|---:|
| A1 | 51.87 | 3.9 | 131 | 1,705 | 42,519 |
| B1 | 38.99 | 4.4 | 126 | 1,624 | 42,515 |
| B2 | 39.97 | 5.1 | 145 | 1,625 | 42,519 |
| A2 | 38.85 | 3.6 | 127 | 1,625 | 42,519 |

Ready time is the service's reported elapsed time, including warmup.
The first request columns use the client primers. The first process on
the machine may pay a different file cache or kernel setup cost.

**All 320 non-streaming warm responses on stock had different digests.**
The candidate returned one digest across all 320. The 640 streaming
responses shared a single digest across both builds. A PCM match does
not identify the sequence of codec IDs.

Each cell below pools 64 warm observations. TTFA is p50 / p95 / p99 in
milliseconds. RTF is request duration divided by audio duration across
the cohort. Throughput divides completions by elapsed client windows.

| Mode | Clients | A TTFA | B TTFA | A / B RTF | A / B requests per s |
|---|---:|---:|---:|---:|---:|
| Stream | 1 | 132 / 136 / 140 | 132 / 136 / 137 | 0.610 / 0.611 | 0.661 / 0.660 |
| Stream | 2 | 183 / 194 / 200 | 185 / 194 / 202 | 0.634 / 0.635 | 1.271 / 1.271 |
| Stream | 4 | 200 / 220 / 236 | 202 / 223 / 236 | 0.643 / 0.644 | 2.508 / 2.502 |
| Stream | 8 | 229 / 280 / 287 | 230 / 282 / 289 | 0.663 / 0.663 | 4.858 / 4.859 |
| Stream | 16 | 332 / 439 / 448 | 333 / 441 / 456 | 0.713 / 0.713 | 8.988 / 8.982 |
| Single | 1 | 1,545 / 1,559 / 1,560 | 1,543 / 1,546 / 1,547 | 0.605 / 0.603 | 0.646 / 0.648 |
| Single | 2 | 1,624 / 1,638 / 1,640 | 1,622 / 1,629 / 1,630 | 0.635 / 0.634 | 1.230 / 1.233 |
| Single | 4 | 1,650 / 1,656 / 1,658 | 1,650 / 1,657 / 1,660 | 0.645 / 0.645 | 2.421 / 2.421 |
| Single | 8 | 1,718 / 1,777 / 1,779 | 1,717 / 1,776 / 1,779 | 0.673 / 0.669 | 4.622 / 4.641 |
| Single | 16 | 1,823 / 1,865 / 1,868 | 1,797 / 1,864 / 1,871 | 0.695 / 0.693 | 8.523 / 8.530 |

At 16 streaming clients, throughput differed by 0.07% between A and B.
The range of the four A block rates divided by their median was 1.21%.
The shared-GPU pilot slowdown did not recur here. This short, fixed-input
test cannot rule out costs on other workloads or models.

**Faster-than-realtime synthesis can still underrun.** Starting playback
at the first sample left a gap in every streaming response, on both builds.
In an exploratory replay, adding 100 ms before playback removed all gaps
at 1–8 clients. At 16 clients all 64 streams per build still stalled.
The single-response mode had no measured gaps once playback started. It
delivered the first sample much later. These are client arrival times.
No audio hardware or network outside loopback was measured.

```bash
pulsespec audit-tts --streams docs/audits/omni-speech/b1/stream1.jsonl \
  --check-repeat --buffer-ms 100 --max-stall-rate 0
```

This exits 1 on the stall gate even with consistent PCM.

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

The two-token tests start from ABCDA on SGLang and vLLM and A on
Transformers. All end on A, so the lookup law is identical. Temperature
is 1 and α is 0.0005 per arm. The three-token test uses temperature 2 and α 0.001/9. Early
llama.cpp trials with a two-token limit recorded zero draft proposals.
The final [runner](../scripts/bench_lut_llama.py) uses a three-token limit
and checks counter deltas. For each seed its three modes returned the same
histogram. They are paired observations. Do not count them as independent
replications. SGLang computes proposal slots from verification count and
the configured draft width. Acceptance rates across engines use different
denominators.

We also ran [vLLM 0.36.0 on an A6000](audits/vllm-current/) with
PyTorch 2.14.0+cu130 and Transformers 5.19.0. Two earlier attempts failed
during warmup before generation. The [eight-token fixture](LUT.md#eight-token-control)
splits each original symbol into two equiprobable IDs. We test the 64
two-token paths and their 16-bin projection at α = 0.00025 each.
The projection uses the same draws. These six histograms account for
24,576 additional paths.

| Mode | Seed | Verified proposals | Accepted | p, 64 paths | p, 16 bins |
|---|---:|---:|---:|---:|---:|
| AR | 17 | 0 | 0 | 0.871 | 0.734 |
| AR | 41 | 0 | 0 | 0.807 | 0.938 |
| AR | 97 | 0 | 0 | 0.895 | 0.191 |
| n-gram | 17 | 4,096 | 961 | 0.805 | 0.732 |
| n-gram | 41 | 4,096 | 974 | 0.742 | 0.906 |
| n-gram | 97 | 4,096 | 908 | 0.976 | 0.669 |

The vLLM 0.11.0 environment was available for a separate GPU replay. The older [0.22.1 draft-model
records](LUT.md#second-model-proposals-in-vllm-0221) remain separate.
The Transformers seed-17 histogram repeats an archived fixture and is counted
once. A non-rejection cannot rule out bugs on other workloads.

### Processor and two-proposal controls

We collected a [second set](audits/hf-contracts/) on CPU with Transformers
5.11.0 and PyTorch 2.8.0. Each of eight cases has three seeds and two arms
of 4,096 paths, for 196,608 draws. The [runner](../scripts/bench_lut_hf.py)
derives separate RNG seeds for every histogram. All 98,304 assisted
requests showed a first target query longer than the prompt. The RNG case
verified two draft positions in the first call. Other cases verified one.
The table gives the range over six separate histograms per case.

| Case | Intervention | Pearson p range | Largest empirical TV |
|---|---|---:|---:|
| Residual | Same four-token rejection fixture | 0.186–0.958 | 0.0315 |
| Presence | Custom processor on generated IDs only | 0.0156–0.901 | 0.0269 |
| Repetition | Native penalty 1.8 including prompt | 0.0698–0.925 | 0.0234 |
| Min tokens | Prevent EOS D for the first two positions | 0.0488–0.923 | 0.0235 |
| Stop | EOS C, including an empty stopped path | 0.0460–0.944 | 0.0285 |
| Grammar | Prefix callback permits AB then CD, one token from each | 0.182–0.784 | 0.0141 |
| Thinking boundary | Custom processor forces D after one token | 0.0350–0.935 | 0.0201 |
| RNG | Two proposals, three target tokens, temperature 2 | 0.0725–0.9998 | 0.0544 |

At α = 0.001 / 48, no histogram rejected its law and every TV lower
bound was zero. The two custom processors exercise the verification
interface. They do not measure native reasoning or presence controls in a
production API. Heterogeneous vocabulary and tree padding require separate
engine instrumentation. Run the full CPU set in the LUT environment.

```bash
python scripts/bench_lut_hf.py --out runs/hf-contracts
```

### Hybrid state

The [HF run](audits/ssm/hf.json) matched all 13 interventions in the
[slot-table program](audits/ssm/program.json). On SGLang 1.0.1, A6000 BF16,
both [AR](audits/ssm/sglang-ar.json) and [n-gram](audits/ssm/sglang-ngram.json)
generated `PXYRaTcE` for all four prompts. The n-gram histograms recorded
one round accepting one of two proposal slots and five accepting none for
each prompt. The observable category sequence survived these partial
commits. This leaves other state layouts and longer histories untested.

On vLLM 0.36.0 the [AR](audits/ssm/vllm-ar.json) and
[n-gram](audits/ssm/vllm-ngram.json) paths also returned the expected
eight symbols for all four prompts. The n-gram run proposed 48 tokens in
24 rounds and accepted four. Two rounds accepted only the first proposal.
The [runner](../scripts/bench_ssm_vllm.py) subtracts the maximum possible
number of short rounds from the count of first-only acceptances.
Here every round proposed two. Both runs used eager BF16 with prefix
caching disabled and one active sequence. This test observes the output
of a real Qwen3.5 architecture with constructed weights. It cannot certify
an arbitrary recurrent model or a different serving configuration.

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

### Can a mismatch reach the next frame?

On the A6000 with 1.7B CustomVoice and the 3090 with 0.6B CustomVoice, we repeated the eight capped prompts
with the segmented outer decoder, generating each utterance independently.
The control ran every residual step serially inside a graph. Every other
run checked the proposed codes against a full serial decode before returning
each frame. The first uncommitted disagreement aborted that utterance.

| Device and precision | Exact serial controls | Exact checked runs | Blocked before returning a wrong ID |
|---|---:|---:|---:|
| [A6000 FP32](audits/segmented/float32.json) | 8/8 | 56/56 | 0/56 |
| [A6000 BF16](audits/segmented/bfloat16.json) | 8/8 | 0/56 | 56/56 |
| [3090 FP32](audits/segmented/3090-float32.json) | 8/8 | 56/56 | 0/56 |
| [3090 BF16](audits/segmented/3090-bfloat16.json) | 8/8 | 0/56 | 56/56 |

For each BF16 prompt the first mismatch was the same at all seven widths.
On prompt 0 it was frame 3, book 12, ID 659 versus 1343 on the A6000,
and frame 7, book 6, ID 192 versus 1244 on the 3090. The independent
frame replay reproduced every blocked position and pair of IDs. The
[replay validator](../scripts/auditor_report.py) checks those correspondences
and verifies that no blocked run supplied a continuation. Testing seven
widths on the same prompt does not yield seven independent prompts.

Two preliminary BF16 launches stopped during CUDA graph capture. The first
warning pointed to [destruction of an executable graph](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/cuda/CUDAGraph.cpp#L296).
The final projection callback retained its owner, so cyclic garbage collection
could destroy an old graph during the next capture. After retaining just the
normalization layer, the BF16 sweep completed. The A6000 FP32 run preceded the
lifetime correction. Another job joined the A6000 during the BF16 run.
This comparison measures IDs only. The [runner](SPEECH.md) uses
`--segmented-check` for these extra controls.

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

### Processor cache identity

We found a key collision in **the first PulseSpec vLLM-Omni adapter**.
The [cached Qwen processor](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/model_executor/models/qwen2_5_omni/qwen2_5_omni_thinker.py)
reads the request's media hashes directly. Our original hook only covered
the processor method used on the uncached path. With caching enabled, an
explicit media ID could therefore survive unchanged across different
selectors and budgets. The fix scopes the request's hash computation to a
private copy before either lookup path runs.

The [live processor test](../scripts/check_vllm_audio.py) used vLLM and
vLLM-Omni 0.34.0, PyTorch 2.14.0+cu130 and Transformers 5.19.0 with CUDA
devices hidden. We loaded the plugin through its installed entry point.
We supplied the SHA-256 of each WAV as a caller media ID and alternated the
two integration recordings twice. Each configuration used a fresh process
and a real `MultiModalProcessorOnlyCache`. We bound the installed Thinker
position methods to its configuration without loading distributed weights.

| Eight configurations, two recordings | Distinct downstream keys | Isolated pairs | Cache hits / calls |
|---|---:|---:|---:|
| [Previous adapter](audits/processor-before/) | 2 | 0 / 28 | 16 / 32 |
| [Corrected adapter](audits/processor-after/) | 16 | 28 / 28 | 16 / 32 |

The configurations were native, full, and Uniform, Triage and the TETRIS
signal at 50% and 25%. Input spans of 1,442 and 740 audio tokens shortened
to 721 and 370 at 50%, then 361 and 185 at 25%. Every observed M-RoPE
sequence matched the admitted prompt length. Each repeat hit its local
processor cache. Comparing identifiers across separate processes demonstrates
aliasing potential. It does not show shared KV corruption or incorrect
generated answers. See the [replay commands](../plugins/vllm-omni/README.md#check-the-live-processor-on-cpu)
and [portable regression](../registry/known-regressions/pulsespec-vllm-cache.json).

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

### MMAU test-mini on a single GPU

On 1,000 questions from 904 recordings, keeping half of the audio tokens
with the TETRIS signal gave the closest observed total to Full among the
three selectors. **It still lost 44 answers that Full got right in each
pass.** The first pass also recovered 36 errors. A net change of eight
answers hides 80 transitions between right and wrong.

[Raw launches](audits/mmau-matrix/) · [All client cohorts as CSV](audio-results.csv) · [Interactive results in Chinese](auditor.html) · [Protocol](AUDIO_BENCH.md#single-gpu-qa-matrix)

Each pair below gives the forward and reverse passes in chronological
order. We compare each compressed run to Full in that pass. “Changed”
counts a different response or stop reason, even when both answers were
wrong. Full compares against the first Full run. The two repeated Full
runs differ on **four questions**, despite identical totals. One answer
was lost and one recovered. Two wrong choices changed to other wrong choices.

| Policy | Audio tokens | Correct / 1,000 | Changed | Lost | Recovered | Different across repeats |
|---|---:|---:|---:|---:|---:|---:|
| Full | 186,325 | 775 / 775 | 0 / 4 | 0 / 1 | 0 / 1 | 4 |
| Uniform 50% | 93,305 | 763 / 763 | 94 / 95 | 40 / 41 | 28 / 29 | 0 |
| Triage 50% | 93,305 | 757 / 757 | 77 / 78 | 38 / 39 | 20 / 21 | 0 |
| TETRIS signal 50% | 93,305 | 767 / 768 | 107 / 108 | 44 / 44 | 36 / 37 | 1 |
| Uniform 25% | 47,030 | 704 / 704 | 190 / 189 | 110 / 109 | 39 / 38 | 0 |
| Triage 25% | 47,030 | 731 / 731 | 144 / 143 | 76 / 76 | 32 / 32 | 1 |
| TETRIS signal 25% | 47,030 | 715 / 715 | 192 / 193 | 105 / 105 | 45 / 45 | 0 |

At 25% retention Triage had the highest measured total among selectors.
On the speech subset its two runs both scored 227/333, compared with
198/333 for Uniform, 211/333 for the transition signal and 248/333 for
Full. No policy preserved all answers. Triage uses a published linear
prior. TETRIS here uses only the intermediate audio encoder signal,
without decoder pruning. The budget controller remains experimental.

For the first 50% TETRIS run the paired accuracy change was −0.8 percentage
points, with a 95% recording-level bootstrap interval of −2.69 to +0.99.
For 25% Triage it was −4.4 points, interval −6.37 to −2.38. These are
descriptive intervals from 1,000 resamples of whole recordings per pair,
without correction for selecting among policies. Repeated passes use the
same items. We neither pool them nor infer an accuracy tie from an interval
containing zero. Counts are for our letter-only prompt and exact parser on
the [pinned export](audits/mmau-manifest.json). They are not official
leaderboard scores.

**Serving conditions.** One RTX A6000 per launch, 30 GiB CPU weight
offload, Qwen3-Omni-30B-A3B-Instruct, SGLang 1.0.1, BF16, eager generation,
temperature 0 and a 16-token limit. There were 15 fresh servers and
17,513 successful requests, including warmup and the concurrency tests.
No request hit the output limit. Each Full serial control matched native
on the same 48 cold-cache questions. Each client sweep used a balanced
48-recording subset at 1, 2, 4, 8 and 16 clients. All 14 instrumented
launches reached 16 overlapping requests for distinct recordings. This
is the highest tested load. The separate quality pass used 16 clients
and kept repeat questions for a recording serial.

| Quality pass | TTFT p50 / p95 / p99 ms, first | TTFT p50 / p95 / p99 ms, second | Sampled peak MiB, first / second |
|---|---:|---:|---:|
| Full | 3,976 / 5,853 / 8,325 | 3,519 / 5,155 / 5,262 | gap / 43,705 |
| Uniform 50% | 3,640 / 3,843 / 3,922 | 3,403 / 3,560 / 3,669 | 43,719 / 43,753 |
| Triage 50% | 3,574 / 3,791 / 3,828 | 3,451 / 3,791 / 3,841 | 43,681 / 43,697 |
| TETRIS signal 50% | 3,654 / 3,835 / 3,883 | 3,642 / 3,841 / 3,887 | 43,675 / 43,677 |
| Uniform 25% | 3,590 / 3,763 / 5,287 | 3,379 / 3,471 / 3,582 | 43,457 / 43,461 |
| Triage 25% | 3,607 / 3,733 / 3,763 | 3,629 / 3,765 / 4,973 | 43,483 / 43,459 |
| TETRIS signal 25% | 3,542 / 3,722 / 3,835 | 3,622 / 3,740 / 3,788 | 43,485 / 43,485 |

The 96 follow-ups in the first Full quality pass reported 18,158 cached
prompt tokens out of 24,018. This includes text. Cache flushes separate
cohorts. Whole-device memory includes preallocated KV capacity. Startup
to the healthy marker ranged from 96.0 to 294.1 s. The CSV separates
startup, primer, concurrency levels and quality. Peaks are withheld when
device sampling had a gap over 2.5 s, including 6.79 s during the first
Full quality run. No foreign GPU worker was observed in the accepted
launches. Host bandwidth was shared, and there were periods without
device samples. The two Full client windows took 387.02 and 346.48 s,
an 11.05% difference relative to their mean. These timings do not establish
a speedup.

### Longer multi-question recordings

The [reconstructed RACE subset](AUDIO_DATA.md#the-race-split-is-reconstructed)
uses 16 recordings totaling 1,377 seconds. We excluded the two development
recordings, primed on two others and tested the remaining 50 questions.
The [20-recording inventory](audits/race-manifest.json) comes from individual
article metadata. The published index and WAV paths disagree. The
exclusions reduce the risk of overlap with the Triage prior fit. Exact
independence from its training set is unknown.

**Matching scores hid different answers here too.** At half the audio
budget, Triage and Full both scored 46/50, twice. Triage lost one correct
answer and recovered a different one each time. At 25%, Triage lost seven
and recovered one per run. TETRIS at 25% changed six responses between
its own two passes, the largest repeat difference in this test.

| Policy | Audio tokens | Correct / 50 | Changed vs Full | Lost | Recovered | Different across repeats |
|---|---:|---:|---:|---:|---:|---:|
| Full | 55,501 | 46 / 46 | 0 / 0 | 0 / 0 | 0 / 0 | 0 |
| Uniform 50% | 27,766 | 44 / 45 | 4 / 3 | 3 / 2 | 1 / 1 | 1 |
| Triage 50% | 27,766 | 46 / 46 | 2 / 2 | 1 / 1 | 1 / 1 | 0 |
| TETRIS signal 50% | 27,766 | 44 / 43 | 6 / 7 | 4 / 5 | 2 / 2 | 1 |
| Uniform 25% | 13,892 | 35 / 35 | 11 / 11 | 11 / 11 | 0 / 0 | 1 |
| Triage 25% | 13,892 | 40 / 40 | 8 / 8 | 7 / 7 | 1 / 1 | 0 |
| TETRIS signal 25% | 13,892 | 36 / 33 | 12 / 13 | 11 / 13 | 1 / 0 | 6 |

The [completed sweep](audits/race-matrix/) used one A6000 with the same
engine, CPU offload, cache policy and order as MMAU. There were 1,866
HTTP requests across 15 fresh launches. The c1 controls matched native
on the first question of every recording. Each policy reached 16 overlapping
client requests for 16 distinct recordings. We did not search for an OOM
threshold or an engine capacity limit. Deployment-to-ready time ranged
from 110.0 to 238.7 seconds. No foreign GPU worker was observed in the
accepted launches. The maximum device sampling interval was 1.037 s.

| Quality pass | TTFT p50 / p95 / p99 ms, first | TTFT p50 / p95 / p99 ms, second | Sampled peak MiB, first / second |
|---|---:|---:|---:|
| Full | 3,053 / 9,820 / 11,429 | 3,088 / 11,433 / 11,520 | 43,741 / 43,579 |
| Uniform 50% | 3,011 / 8,734 / 8,756 | 3,053 / 7,618 / 7,752 | 43,453 / 43,579 |
| Triage 50% | 2,987 / 8,579 / 8,676 | 3,048 / 8,855 / 8,926 | 43,577 / 43,587 |
| TETRIS signal 50% | 2,938 / 7,333 / 8,751 | 3,052 / 8,763 / 8,834 | 43,533 / 43,593 |
| Uniform 25% | 3,065 / 6,061 / 6,104 | 3,029 / 6,315 / 7,769 | 43,407 / 43,407 |
| Triage 25% | 3,105 / 7,181 / 7,373 | 3,061 / 6,920 / 7,008 | 43,449 / 43,459 |
| TETRIS signal 25% | 2,953 / 5,676 / 6,989 | 3,027 / 5,714 / 5,754 | 43,771 / 43,327 |

For the 34 follow-ups, the server reported 37,780 cached prompt tokens out
of 39,944 for Full, 18,992 of 21,156 at 50%, and 9,593 of 11,757 at 25%
in each pass. The first Full pass reported just 44 of 18,896 prompt
tokens cached across 16 first questions. These totals include text.
They do not prove equality of stored KV tensors. The Full client windows
took 31.58 and 32.05 seconds. With 50 questions, p99 selects a single
observation. Use the [per-cohort CSV](audio-results.csv) to separate
the first-question curve from the grouped workload.

Other launches stopped when the GPU became occupied. No interrupted
attempt or partial series contributed to the tables. In particular,
two [incomplete series](audits/race-incomplete.json) had already measured
45/50 at Uniform 50%, compared with 44 and 45 here. That file retains the
completed answer sets and original file digests only. Never combine these
runs across devices or select the fastest one.

## Independent evidence check

A [read-only review](../refine-logs/EXPERIMENT_AUDIT.md) recomputed all
218 records and verified the CSV, dashboard and registry. The review
retained two cautions. Some early source types and weight digests are
retrospective. The workloads do not establish perceptual quality or
production performance. No independent GPU replication was performed.

## Reproduction

Run all offline checks on the reviewed records with Python 3.10 or later.

```bash
python -S scripts/reproduce_audit.py
```

Open [the Chinese dashboard](auditor.html) locally to replay the recorded
packet arrivals at other initial delays, compare audio policies and inspect
all 48 processor histograms. It requires JavaScript and no network access.
The HTML embeds the measurement summary digest. Regenerate it with
`python scripts/audit_dashboard.py --write` after reviewing new records.

The [live collection guide](REPRODUCTION.md) describes the optional engine
profile. The [provenance index](audits/provenance.json) maps every recorded
input to its reference type and digest. [Checkpoint hashes](audits/checkpoints.json)
include both measurements bundled in raw files and later checks on the
staged files. The latter cannot prove what was resident at an earlier time.
The [pilot summary](audits/summary.json) retains first-question and follow-up
metrics, throughput, and paired bootstrap intervals over two recordings.
Two clusters are too few to support population estimates.

[Sampler commands](LUT.md) · [Slot-table export and speech traces](AUDITOR.md) · [Speech runners](SPEECH.md) · [SGLang setup](SGLANG.md) · [Collection plan](../refine-logs/EXPERIMENT_PLAN_20261227_174922.md)

All version comparisons refer to the specific installed packages. The
SGLang runs used PyTorch 2.15.0+cu132 with a kernel package tested by its
maintainers on CUDA 13.4. The engine emitted a compatibility warning. The
SGLang-Omni replay used that same PyTorch build, which differs from its
2.14.1 pin. Retain the versions with any reproduction.
