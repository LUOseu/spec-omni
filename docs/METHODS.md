# Reproduction guide

Run commands from the source root. The [results](RESULTS.md) are observations on fixed workloads, with no training, human annotations or task-quality labels. The release includes raw JSON and a SHA-256 manifest. Regeneration is a consistency check. Someone able to change both the records and the manifest could change the claims.

## Environments

Use isolated environments. The tested TTS and hybrid model adapters need different Transformers versions. The CUDA runs used Linux x86-64, Python 3.12, PyTorch 2.8.0+cu128 and Triton 3.4.0. Use the matching PyTorch CUDA index and torchaudio build for the local driver. Other cards on both hosts were in use. The reported jobs targeted a free GPU at launch. Host scheduling, shared power and memory traffic can affect wall times.

```bash
# Portable CLI and raw-data checks
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/evidence.py --check
(cd results && shasum -a 256 -c SHA256SUMS)
```

Read [the offline report](report.html) without executing any model code. Raw results are in [results](../results/). Use scratch paths for new runs. `python scripts/evidence.py` without `--check` rewrites the checksums, tables and HTML from the release set.

## Trace and law checks

`compare` joins requests by ID, checks the entire token sequence and stop reason, and reports the first disagreement per request. A missing suffix, missing partner, empty token list or ragged book grid cannot silently disappear through a zip. For timed records the summary uses the median and nearest-rank p95. Total speed is sum of reference milliseconds divided by sum of candidate milliseconds. A request at the deadline counts as a miss. Deadline success and trace identity are separate checks. An ID is an assertion by the caller that the prompt, preprocessing, target and sampling configuration match.

`law` uses Pearson's chi-square statistic on 1–128 predeclared categorical bins. Supply normalized probabilities, no fitted parameters, and independent path counts. Zero-probability observations fail directly. Expected counts under five in any active bin return insufficient data for the asymptotic test. The tool does not adjust for multiple tests. A small p-value is evidence against the reference under these assumptions. A large one is not proof of correctness.

In `demo` the first bit is fair and the target repeats it with probability 0.8. The draft repeats it with probability 0.2. After rejection the correct residual law is proportional to the positive part of target minus draft. Redrawing directly from the target instead yields 0.68 repeat probability. Both individual bits are still marginally fair. Testing complete paths distinguishes the laws. [20,000 simulated samples per method](../results/law.json) use a fixed Python RNG seed. This does not test a live production engine.

## Qwen3-TTS

Use the released [0.6B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) and [1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) CustomVoice directories with speech tokenizers. Runs used the matching ModelScope Qwen mirrors. Checkpoint SHA-256 values are in the greedy logs. The runner uses public prompts from this repo and no voice cloning.

```bash
python -m pip install torch==2.8.0 torchaudio==2.8.0
python -m pip install -e '.[tts]'
# Point SMALL and LARGE at the downloaded checkpoint directories.
python scripts/bench_tts.py --model "$SMALL" --out /tmp/tts06bf.json
python scripts/bench_tts.py --model "$SMALL" --dtype float32 --out /tmp/tts06fp.json
python scripts/bench_tts.py --model "$LARGE" --out /tmp/tts17bf.json
python scripts/replay_edit.py --model "$SMALL" --reference /tmp/tts06bf.json --out /tmp/cached.json
python scripts/bench_wave.py --model "$SMALL" --out /tmp/wave.json
```

- **Greedy.** SDPA, batch one, non-streaming text, both samplers disabled, repetition penalty 1.0, first 96 complete frames at most. Upstream returns complete codes one step after predicting cb0. Request 97 tokens to observe up to 96 frames. This diagnostic can repeat indefinitely without a cap. Do not equate exact repetition with speech quality. Separate FP32 and BF16 trajectories have different contexts.
- **Components.** On frames 1–12 of each utterance, replay the identical Talker hidden vector and cb0 embedding. Compare cached upstream, direct cached forward, captured serial and captured parallel sweeps. Rotate order and synchronize both sides of each wall-clock measurement. In a strictly causal deterministic map, each parallel sweep resolves at least one more leading position. A stable prefix of length 14 fixes the last residual. Check the final sequence with another sweep and test the original serial sequence in the parallel map independently. Query shape, cache usage and numerical kernels can change the map.
- **Interventions.** [Upstream](https://github.com/QwenLM/Qwen3-TTS/blob/main/qwen_tts/core/models/modeling_qwen3_tts.py) sums all 16 embeddings. Reconstruct the unmodified input exactly, then replace one code with its value from frame i−1. Hold other codes fixed, including later residuals. Use an 18-row full-prefix replay with one original, one no-op and 16 alternatives. Measure allowed next-step logits after the same suppression, including EOS. TV is half the L1 distance between the softmax vectors. Count flips only on changed IDs. These are dependent within-utterance interventions. The direct effect does not estimate the effect of resampling all descendants.
- **Cached control.** The extra cb1/cb15 probe appends each alternative to the actual live attention cache, crops it and finally evaluates the original step. Require exact no-op logits and full unmodified trajectory parity. This tests query shape one. Use the cached count when discussing the actual serial path.
- **Timing.** Three upstream/graph repeats per prompt, alternating order. Greedy timing covers prepared input IDs through code generation. Graph setup is logged separately. The sampled test times the public CustomVoice method, tokenizer through waveform, after warm-up with hooks on both sides, excluding file I/O. It resets seeds 0, 1, 2 before each pair member. Both samplers use temperature 0.9, top-k 50 and top-p 1.0, with outer repetition penalty 1.05. Code, float waveform and final CUDA RNG hashes must all match to publish a ratio. The comparison is with stock qwen-tts 0.1.1 on this host. It does not measure concurrent serving, streaming TTFA or other optimized implementations.

The first waveform run warmed each path on five frames. The repeat adds a longer warm-up per path, records the checkpoint and codec hashes, captures the actual last generated ID, and verifies EOS. The current waveform runner follows the repeat protocol. The same 24 prompt/seed pairs were reused. The earlier greedy records compare complete returned code arrays and store a last prediction only for the reference trace. They do not independently verify every timed stop decision.

Each sampled comparison depends on the device, library versions and RNG implementation. Warm-up draws are isolated during first capture. The single-stream adapter is intended only for the pinned upstream preset. It does not implement custom logits processors. Recheck hashes on each new deployment.

## Recurrent state

```bash
python -m pip install -e .
# With a matching torch build for each platform
python scripts/bench_gdn.py --device cpu --out /tmp/cpu.json
python scripts/bench_gdn.py --device npu --out /tmp/npu.json
python scripts/bench_gdn.py --device cuda --bench --out /tmp/strict.json
python scripts/bench_gdn.py --device cuda --bench --allow-fusion --out /tmp/fused.json
```

For state S in value × key order, decay a and write gate b, compute D = aS, u = b(v − Dk), S′ = D + ukᵀ and y = S′q. The input already contains normalized keys and scaled queries when needed. The read-only verifier emits every output. A later commit receives one accepted length per row. The three kernel strategies are

| Strategy | Additional persistent state for T steps | Commit |
|---|---|---|
| snapshots | T × V × K FP32 per head | copy selected matrix |
| replay | none | regenerate the accepted prefix |
| journal | T × V FP32 per head | apply cached u vectors in order |

All keep the initial state, block inputs and outputs alive. Counts exclude temporary registers, allocator overhead, projection storage and other layers. The snapshot baseline copies into a stable state address. A pointer-swap backend could cost less. The journal and replay are small independent variants motivated by [ReplaySSM](https://arxiv.org/abs/2610.13778). No performance comparison against that implementation is implied.

Conformance uses seeds 0–2, cuts 0–8 in the same batch, 2 heads, V=37 and K=64. Hash FP32 inputs and a CPU FP64 recurrence rounded to FP32 before comparing devices. The absolute numeric gate is 1e-4. The archived conformance checks always ran with fusion off. The fusion toggle applied to the timed cases and changing-input streams. The current runner also applies it to conformance and records the setting. CUDA stress tests vary inputs and cuts for 64 rounds per seed and input dtype. For the default path, require zero maximum numerical difference vs snapshots at every round. The `--allow-fusion` ablation logs mismatches separately even if the absolute gate passes. It changes Triton's `enable_fp_fusion` for both kernels. These results concern floating-point values, not the signs of zeros.

Kernel timing uses seed 17, 32 heads, V=K=128, FP32 inputs and state, batches 1/8/32, lengths 4/8/16 and zero/half/full acceptance. Reuse fixed buffers and the same inputs while advancing state. Capture two kernels per strategy in CUDA graphs. Rotate strategy order over 15 measurements of 40 replays each. CUDA events exclude public API input validation and its bounds-check synchronization. Compare medians within each shape before summarizing across shapes. No model or sampling overhead enters this timing.

## Ora policy and FSQ

The [policy](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713) and [codec implementation](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/ora/models/tokenizers/fsq) are pinned. The FSQ script downloads four hash-verified Python modules and the verified codec when asked, then executes them in the current process. Review those sources first. The model data is loaded with `weights_only=True`. No 9B checkpoint is necessary for the codec probes.

```bash
python -m pip install -e .
python experiments/ora/bench_ora.py --download --out /tmp/ora.json
python experiments/ora/check_codec.py --device cuda --out /tmp/codec.json
# For the policy install Transformers separately from qwen-tts.
python -m pip install 'transformers==5.11.0' 'accelerate==1.12.0' 'torch==2.8.0'
python experiments/ora/bench_policy.py --model "$ORA_BF16" --out /tmp/policy.json
```

**FSQ.** Use 32 linearly interpolated chunks per seed, normalized motion endpoints in [−0.5, 0.5] and grippers in [0, 1]. These are synthetic inputs, not measured poses. Encode five slots of four base-eight digits. Change exactly one digit by ±1 wherever legal. Also log adjacent integer IDs across a carry, a uniformly selected different ID, and an unchanged control per slot. Hold batch shape and row position fixed. For each of five output steps, report RMS over 18 normalized motion channels, plus the maximum absolute gripper change over both arms and all steps. Values are not physical distances.

**Policy.** Use the Transformers BF16 decoder and full language head, SDPA and PyTorch fallback without Flash Linear Attention or causal-conv1d. No engine-specific optimizations. Use one fixed 40-ID prefix per seed from the first eight synthetic chunks and five supplied IDs from the ninth. Promote recurrent state to FP32 after prefill for every arm. The prefix contains no real instruction or visual observation. It is intentionally a decoder stress fixture. It can produce repetitive, out-of-domain predictions.

- For each history, compare partial cuts 0–4 followed by the same correction input from the next chunk against serial decoding of just the accepted prefix. Full acceptance is also logged. `crop_only` commits the whole replay block then crops KV. `stock_crop` uses stock block forward and crop. Compare the next full-vocabulary softmax distributions.
- Separately compare the 5 next-token outputs of a full supplied block on each history, taking the top score within the 4,096 action rows of the full head. Three histories yield 15 unique positions. Five repeated timings are not extra independent decisions.
- Warm each method then rotate order over five repeats. Wall times include decoder, full head, Python adapter work and commit, excluding initial cache copy and prefill. The stock path cannot roll back by itself. The prototype retains convolution inputs, branches dynamic attention KV by concatenation and intercepts the chunk GDN call. Serial vs block can differ numerically even with correct rollback. Never issue physical commands from this lab.

## Ascend diagnostics

Tested with Python 3.10, torch 2.1.0, torch_npu 2.1.0.post3 and CANN 8.0.RC2 on 910B3. Use a configured torch_npu environment and preserve its Python path. Install the project without extras, then fetch the codec as above. Native multi-head attention [falls back to CPU](../results/ascend-runtime.txt) on this stack. The precision experiment concerns outputs only.

```bash
python scripts/gelu_probe.py --device npu
python experiments/ora/codec_ops.py --device npu --out /tmp/ops.json
python experiments/ora/check_codec.py --device npu --out /tmp/default.json
python experiments/ora/check_codec.py --device npu --keep-dtype --out /tmp/keep.json
python experiments/ora/check_codec.py --device npu --erf --out /tmp/erf.json
```

Feed each operator the same CPU activations. Test the largest observed discrepancy independently on a fixed grid against Python math.erf. Compare whole-codec IDs on identical action inputs and decoder error on identical CPU codes. The scoped `explicit_gelu` context changes only exact GELU modules. Native tanh approximations explicitly requested by other models are left unchanged.

## Auditor release checks

The [current guide](AUDITOR.md) separates paired traces, known laws,
slot-table observations and PCM arrival traces. Optional GPU and model
dependencies stay isolated. The original 0.1 and 0.2 reports remain
reproducible through their own closed manifests. The [experiment
archive](../experiments/) retains the independent Ora and policy scripts.

```bash
python -m pip install -e '.[test,ws,gguf]'
pulsespec self-test
python scripts/check_registry.py
python scripts/auditor_report.py
python scripts/evidence.py --check
python scripts/release.py --check
python -m pytest -q
```
