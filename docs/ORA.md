# Ora on Ampere — a replay laboratory

The [policy](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713)
and [six-layer drafter](https://huggingface.co/Amazon-FAR/Ora-DFlash2-BF16/tree/edc254f2a90b2c44d5eaeb570988ac6c915742d4)
are unquantized BF16 releases. Use separate environments for Ora and TTS.
The native [loading guide](https://huggingface.co/Amazon-FAR/Ora-DFlash2-BF16/blob/edc254f2a90b2c44d5eaeb570988ac6c915742d4/LOADING.md)
targets Blackwell. This adapter uses ordinary PyTorch for the drafter and
Transformers with Triton for the target. It is an independent inference path.
There is no physical robot interface.

## Get the fixtures

```bash
python -m pip install -e '.[ora]'
python experiments/ora/fetch_ora.py --root .scratch/ora02
python experiments/ora/fetch_ora.py --root .scratch/ora02 --check-only
python experiments/ora/bench_ora.py --download --out /tmp/codec.json
```

Allow about 23 GB for the policy, draft and preprocessed archive. The codec
script separately downloads the frozen codec and four hash-pinned upstream
source files before loading them. It uses `.scratch/ora` as its default cache.
Review those files before execution. See [the original protocol](METHODS.md).

## Isolate the source of latency

```bash
python experiments/ora/bench_attribution.py --model .scratch/ora02/target --out /tmp/attr.json
```

Three fixed synthetic 40-token prefixes, five known continuation inputs each.
Use one warm-up and five rotated repeats per history. Every test uses the
same prefilled cache values and the full 252,175-row head. Copying that fixture
is outside the timer. The two serial arms invoke the head after each input.
The block arms invoke it on five rows at once.

| | Five one-token steps | One five-token continuation |
|---|---|---|
| Transformers fallback | ar | stock |
| PulseSpec immediate Triton update | ar_triton | block_triton |
| PulseSpec deferred Triton update | — | replay |

The immediate variants share the same Triton scan source, including FP fusion
settings. They write the final recurrent state once. The deferred version
verifies read-only and replays the accepted inputs, including convolution and
KV bookkeeping. The fallback itself uses different chunk and recurrent code.
The same-kernel comparison also changes Python launch count, convolution,
attention, GEMM shapes and data movement. No individual contribution of memory
bandwidth is identified by subtracting these wall times.

At cut 2 of 5 the diagnostic checks each actual convolution state, recurrent state and KV tensor directly against the snapshot method. It also compares against single-step Triton using the same two input tokens. The diagnostic re-evaluates the exact same captured projection inputs one row
at a time for each of the 24 GDN layers. It also compares full committed
convolution and recurrent states of the direct block, full replay and serial
paths. Agreement between direct block and replay helps localize drift. It
does not establish the root cause of every BF16 difference.

## Verify the native proposal computation

```bash
git clone https://github.com/amazon-far/Ora .scratch/ora-reference
git -C .scratch/ora-reference checkout a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da
python experiments/ora/check_dflash.py --checkout .scratch/ora-reference \
  --model .scratch/ora02/target --draft .scratch/ora02/draft --out /tmp/oracle.json
```

The check loads code from a trusted checkout. The measured reference used
the [pinned drafter](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/ora/inference/trtllm/dflash.py)
and its two kernel utility modules, with no TRT server. The check compares
three consecutive ingests of synthetic BF16 features against the released
CPU path, the 16,384-way scores and the selected top-16 candidate chain.
This comparison does not imply parity with the fused CUDA serving kernels.

The native proposal ID file has **zero overlap** with the 4,096 action IDs.
Its highest ID is a task-completion token. For text, the adapter uses that
proposal table and verifies with the unrestricted base text head. In the action
ablation only, the drafter scores the 4,096 action rows instead, with the same
weights and selector. This is a new proposal restriction. Do not interpret it
as performance of the published TRT action path. The target's sliced head is
also a separate option. It is valid only after committing to an action phase.
The original [SGLang overlay](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/serving/sglang/overlay/action_head.py)
also implements action-head selection.

## Compare generated continuations on held-out observations

```bash
python experiments/ora/bench_ora_live.py --model .scratch/ora02/target \
  --draft .scratch/ora02/draft --codec .scratch/ora --count 8 --tokens 32 \
  --out /tmp/heldout.json
```

The input is the released [held-out probe archive](https://huggingface.co/Amazon-FAR/Ora-DFlash2-BF16/tree/edc254f2a90b2c44d5eaeb570988ac6c915742d4/calibrations).
Its 82 entries contain three prepared camera views, multimodal positions, and
the observation prompt including state. The runner deterministically selects
spread-out entries, reads tensors without extracting files to disk, and
retains separate example IDs. Reference action IDs are logged for provenance
only. Neither those IDs nor the packaged reasoning are fed into the generated
continuations.

Every arm reruns visual encoding and prefill. The timer starts with prepared
inputs resident on the GPU. It ends after greedy generation and the normalized
FSQ decode for action arms, before transfer of the action chunk back to host.
The table reports synchronized wall times, including adapter overhead between
boundaries. It excludes camera acquisition, resizing, prompt construction,
host-to-device transfer, motion execution, scheduling, and simulation. The
167 ms column is a budget comparison for this partial pipeline only.

- Record the unconstrained route over the legal first tokens. Then force each
  phase to compare methods on identical work. The action arm generates five
  codes. The text arm supplies a think token, then generates until the stop
  token or a fixed budget. These are independent observation replays without
  history across calls, rather than a continuous policy episode.
- Target MRoPE follows the provided three-axis positions. Draft RoPE counts
  retained KV rows. The [tap convention](https://github.com/amazon-far/Ora/blob/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da/ora/inference/trtllm/feature_tap.py)
  is the output of target layers 1, 5, 9, 13, 17, 21, 25 and 29. Only accepted
  input rows enter the next draft context. The short-context cap is 4,096 rows.
- The serial arm consumes one anchor per step. Replay commits the anchor and
  matching proposed inputs, leaving the corrected or bonus token unconsumed.
  The crop-only negative control commits rejected GDN/conv state and slices
  only the attention cache. Mean committed length is total committed inputs
  divided by verification rounds, including final one-token tails. The first
  action chosen at prefill is excluded. A matched token path says nothing about
  task success. A changed path invalidates an exact-output speed claim.
- The head microbenchmark times full projection followed by a slice against
  direct projection with the contiguous action weights. It checks both the
  maximum score difference and the top-1 decisions on identical hidden states.
  Head time changes do not transfer one-for-one to full request time.

A limited CPU execution check is available with `--cpu-smoke`. It loads both
checkpoints and uses the portable recurrence. CPU smoke results carry no timing
claim.

## Additional controls

Use the main command with `--count 82` for the whole held-out archive, or
`--count 8 --tokens 256` for a longer bounded reasoning prefix. Count the
two frames from one source episode as related observations. Neither output
length nor agreement with a serial run measures manipulation accuracy.
The early CPU smoke JSON reports the configured default text budget of 32.
That historical smoke actually used the first file, val-0000-0.pt, and
generated eight reasoning tokens. The current runner records both explicitly.

Use `--prefill-ablation` to replace only the GDN prefill kernel. In the first
pass, the scan’s action prefill took 384–395 ms on four first-seen lengths
compared with about 214–217 ms on warmed lengths. The reasoning pass always
followed action. Triton specializes on T, making JIT compilation a plausible
confounder. Repeat with `--prefill-ablation --prewarm` to exercise each
length before measuring either phase. The alternative recurrence can change
outputs through rounding. It is not enabled by default.

In this release, the full sweep used the same A6000 host as the prefill ablation and longer probe. The GPU markers describe the card model. The experiments used different free devices on that host and ran alongside other work. The measurements are on shared hosts. Other GPUs may be active. Neither
controller integration nor the official TensorRT-LLM server was benchmarked.
