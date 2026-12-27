# PulseSpec Auditor

[中文入口](../README.zh-CN.md) · [Engine report](AUDIT_REPORT.md) · [CI examples](CI.md) · [Regression cases](../registry/known-regressions/)

Install a checkout with `python -m pip install .`. The console command and
`python -m pulsespec.cli` accept the same arguments. All portable probes run
on Python 3.10+ without third-party packages. In an isolated environment use
`python -m pip install '.[lut]'` for Transformers, `'.[gguf]'` for llama.cpp
export or `'.[ws]'` for the WebSocket client. Keep Qwen3-TTS 0.1.1 and the
Transformers 5.11.0 probes in separate environments.

For one-command offline verification and fresh multi-engine runs, see the
[reproduction guide](REPRODUCTION.md). The [provenance index](audits/provenance.json)
distinguishes analytical targets, model-derived controls, and dataset labels.

## Paired traces

```bash
pulsespec self-test
pulsespec compare examples/reference.jsonl examples/diverged.jsonl --deadline-ms 167
pulsespec law examples/paths.json
```

The last two commands deliberately fail. Write one completed request per line,
using the same nonempty string ID on both sides. A row has `id`, `stop`,
`tokens`, and optionally positive finite `ms` on **all** records.
`tokens` is a nonempty flat sequence of nonnegative integer IDs or a
rectangular array of frames × codebooks. Keep capped generations and their
actual stop reasons. Ordering across request IDs is immaterial.

The report locates the first difference for each mismatched request.
`index`, `frame` and `book` start at zero. A trace pair earns
`total_speedup` only if every output matches. A budget requires strictly
less than the deadline for each candidate, so identical outputs can still
fail. Compare greedy traces or a deliberately coupled RNG stream. A fixed
seed alone does not force two sampling algorithms to consume random draws
in the same order.

| Exit | Meaning |
|---|---|
| 0 | All selected checks passed, or a measurement-only command completed |
| 1 | Difference, missed budget, rejected path law or insufficient counts |
| 2 | Invalid input, unsupported protocol, missing dependency or failed request |

Reports go to stdout as JSON. Errors go to stderr. Keep the exit code when
redirecting output to an artifact. `self-test` succeeds when the controls
pass **and** the specified faults are detected.

## Sampling

```bash
pulsespec audit-lut --case residual --case rng
pulsespec audit-lut --case residual --negative-control
pulsespec audit-lut --input results/v02/lut-http.json
pulsespec audit-lut --base-url http://127.0.0.1:8000/v1 --model pulsespec-lut --case residual --batch 1
```

The first command simulates a correct rejection sampler. The second injects
the wrong residual rule and should return 1. The third recomputes an archived
histogram. The last requires a dedicated server running the [LUT fixture](LUT.md).
Never point it at an ordinary model. Responses must contain exactly the requested
choices and finish at the defined stopping boundary. Use `--batch 1` for one
request seed per path. If using `n > 1`, verify the server forks independent
streams. Replaying a seed does not add independent observations.

| Contract | Case | What the reference expects |
|---|---|---|
| Rejection | `residual` | On rejection, sample the normalized positive part of target minus proposal. Test AA through DD. |
| Committed history | `presence`, `repetition` | Subtract 1 from each generated token's logit once, or apply a 1.8 repetition penalty over prompt and committed output. |
| Stopping | `stop`, `min-tokens` | Stop at C and omit it from the response, or mask stop token D for two positions. A short stopped path is its own bin. |
| Constraints | `grammar`, `thinking` | Apply the regex `[AB][CD]` at each step, or force D at the second step in a one-token thinking-budget adapter. |
| Vocabulary | `vocab`, `padding` | Preserve target-only D with a narrow draft. A prompt with no matching suffix must not introduce mass at ID 0. |
| Random draws | `rng` | Sample three positions at temperature 2 with fresh acceptance draws. Inspect all 64 paths. |

Default simulations run all ten cases. Default HTTP probes send `residual`,
`presence`, `stop`, `vocab`, `padding` and `rng`. Select cases explicitly
for a specific deployment. `min-tokens` uses `min_tokens` and
`stop_token_ids`, `grammar` uses `structured_outputs.regex`, and
`thinking` sends `thinking_token_budget=1`. The latter requires a fixture-aware
adapter that uses D as its boundary. These extensions vary by backend. First
verify each setting on an autoregressive control. An ignored option can reject
the law even without speculation. To exercise vocabulary mismatch, deploy
the ABC draft built with `pulsespec lut export --narrow-draft --directory DIR`
on an engine that supports it. A standard ABCD draft does not test that seam.

For arbitrary known laws use `pulsespec law FILE` with `target` and `counts`
arrays. For `audit-lut --input FILE`, provide one case with `counts`. Optional
`case` defaults to `residual`. The order is the `paths` array from that
case. Do not mix cases or seeds into the input. If included, `target`, `paths`,
`settings` and `samples` must agree with the specified law and histogram.

For example, replay the [SGLang n-gram capture](audits/sglang/srt-ngram-17.json)
with the same per-arm threshold as the original two-arm test.

```bash
pulsespec audit-lut --input docs/audits/sglang/srt-ngram-17.json --alpha 0.0005
```

In the six SGLang captures we renamed the startup metadata field from
`settings` to `engine_options`. The histograms and generation counters
are unchanged. The optional `settings` field is reserved for the sampling
law, including the prompt, temperature, output length and any processors.

The [eight-token vLLM fixture](LUT.md#eight-token-control) declares
`"vocab_size": 8` on a two-step residual table. The CLI recomputes all
64 paths and the 16-bin ABCD projection from the same raw counts.
Each gets half of the requested α and its own TV bound. The top-level
verdict requires both checks to pass. Supplied projection counts must
agree with the reconstruction. A three-step ABCD `rng` histogram also
has 64 bins, so the CLI never infers vocabulary size from length alone.

```bash
pulsespec audit-lut --input docs/audits/vllm-current/vllm-ngram-17.json --alpha 0.0005
```

### Decision rules

Each selected case gets α divided by the number of cases (default family α
0.001). Pearson's statistic uses the fixed target law on complete paths.
Positive observations in a zero-probability bin violate support. Otherwise,
an expected count below five yields `INCONCLUSIVE`. The empirical TV distance
is half the sum of absolute bin errors. For k bins and n independent paths,
`tv_lower` is the larger of zero and empirical TV minus
`sqrt((k log 2 - log α_case)/(2 n))`. This follows by applying one-sided
Hoeffding to all subsets of bins. It is conservative and reported separately
from the Pearson test.

| Verdict | Interpretation |
|---|---|
| `MATCHES_CORRECT` | Sufficient expected counts and no rejection on this fixture |
| `DEFECT_CONFIRMED` | Off-support observation or statistical rejection of the specified contract |
| `INCONCLUSIVE` | Sparse table. Increase the independent sample count. |

A rejection identifies a discrepancy with this law. To localize its cause,
repeat with independent seeds, disable the fast path, compare the emitted
sampling settings, and collect target call shapes or proposal counters.
The HTTP client cannot observe a processor's internal history, actual tree
padding, stride, RNG draws or partial acceptance. Matching the law cannot
certify those internals or infer that the optimization even ran.

## Recurrent state

```bash
pulsespec audit-ssm --export /tmp/slot-table.json
pulsespec audit-ssm --fault leak-tail
pulsespec audit-ssm --observations examples/slot-observations.jsonl
pulsespec audit-ssm --backend hf --export-model /tmp/slot-model
pulsespec audit-ssm --export-model /tmp/slot-conditional --conditional
```

Use new output paths. The first three commands are dependency-free. The
last two require the `lut` extra. `--conditional` supplies the Qwen3.5 joint
architecture for engines that register the conditional class. Its vision
tower is unused. The HF self-test exercises the actual decoder and the
[portable cache commit](../src/pulsespec/hybrid.py). It also checks greedy
readouts before saving the model and tokenizer.

The initial slots read `01`. X and W overwrite slot 0 with a and b. Y and V
overwrite slot 1 with c and d. R and T read the two slots. For each new
`prefill`, reset the cache. Verify the whole `block`, commit exactly
`accepted_inputs` including the known first input, and inspect both slots on
a copy of the resulting cache. At a `flush`, rebuild from the committed prefix.
A correction begins the next block. In the first step `PXVW` commits only
`PX`, so the expected readout is `ad`. Dropping X leaves b. Leaking V
or W changes the state. The exported program includes the expected values
for inspection. Supply observations from your engine in a separate JSONL
file, one row such as `{"id":"0.0","slots":"ad"}` per step. Missing or extra
IDs fail validation. The example is an oracle-format demonstration.

The default simulation injects no fault. Try `drop-last`, `leak-tail` or
`stale-flush` with `--fault` for negative controls. The model uses one-hot
addresses, three gated delta layers and one full-attention layer. A
well-separated argmax is a categorical check, not a bytewise comparison
of all recurrent, convolution and KV tensors. The [hybrid tests](../tests/test_hybrid.py)
also inspect the tensors themselves.

For black-box checks serve the exported model with raw completion semantics,
no automatic BOS/EOS or output transforms. Run
`pulsespec audit-ssm --base-url http://127.0.0.1:8000/v1 --model slots`.
The four n-gram lure prompts all expect `PXYRaTcE`. A prompt can encourage
partial acceptance. Confirm the executed route with backend metrics before
drawing conclusions about rollback.

## Media cache keys

These [two real captures](audits/processor-before/) have identical input
recordings and different retention ratios. The first comparison exits 1.
The second exits 0 after correcting the adapter.

```bash
pulsespec audit-cache docs/audits/processor-before/uniform-50.json docs/audits/processor-before/uniform-25.json
pulsespec audit-cache docs/audits/processor-after/uniform-50.json docs/audits/processor-after/uniform-25.json
```

Give each policy a distinct `namespace` string, or use `null` for one native
control. Each file contains a JSON object in this form.

```json
{"namespace":"uniform-50","rows":[{"audio_id":"clip-a","media_hash":"k1"},{"audio_id":"clip-a","media_hash":"k1"}]}
```

Use the same recording IDs and repeat counts in both files. Capture actual
keys at the same cache boundary. An identifier shared by different policies
or clips returns `ALIASED`. More than one key for the same recording and
policy returns `UNSTABLE`. Without two observations per recording the result
is `INCONCLUSIVE`. Only `ISOLATED` passes. These observations cannot establish
cache hits, KV contents, cross-user access or final answer parity. The CLI
does not print raw keys.

## Speech

```bash
pulsespec audit-tts src/pulsespec/fixtures/upstream.jsonl src/pulsespec/fixtures/graph.jsonl
pulsespec audit-tts --streams docs/audits/fast-stream/streams.jsonl --check-repeat
pulsespec audit-tts --base-url http://127.0.0.1:8000/v1 --model voice-model \
  --voice Ryan --input 'The last train leaves at nine.' --rate 24000 \
  --concurrency 1 2 4 8 16 --requests 32 --trace-out /tmp/speech.jsonl
```

Only the paired file mode checks actual codebooks. For streaming HTTP, the
client posts `model`, `input`, `voice` and `response_format=pcm` to
`/v1/audio/speech`. Use a service returning raw mono signed 16-bit
little-endian PCM. Provide the actual sample rate. File headers, compressed
audio and SSE events require a separate decoder. Pass `--seed` only where
supported. Use `--request-options FILE` for endpoint-specific JSON fields
such as `{"stream":true}`. A service using `ref_audio` can omit `--voice`.
Keep sensitive inputs outside the repository. When comparing two endpoints,
the same payload goes to both.

For WebSocket use `--ws-url ws://127.0.0.1:8080/speech` with the same model,
input and rate arguments. The adapter sends one JSON text request, accepts
binary PCM frames and requires a final `{"type":"done"}` text message.
Other WebSocket protocols need an adapter. Use `--reference-url` to run a
reference and candidate in ABBA order at every client count, with both PCM
digests recorded for each repeat. `--check-repeat` requires at least two
warm observations per arm of the **same fixed input**. It compares all
warm digests in each arm, including across concurrency levels. Differences
return 1. Without either check, `MEASURED` reports timing only.

### Arrival trace and metrics

```json
{"id":"a","concurrency":1,"run":0,"arm":"candidate","phase":"warm","start_ms":0,"ms":200,"rate":1000,"chunks":[[10,100],[120,100],[180,50]]}
```

Each chunk is `[milliseconds since this request started, new mono samples]`.
The first sample arrives at 10 ms and plays until 110 ms. The next samples
arrive at 120 ms, leaving a 10 ms stall. The 250 samples last 250 ms, so
the request RTF is 0.8. Live traces omit text and audio but retain a PCM
digest. Treat that digest as potentially identifying.

- TTFA measures time to the first complete PCM sample observed by the client.
  Transport buffering affects it. HTTP headers alone do not count.
- Playback starts immediately by default. A stall occurs when received audio
  runs out before the next arrival. `stall_rate` is the fraction of requests
  with any such gap. `stall_ms` sums gaps. Use `--buffer-ms 100` to simulate
  waiting 100 ms once after the first sample. The report then includes
  `playout_ms` percentiles. TTFA, the TTFA deadline and transport throughput
  do not change. The stall gate applies after the initial wait. The example
  above needs 10 ms of added wait to play without an interruption.
- RTF divides total request time by total audio duration. Request and audio
  throughput use elapsed time per cohort, so overlapping requests count once.
  `throughput_vs_c1` uses each arm's own c1. `baseline_spread` is the
  range of repeat throughputs divided by their median.
- The first request per endpoint is separate. Server startup and checkpoint
  loading are outside this client timer. Use `peak_inflight` to check the
  observed load. Medians use midpoint interpolation and p95/p99 use nearest
  rank. With 16 requests both tails are the maximum.
- `--ttfa-ms 200` fails if **any** warm candidate reaches or exceeds 200 ms.
  `--max-stall-rate 0.01` allows at most 1% of requests to stall.

Clients use dedicated credentials only when set. Use `PULSESPEC_LUT_API_KEY`,
`PULSESPEC_SSM_API_KEY`, `PULSESPEC_TTS_API_KEY` or
`PULSESPEC_TTS_REFERENCE_API_KEY` for the respective endpoint. Remote
authenticated requests require TLS. Avoid credentials and query parameters
in URLs. HTTP redirects are refused.
