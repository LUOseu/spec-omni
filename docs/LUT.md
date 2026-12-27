# A sampler canary for real engines

The question is whether **independent two-token paths** match an analytically specified transition law. A model that never actually speculates can pass. Always inspect the target query lengths or the engine counters too.

## A local Transformers test

```bash
python -m pip install -e '.[lut]'
pulsespec lut hf --samples 4096 --seed 17
```

This constructs two one-layer Llama models locally. Only four token IDs are legal. Each token embeds as one of the first four basis vectors in 64 dimensions. All attention and MLP weights are zero, so both residual paths preserve that basis. With RMS epsilon 1e-12, the FP32 final norm scales each basis vector by eight. The head divides a 4×4 integer logit table by eight. A forward check asserts exact logits. No remote model code, checkpoints or credentials are needed.

For the target, rotate the row `[0, −1, −1, −2]` to the right by the current token ID. For the assistant, reverse that row before rotation. Let P be the target's row softmax. Given the last prompt ID A = 0, the expected probability for path ij is P[0,i] × P[i,j]. The 16 bins run from AA through DD in row-major order. Test one-token AR and one-proposal assisted decoding separately. Target pre-hooks record the query lengths. The assisted run must actually process two-token inputs.

## Serve the same fixture

Use an empty directory for export. Use a private test server, with adapters, chat templates, custom samplers and content transforms disabled. Never run the canary against an unrelated model.

```bash
pulsespec lut export --directory /tmp/pulse-lut
# In an isolated vLLM 0.11.0 environment with PulseSpec installed
python scripts/bench_lut_vllm.py --root /tmp/pulse-lut --mode ar --out /tmp/ar.json
python scripts/bench_lut_vllm.py --root /tmp/pulse-lut --mode ngram --out /tmp/ngram.json
python scripts/bench_lut_http.py --root /tmp/pulse-lut --out /tmp/http.json
```

The HTTP runner launches a temporary loopback-only vLLM server on an ephemeral port. It reads metrics before and after the requests and stops the server on exit. For a server you already operate, the dependency-free client also works directly.

```bash
pulsespec lut http --base-url http://127.0.0.1:8000/v1 --model pulsespec-lut --batch 32
```

Use the Completions endpoint with a flat integer prompt, n choices, and two output tokens. The prompt ABCDA has an earlier A followed by B, allowing a deterministic n-gram proposal. Every request group uses a different seed. The response must contain exactly two characters per choice and a length stop. The client never uses a general OpenAI API key. Only set `PULSESPEC_LUT_API_KEY` for the intended service. The standalone client cannot attest remote speculation. Gather counter deltas separately.

The offline and HTTP vLLM 0.11.0 tests use the same target fixture. They exercise **n-gram** proposals. The HF run exercises a separately weighted assistant. A pilot with max model length 32 and 64 sequences failed in the vLLM 0.11.0 AR output-copy path. Both main arms use 64 and 64. The pilot n-gram counts are retained separately, not pooled.

### Second-model proposals in vLLM 0.22.1

The A6000 run used PyTorch 2.11.0+cu130 and Transformers 5.11.0. Export the same
two models first. In a separate environment with the measured vLLM release,
use one process per arm.

```bash
python scripts/bench_lut_vllm.py --root /tmp/pulse-lut --mode ar --out /tmp/ar22.json
python scripts/bench_lut_vllm.py --root /tmp/pulse-lut --mode draft_model --out /tmp/greedy22.json
python scripts/bench_lut_vllm.py --root /tmp/pulse-lut --mode draft_model --probabilistic --out /tmp/prob22.json
```

With a greedy assistant, the proposed first ID after A is D, so the analytical
accept probability is P(A,D), about 0.072. Sampling the assistant instead gives
sum of the pointwise minimum of target and draft probabilities, about 0.538.
For 4,096 proposals the engine accepted 269 and 2,241 respectively. A large
acceptance change can coexist with similar target path distributions.
Each vLLM test used α = 0.0005. These are exploratory diagnostics, not a
single multiplicity-corrected decision across engines and versions.

## Interpreting a result

The default HF family uses α = 0.001 split equally between the two paths. The two offline vLLM arms each use 0.0005. The second HF control on Transformers 4.57.3 used seed 41. The 5.11.0 control used seed 17. The standalone HTTP test uses 0.001. The CLI returns 1 for a rejection or an underpowered sparse table, 2 for invalid inputs. Use independent prompts or fresh seeds for follow-ups. A non-rejection is limited evidence about this specific law, model, engine version, sampler and batch configuration. It does not certify general sampling, a speedup or a distribution for arbitrary language models. Ordinary rounding in reduced-precision softmaxes and correlation among samples from a server can also affect the test.

This fixture follows the known-law testing idea in [The “Lossless” Illusion](https://doi.org/10.5281/zenodo.23621028). It is an independent four-state implementation.

The original 0.11.0 pilot did not store the model length and concurrency inside
its n-gram JSON. Its counts were identical on the subsequent run with the
longer context. The archived copies are not independent samples. Current
runner output includes both settings.

## Auditor replay on additional backends

The [sampling guide](AUDITOR.md#sampling) covers the four contracts and the
TV lower bound. Keep each seed and each backend in a separate file. The
following examples use the fixture directory made with `lut export`.
Install the local project into the target environment without installing its
`lut` extra there. The engine provides its own Torch and Transformers versions.

```bash
for seed in 17 41 97; do
  for mode in ar ngram; do
    python scripts/bench_lut_sglang.py --root /tmp/pulse-lut --seed "$seed" \
      --mode "$mode" --out "/tmp/srt-$mode-$seed.json"
  done
done
```

The SGLang 1.0.1 runner uses native integer inputs, FP16, 32 running requests,
Triton attention and a three-position verification block. It disables Radix
and prefill/decode CUDA graphs. The code counts verification calls explicitly
and rejects a speculative run with zero verifications. SGLang reports proposal
slots as the number of verification calls times the configured width minus
the bonus per call. N-gram trees need not occupy every such slot. The
[vLLM runner](../scripts/bench_lut_vllm.py) accepts the same loop parameters
for vLLM 0.11.0. Its proposal counts come from engine counters.

To test a smaller assistant, use a fresh directory.

```bash
pulsespec lut export --narrow-draft --directory /tmp/abc-draft
```

The exported draft has exactly three embedding and projection rows. They
are the upper-left 3 × 3 submatrix of the original draft. D is available
only to the four-token target. Use `--case vocab` on a deployment that can
serve different vocabulary widths. Rejection of the model at startup is a
compatibility result. It provides no distribution evidence.

### llama.cpp

Use [build b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368)
for the recorded configuration. The GGUF writer stores the four active
tokens plus BOS, EOS and unknown entries. Each special token has logit
−1024 on active inputs. Its exponential underflows to zero at the tested
temperatures in FP32. Automatic BOS/EOS insertion is disabled. A four-entry
SentencePiece vocabulary without explicit special IDs caused the server
to treat C as EOS in a pilot. Keep the special IDs out of the active set.

```bash
python -m pip install '.[gguf]'
pulsespec lut gguf --directory /tmp/abcd-gguf
python scripts/bench_lut_llama.py --root /tmp/abcd-gguf \
  --server /path/to/llama-server --out /tmp/llama.json
```

The runner starts an authenticated loopback-only process for each of AR,
draft-simple and ngram-simple, and closes it on exit. Each response must
contain three letters ending on the length limit. A two-token limit yielded
zero proposals on this build. The three-token law uses temperature 2 with
top-k and min-p disabled. Full settings, sample counts and version belong
with the result. See the [archived run](audits/llama.json).

### Qwen3.5 slot model

Generate the checkpoint with Transformers 5.11.0. The optional conditional
wrapper supplies the architecture recognized by SGLang and an unused vision
tower. The exported text configuration explicitly sets an interval of four.

```bash
pulsespec audit-ssm --conditional --export-model /tmp/sglang-slots
# Switch to the SGLang 1.0.1 environment
python scripts/bench_ssm_sglang.py --mode ar --model /tmp/sglang-slots --out /tmp/slots-ar.json
python scripts/bench_ssm_sglang.py --mode ngram --model /tmp/sglang-slots --out /tmp/slots-ngram.json
```

The four probes run greedy BF16 decoding with raw IDs. Each per-request
histogram counts rounds accepting 0, 1, … drafts. In a block with two
proposal slots, the second bin confirms actual partial acceptance. Matching
the expected continuation does not imply equality of every state tensor.

## Eight-token control

A four-entry vocabulary failed to initialize with the vLLM 0.36.0 GPU
runner on an RTX A6000. The internal
[sampler warmup](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/sampling_params.py#L1487-L1502)
requested five log probabilities from four logits. With eight tokens the
first warmup passed, but the
[KV sizing pass](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/warmup.py#L602-L630)
requested the model's default maximum of 20 prompt log probabilities.
Both failed in `torch.topk` before generation. No sampled histogram is
attributed to either attempt. The vLLM runner now sets `max_logprobs` to
the fixture width. That option alone cannot change the first hard-coded five.

```bash
pulsespec lut export --vocab-size 8 --directory fixtures/lut8
python scripts/bench_lut_vllm.py --root fixtures/lut8 --mode ngram --seed 17 --out runs/ngram.json
```

The expanded alphabet is ABCDEFGH. Each of the four original classes
has two equiprobable IDs. The row at index `i` and column `j` uses the
original logit at `(i % 4, j % 4)`. All eight outputs are reachable. The
probability of an individual two-token path is one quarter of its
projected ABCD probability. Within each 4,096-path histogram, the smallest
expected raw count is above five. The top-level result tests all 64 counts.
`projected` tests the 16 collapsed counts. Each test receives half of the
arm's alpha. The two histograms come from the same observations. A bias
between two copies can disappear under projection, so both checks must
pass. The eight-token export does not serve the four-token HTTP probe.


The [six vLLM 0.36.0 records](audits/vllm-current/) preserve both tests
at seeds 17, 41 and 97. All 12 tests returned `NOT_REJECTED`. The two
statistics within an arm are dependent. Across n-gram seeds the engine
reported 2,843 accepted and 12,288 verified proposals. The separate
[slot replay](audits/ssm/vllm-ngram.json) exercises two-proposal rounds
using a 16-symbol vocabulary.
