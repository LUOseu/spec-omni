# Replay an audit

## Offline, in one command

From the checkout use Python 3.10 or later. No installation, model or device is required.

```bash
python -S scripts/reproduce_audit.py
```

If the system interpreter is older than 3.10, use a supported local
environment, for example `.venv/bin/python -S scripts/reproduce_audit.py`.
With Python 3.12 already installed through uv, another offline option is
`uv run --offline --no-project --python 3.12 python -S scripts/reproduce_audit.py`.

This checks the [paired regressions](../registry/known-regressions/),
recomputes the [engine report](AUDIT_REPORT.md) and its dashboard, and checks
the [per-cohort QA table](audio-results.csv) and both historical evidence bundles. A failing example passes the registry
check only if it fails with the expected verdict. The command returns 1 for
a changed or incomplete archive. It never writes over the reference files.

## Fresh measurements

Copy the [example profile](../examples/live-audit.json) to a private file.
Keep only the suites you want to collect. Point each one at its own Python
executable and local assets. Paths are relative to the directory you run
the command from. Use a trusted profile, since it selects executables.
Inspect the plan first, then execute it in a new directory.

```bash
python scripts/reproduce_audit.py --config local.json --out runs/replay
python scripts/reproduce_audit.py --config local.json --out runs/replay --execute
```

For example, to run only the CPU generation and slot tests after installing
`.[lut]` in `.venv-hf`, the complete profile is

```json
{"hf":{"python":".venv-hf/bin/python"}}
```

| Suite | Source and environment | What a fresh collection records |
|---|---|---|
| `hf` | [Transformers 5.11.0](LUT.md) | Three residual histograms per mode, the Qwen3.5 slot program and 48 additional processor histograms |
| `llama` | [GGUF extra and local llama-server binary](LUT.md) | Regenerated target and draft, AR, draft-simple and ngram-simple modes |
| `vllm` | Local vLLM and a four- or eight-token lookup directory | AR and n-gram, three fresh processes per mode |
| `vllm_slots` | vLLM with Qwen3.5 and n-gram support | AR and n-gram category paths with per-position acceptance evidence |
| `sglang` | SGLang 1.0.1, ABCD lookup and conditional slot model | AR and n-gram sampler and recurrent controls |
| `top_p` | [faster-qwen3-tts](SPEECH.md) dependencies and a separate Git checkout | Sample probabilities and a 4,096-draw nucleus histogram paired with a distribution test |
| `faster` | [0.6B CustomVoice with faster-qwen3-tts](SPEECH.md) | Dynamic versus captured codes, then the serialized HTTP speech harness |
| `rvq` | [qwen-tts 0.1.1 and Transformers 4.57.3](SPEECH.md) | Segment controls, seven verification widths, FP32 and BF16 |
| `sglang_omni` | 1.7B CustomVoice and [two comparable packages](AUDIT_REPORT.md#does-this-also-affect-http-requests) | Fixed codes in the installed factory and a four-launch HTTP comparison |
| `vllm_omni` | [vLLM-Omni 0.34.0 and the installed plugin](../plugins/vllm-omni/) | Eight CPU processor cache and position tests with a local two-recording manifest |

For the GPU sampler suites, generate the two directories once with the
Transformers environment. The slot directory contains a conditional wrapper
for text-only inference. The scripts use integer IDs, so the engines do not
need a chat template.

```bash
.venv-hf/bin/pulsespec lut export --directory fixtures/lut
.venv-hf/bin/pulsespec lut export --vocab-size 8 --directory fixtures/lut8
.venv-hf/bin/pulsespec audit-ssm --conditional --export-model fixtures/slots
```

For vLLM 0.36.0, use `fixtures/lut8` in the `vllm` section. Its default
sampler warmup requests five scores before the first user request.
The [eight-token control](LUT.md#eight-token-control) retains all 64
two-token paths and checks the four-class projection separately.

The runner validates paths before creating the destination, passes arguments
without a shell and hides GPUs from CPU probes. Live GPU jobs require Linux,
`nvidia-smi`, and an idle, visible device. Select a physical device number per
suite. The launcher checks again before each process. It never installs
software or manages unrelated processes. The [longer audio QA matrix](AUDIO_BENCH.md#single-gpu-qa-matrix)
has its own controls for warmup, cache flushing and resumption.

Each live job keeps its output, local logs and status. `status.json`
distinguishes a completed measurement from a reported drift or an execution
failure. A finding returns 1 after the remaining probes have run. A crash,
missing output, busy device or invalid configuration returns 2. A zero exit
describes the selected checks. It does not certify the engines. In particular,
a live run of the stock faster sampler or the BF16 RVQ verifier can legitimately
return 1. Keep input credentials and raw server logs out of publications.

## Read the provenance

[The provenance index](audits/provenance.json) associates every raw record
with a digest, a reference type and any applicable entries in the
[checkpoint inventory](audits/checkpoints.json). The index preserves the
original captured files. It distinguishes analytical distributions,
synthetic slot programs, model references, direct observations, labeled QA
answers and structural contracts. A test of processor key identity or audio
repeatability supplies no human preference or speaker-similarity label.

`captured_in_run` means the output itself recorded the checkpoint digest.
`verified_separately` means the files staged for the experiment were hashed
separately. For the original measurements this includes retrospective
checks and cannot establish the exact bytes in memory at the time. The
in-memory Transformers fixture verifies its own four logit rows and does
not require a checkpoint. The CPU processor probe uses tokenizer and
configuration files without loading model weights.

The Thinker inventory includes its configuration, index and 13 distinct
shards referenced by `thinker.*`. To compare local files with the inventory,
use the same prefix and compare the resulting JSON object to the
`omni-thinker` entry. Omit the prefix to include every indexed weight shard.

```bash
python -m pulsespec.provenance "$MODEL" --prefix thinker. --out runs/thinker.json
```

Use the [audio input comparison](AUDIO_DATA.md#can-i-reuse-a-manifest-made-on-another-system)
when moving a dataset across hosts. A single sample difference is enough to
change its digest. For each experiment, collect paired controls on the same
export. Keep failed pilots and measurement logs separate from a validated
run. The `--write` switches in the report scripts are for maintainers reviewing
new data, never for making CI pass on changed inputs.
