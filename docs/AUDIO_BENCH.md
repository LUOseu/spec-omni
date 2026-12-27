# SGLang audio benchmarks

Measure audio-in, text-out generation on a private [SGLang Chat Completions server](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/openai/protocol.py). The client and comparison tools use only the Python standard library and the local package. Use `python -m pip install -e .` in the client environment.

## Single-GPU QA matrix

[Measured comparisons](AUDIT_REPORT.md#mmau-test-mini-on-a-single-gpu) · [Per-cohort CSV](audio-results.csv) · [Interactive dashboard](auditor.html)

The CSV keeps the launch and cohort as separate columns. The `ready_s` and
`startup_peak_mib` fields repeat launch-level information on each row.
Empty fields indicate withheld or inapplicable observations. The `low`
and `high` columns are recording-cluster bootstrap endpoints as fractions.
Regenerate the CSV after validating the archive with
`python scripts/audio_results.py --write`.

The [matrix runner](../scripts/bench_audio_matrix.py) uses a fresh loopback
SGLang server per policy and repetition. Native SGLang is a serial
admission control. Compare its first-question responses to Full at c1.
The [mixed-width regression](upstream/sglang-omni-audio.md) can disrupt
native batched admission. All measured arms use the plugin's per-clip
encoder, including Full. The measurement order is
Full → Uniform 50%, 25% → Triage 50%, 25% → TETRIS 50%, 25%. A second
pass traverses the same policies in reverse, ending with Full. Each
individual policy therefore has a Full / policy / policy / Full comparison.
The baselines bracket the whole sweep. They are shared across policies.
Do not count them six times when estimating noise.

Use the [plugin environment](SGLANG.md) and a local Qwen3-Omni checkpoint.
These example commands target one 48 GiB card with 30 GiB of CPU weight
offload and disabled CUDA graphs. Omit `--execute` to preview without
starting a server. Select a physical GPU index visible to the caller.

```bash
python scripts/prepare_audio.py race --limit 20 --out data/race20.jsonl
python scripts/prepare_audio.py race --limit 2 --out data/prime.jsonl
python scripts/prepare_audio.py mmau --out data/mmau.jsonl
python scripts/bench_audio_matrix.py --dataset race --manifest data/race20.jsonl \
  --gpu 0 --model "$MODEL" --prior "$PRIOR" --cpu-offload-gb 30 --out runs/race --execute
python scripts/bench_audio_matrix.py --dataset mmau --manifest data/mmau.jsonl \
  --warmup data/prime.jsonl --gpu 0 --model "$MODEL" --prior "$PRIOR" \
  --cpu-offload-gb 30 --out runs/mmau --execute
```

- RACE uses the [rebuilt split](AUDIO_DATA.md). Exclude articles 1–2
  already used for integration, prime on the first question of articles
  3–4, then measure the first question of each of the remaining 16 articles
  at 1, 2, 4, 8 and 16 clients. Measure all questions on those 16
  recordings in a separate pass at 16 clients, keeping follow-ups serial.
- MMAU uses a disjoint warmup manifest. Select 16 distinct recordings
  per category in SHA-256 order of question ID and interleave categories.
  Use the 48-question set for the concurrency curve and the full 1,000
  questions for the separate quality pass. The timing subset overlaps the
  quality set. Never pool their denominators.
- Each workload begins with a confirmed `/flush_cache`. SRT 1.0.1
  clears both the radix cache and the embedding cache. Model weights stay
  loaded. The server startup interval ends at the first successful health
  poll. The warmup trace includes the first post-startup audio requests.
- The client counts overlapping requests for distinct recordings. This
  measures achieved HTTP concurrency. It cannot establish the maximum
  resident batch size. The monitor samples device memory and utilization
  approximately twice per second. It rejects a measurement if it observes
  GPU work outside the launched process tree.
- A new output directory is required. After an interruption,
  `--execute --resume` checks the original plan and output digests before
  skipping completed launches. Unfinished attempts remain in separate
  directories for diagnosis. Keep server logs, absolute paths and raw
  media private.

After all launches complete, repeat the same command with `--archive PATH`
in place of `--execute`. The archive contains the per-launch JSON records
in gzip files and a small `protocol.json` with input and configuration
hashes. It omits paths, server logs, GPU identifiers and media. It still
contains public question IDs, labels, output text and content digests.
Review these before sharing. Validate an exported benchmark locally with
the standard library and the installed package.

```bash
python - <<'PY'
import json
from pathlib import Path
from pulsespec.audio_matrix import assess

print(json.dumps(assess(Path("runs/exported-race")), indent=2))
PY
```

By default `assess` rejects any interval longer than 2.5 seconds between
device samples. Supplying `allow_gaps=True` retains client observations,
lists the intervals in `telemetry.gaps_ms` and marks affected cohorts
`client_only`. Intervals across phase boundaries count against both phases.
Device peaks are blank for these cohorts. Observed sharing, a missing
required phase or invalid samples still fail validation. A gap prevents a
claim of uninterrupted device isolation. Use these client times as
descriptive data only.

The summary separates the first request for a recording from follow-ups.
The server reports cached **prompt** tokens, which include text. These
counts measure reuse reported by the server, not a byte comparison of KV
buffers. TTFT and total latency arrays always list p50, p95 and p99 in that
order. A concurrency curve and a quality pass reuse questions. Compare
them separately.

## Collect matched runs

Set the served model name to `Qwen/Qwen3-Omni-30B-A3B-Instruct`, or supply `--model` to match your deployment. Enable `--enable-cache-report` to include prompt cache counts. The default API base is `http://127.0.0.1:30000/v1`. Set `--base-url` to override it and provide the optional bearer key in `PULSESPEC_AUDIO_API_KEY`. Each request uploads an entire WAV and its question. Use only a trusted endpoint. Responses and references remain in the local files.

Run each method in a fresh server process with the same weights, GPU placement, prompt order and decoding settings. `--method` and `--ratio` label the running server. These options never change the server. Use `--trace` to check the labels against its local trace and obtain features for [budget training](AUDIO_BUDGET.md).

```bash
mkdir -p .scratch/audio
python scripts/prepare_audio.py race --limit 2 --out .scratch/audio/race.jsonl

# Full baseline. The server writes to the trace supplied below.
python scripts/bench_audio.py --manifest .scratch/audio/race.jsonl \
  --method full --concurrency 1 --order grouped \
  --trace .scratch/audio/full.trace.jsonl --out .scratch/audio/full.jsonl

# Restart for uniform selection at 50%, with its own trace.
python scripts/bench_audio.py --manifest .scratch/audio/race.jsonl \
  --method uniform --ratio 0.5 --concurrency 1 --order grouped \
  --trace .scratch/audio/half.trace.jsonl --out .scratch/audio/half.jsonl

python scripts/compare_audio.py .scratch/audio/full.jsonl .scratch/audio/half.jsonl \
  --out .scratch/audio/paired.json
python scripts/audio_report.py .scratch/audio/full.jsonl .scratch/audio/half.jsonl \
  --out .scratch/audio/paired.html
```

- Start with a two-clip smoke test. For the unmodified server use `--method native` without `--trace`. Check the 100% path with `python scripts/compare_audio.py native.jsonl full.jsonl --require-exact`. It returns 1 for differing response text or stop reasons. This checks external outputs only.
- Compare `full` with `uniform`, `merge`, `tetris` and `triage` at fixed budgets 0.25, 0.5, 0.75 or 1 on the entire held-out manifest. For a trained policy use `--method adaptive` and omit the ratio. Its trace gives the per-request budget.
- Sweep `--concurrency` 1, 4, 8 and 16 separately. Use the same non-overlapping warm-up clips after every restart for comparable warm trials. Measure cold launches separately. Neither warm-up nor cache flushing happens implicitly. Keep other traffic off the server. Use a distinct output path for each run.
- Each completion is flushed to JSONL. The sibling `*.summary.json` contains the run summary. The tools refuse to overwrite existing files. HTTP errors, broken streams and invalid stop reasons are recorded, produce exit 1 and suppress throughput. Invalid inputs or failed trace joins produce exit 2. A failed join leaves the original response log for diagnosis. Discard failed runs before training or comparing.
- Each request has a unique `rid`. The client joins only its own request IDs in the server JSONL. It rejects missing or duplicate matches, mixed namespaces, label conflicts, inconsistent feature vectors and retention counts. With feature collection enabled, the unpadded log-Mel summary is copied to `features` in each joined row. The original trace is also retained. Compare the trace's planned token counts with the observed server usage and profiling before claiming a performance gain.

## Input and metrics

Each manifest line describes a unique request. Give all questions for one recording the same `audio_id` and WAV path. Paths are relative to the manifest. Use 16 kHz, mono, signed PCM16 WAV. QA accepts 2–26 choices, with uppercase letter labels and unlabeled choice text. ASR expects an English reference. Example records follow.

```jsonl
{"id":"q1","audio_id":"clip","audio":"clip.wav","task":"qa","question":"Which sound is present?","choices":["Bell","Bird"],"answer":"B","category":"sound"}
{"id":"a1","audio_id":"speech","audio":"speech.wav","task":"asr","question":"Transcribe the audio.","answer":"A short example.","category":"clean"}
```

The audio appears before all question text to allow prefix reuse. `grouped` prioritizes the next question on a just-completed recording. `interleaved` sends that recording to the back of the queue. Both modes allow one in-flight request per recording. `manifest` submits rows in input order without that constraint. The `first` and `followup` groups reflect submission order. Only server counters can confirm a cache hit. Cached tokens may include the text prefix. Enabling the server's cache report matters because a default zero can appear without it.

The client uses a closed-loop thread pool with one HTTP connection per request. `ttft_ms` measures from POST initiation to the first nonempty text delta, including network and queue time. `e2e_ms` ends at stream completion. Both exclude local WAV reading and body construction, recorded separately in `prepare_ms`. Wall throughput includes preparation and scheduling, from pool startup through the last response. `correct_per_s` divides correctly answered QA requests by that wall time. Use QA-only manifests when benchmarking QA throughput. Token counts come from `usage` and `prompt_tokens_details`, never from chunk counts. Missing counts remain null. The trace's actual keep ratio is the sum of retained tokens divided by the sum of original tokens, weighted by request.

The decoder uses temperature zero, 16 output tokens for QA and 512 for ASR unless overridden. Length-capped outputs stay in the metrics. QA requires a single option letter with optional punctuation or an `Answer:` prefix. WER divides total word edits by total reference words after case folding and English word tokenization, retaining internal apostrophes. Results are reported by category and phase. A request failure prevents paired comparison.

The paired audit matches question IDs, input audio and prompt digests, references, model, order, decoding and concurrency settings. It recomputes task scores and checks token counts against raw usage. Differences are candidate minus baseline. Accuracy and WER intervals use 1,000 deterministic bootstrap draws with whole recordings as clusters. A single recording has no interval. The local HTML viewer contains benchmark output text, identifiers and references. Review them before sharing.

## Automated two-GPU sweep

Use the isolated SGLang environment with the [separate plugin](../plugins/sglang/) on Linux. All invocations below **print the plan only**. Append `--execute` to run a selected preset on one or two allocated, idle cards with sufficient memory. Supply physical GPU indices. Choose a new output directory per execution. The sweep never installs packages, downloads weights, stops existing jobs, or connects to a remote host.

```bash
python scripts/sweep_audio.py --preset smoke --model "$MODEL" --gpus 0,1 \
  --manifest .scratch/data/race.jsonl --out .scratch/smoke
python scripts/sweep_audio.py --preset train --model "$MODEL" --gpus 0,1 \
  --manifest .scratch/data/train.jsonl --out .scratch/labels --selector triage --prior "$PRIOR"
python scripts/sweep_audio.py --preset eval --model "$MODEL" --gpus 0,1 \
  --manifest .scratch/data/race-rebuilt.jsonl --out .scratch/eval \
  --methods uniform merge triage adaptive --prior "$PRIOR" --policy "$POLICY" \
  --ratios 0.5 --concurrency 1 4 --orders grouped interleaved --cache on off
```

1. **Smoke** starts the native server, then a fresh full-budget server. Inspect `parity.json` before advancing. Differing text or stop reasons fail the command.
2. **Train** collects three matched files with features, `full.jsonl`, `r50.jsonl`, and `r75.jsonl`. Pass them to [the trainer](AUDIO_BUDGET.md). Use `--selector uniform` or `--selector merge` without a prior for alternate selectors.
3. **Eval** adds a matching full-budget server for each concurrency, request order and cache setting. By default it sweeps uniform and merge at 25%, 50%, 75%, concurrency 1/4/8/16, grouped and interleaved, cache on and off. Narrow each list before a short trial. Each cell starts a new server. Use `--warmup FILE` with a separate non-overlapping manifest to issue unmeasured requests before each trial.

Use `--cache on` for standard caching, `--cache off` to disable radix KV reuse while retaining the embedding cache, or `--cache none` to disable both. The last setting isolates uncached audio encoding and prefill on a loaded model. Choose at least as many distinct recordings as the concurrency target for grouped or interleaved runs. The two-clip smoke manifest permits at most two simultaneous requests in these modes.

The script checks both cards before each launch and selects a free loopback port starting at `--port` (default 30000). It records commands, GPU snapshots, server logs, client logs, metrics before and after the measured requests, raw completions and paired comparisons. Stop with Ctrl+C to terminate the server process group created by this invocation. The GPU check samples current use and cannot reserve the cards. Respect your lab's scheduler and assignments.

## Device count and repeat order

A single GPU index selects TP1. A pair selects TP2. The sweep checks that
each selected card is idle before every cell. `--cpu-offload-gb 30` stages
up to 30 GiB of weights per GPU on the host. This mode uses Triton attention
and disables prefill and decode graph captures. It needs a compatible CUDA
compiler and development headers in addition to the runtime libraries.
It can be dominated by host transfer costs. Report it separately.

For `--preset eval --abba` the planner emits four independent service
launches for each budget, order, cache mode and client count. A1 and A2
are full controls. B1 is paired to A1 and B2 to A2. A2 versus A1 reports
the observed baseline variability. Keep all four raw streams when a run
fails. P99 uses the same nearest-rank convention as P95. Use `--orders
manifest` to permit simultaneous questions from a single recording.
With grouped or interleaved scheduling, only one question per recording can
be in flight at a time. Two clips cannot sustain sixteen simultaneous
independent audio streams.

### Reproduce the seven-question integration pilot

The two-clip pilot uses a fresh process for every client run with no separate
audio priming file. Collect the 500 ms device samples on the same host as
the launcher. The commands below assume the selected card is available.
Use a new folder for each attempt.

```bash
set -e
mkdir -p runs
nvidia-smi --id=0 --query-gpu=timestamp,memory.used,utilization.gpu \
  --format=csv,noheader,nounits --loop-ms=500 > runs/pilot.memory.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
python scripts/sweep_audio.py --preset eval --gpus 0 --model "$MODEL" \
  --manifest data/prime.jsonl --cpu-offload-gb 30 --methods uniform triage tetris \
  --ratios 0.5 0.25 --prior "$PRIOR" --concurrency 1 --orders grouped \
  --cache on --abba --out runs/pilot --startup-timeout 1600 --execute
kill "$sampler"
trap - EXIT
PYTHONPATH=src:scripts python - <<'PY'
from pathlib import Path
from sweep_audio import export_pilot
export_pilot(Path("runs/pilot"), Path("runs/pilot.memory.csv"), Path("runs/race-pilot"))
PY
```

The exporter aligns the local device timestamps with file modification
times. Run it before moving the output. The interval from recording the
launch command to recording the healthy device includes service startup,
polling and an extra GPU query. The active interval starts immediately
before the benchmark client process and ends after the final metrics and
GPU queries. It is longer than the HTTP measurement window. The relative
timestamps and per-request records suffice to recompute the reported
statistics. Review all records before sharing.
