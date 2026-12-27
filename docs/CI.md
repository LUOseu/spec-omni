# Gate an engine change

[Action definition](../action.yml) · [vLLM example](../examples/ci/vllm.yml) · [SGLang-Omni example](../examples/ci/sglang-omni.yml) · [Local checks](../CONTRIBUTING.md)

The composite action runs the checked-out auditor with Python 3.10+ and the
standard library. It does not install dependencies or load your engine.
Run the model in a preceding step or job, then pass the measured files.
The working directory is the caller's checkout. The default `["self-test"]`
only checks PulseSpec itself.

```yaml
permissions:
  contents: read
jobs:
  audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.12'
      - id: check
        uses: LUOseu/spec-omni@feat/pulsespec-auditor
        with:
          args: '["audit-tts", "baseline.jsonl", "candidate.jsonl", "--deadline-ms", "167"]'
      - uses: actions/upload-artifact@v7
        if: always() && steps.check.outputs.report != ''
        with:
          name: speech-audit
          path: ${{ steps.check.outputs.report }}
```

This example expects two trace files. Replace the development branch with a
reviewed full commit SHA before enabling a required check. Within this repo
use `uses: ./`. Keep reports private if request IDs are sensitive. A JSON
argument array avoids shell interpolation. The supported commands are
`self-test`, `compare`, `law`, `audit-lut`, `audit-ssm`, `audit-cache` and `audit-tts`.
Use the CLI directly for model export or WebSocket acquisition. The action
uses isolated Python without site packages.

The step emits `verdict`, `exit-code` and `report` (an absolute temporary
filename). An identical trace can miss a strict deadline, so use the step's
actual conclusion. Exit 1 includes underpowered sampling tables. Exit 2
indicates invalid input or a failed request. The examples below assume
**trusted** engine runs and no secrets in PR jobs.

## From engine outputs

- **vLLM** — For the four- or [eight-token fixture](LUT.md#eight-token-control), first check
  autoregressive counts. Run the same prompt and sampler with speculation
  enabled. Require an increase in draft counters in the engine job. The
  [offline runner](../scripts/bench_lut_vllm.py) writes a compatible histogram.
  `audit-lut --input` re-evaluates the law independently.
- **SGLang-Omni** — Export the two frame × codebook traces before waveform
  conversion. Gate them with `audit-tts`. If only waveform bytes are available,
  retain an [arrival log](AUDITOR.md#arrival-trace-and-metrics) with the
  actual sample rate. Reuse `--streams` to enforce TTFA and stall limits.
  Never call a public or production endpoint in an untrusted workflow.

## Release preparation

[The publishing workflow](../.github/workflows/publish.yml) responds to a
published GitHub Release. It runs tests, checks the tag against the selected
stable version and builds the sdist and wheel in an unprivileged job. The
`pypi` environment is used only in the upload job, which has `id-token: write`.
That job downloads the artifact without checking out or running repository
code. It requests signed distribution attestations through
[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
and [PyPA's publishing action](https://github.com/pypa/gh-action-pypi-publish#generating-and-uploading-attestations).

| Distribution | Project directory | Release tag pattern |
|---|---|---|
| `pulsespec-audit` | root | `vX.Y.Z` |
| `pulsespec-sglang-audio` | `plugins/sglang` | `audio-vX.Y.Z` |
| `pulsespec-vllm-omni-audio` | `plugins/vllm-omni` | `omni-vX.Y.Z` |

Before a real release, configure the GitHub environment and a trusted
publisher for each distribution under `LUOseu/spec-omni`, workflow
`publish.yml`, environment `pypi`. Review the version, compatibility
range and README, then publish the auditor before the plugins. Development
versions fail the release check. A local build, CI run or draft release
does not publish anything to PyPI.
