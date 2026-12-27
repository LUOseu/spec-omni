# Contributing to PulseSpec

The smallest useful contribution is a paired counterexample. Include public or synthetic inputs, reference and candidate versions, generation settings, device, and a command that fails on the bad path. Remove user text, audio, machine identifiers, credentials and access URLs.

1. Run `python -m pip install -e '.[test]'` and `python -m pytest -q`. Optional tests skip when their backend is unavailable. Use the environments in [Methods](docs/METHODS.md) for GPU work.
2. Run `ruff check src scripts examples tests` and `ruff format --check src scripts examples tests`.
3. Run `python scripts/evidence.py --check` for 0.1 and `python scripts/release.py --check` for 0.2. The current release uses a closed manifest. Put unrelated pilot data outside `results/`. To propose an additional benchmark, add its reader and validation rules before regenerating the report. Explain each changed checksum.
4. Name the comparison scope. Include all partial commits, negative controls and capped generations. Do not pool incompatible batch sizes, precisions or devices. Provide uncapped raw timings and errors with any speed ratio.

The Python package and scripts are Apache-2.0. Respect upstream licenses when supplying test data. Never include checkpoint weights in a pull request.

For audio compression experiments, use the [SGLang runbook](docs/SGLANG.md). Keep
raw media, weights, unreviewed server logs and benchmark traces in `.scratch/`.
Only the small, reviewed CPU traces in `docs/audio_*.json` feed the offline
checks. Regenerate the viewer with `python scripts/view_audio_tokens.py
docs/audio_tokens.json --out docs/audio_tokens.html --qa docs/audio_qa50.json docs/audio_qa25_75.json` and run `python -m pytest
-q tests/test_omni_evidence.py`. Never conflate encoder-only parity, external
answer parity, and distribution-level evidence. The standalone mixed-width fix
targets a separate clean checkout and should not be stacked with the benchmark
hooks.
