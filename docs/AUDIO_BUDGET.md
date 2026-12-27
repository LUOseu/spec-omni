# Audio token compression and risk calibration

The [selector](../src/pulsespec/audio_budget.py) processes one **unpadded** clip at a time.
It runs after the audio encoder, before the language model. A policy chooses the budget
from log-Mel features before scheduling. For a clip with N valid encoder outputs at
nominal ratio r, the packed length is `ceil(N * r)`. Fixed ratios are 25%, 50%, 75%
and 100%. Very short clips can round up to full length.

## Selectors

| Method | Rule | Returned source indices |
|---|---|---|
| `uniform` | Select the midpoint of each equal-duration bin. | Selected token positions |
| `merge` | Cut at the K−1 lowest adjacent cosine similarities. Average contiguous spans in FP32, then cast back to the input dtype. | Lower midpoint of each span |
| `triage` | Rank projected embeddings with the [Triage Stage 1 prior](https://github.com/kyoungjunpark/triage#-released-priors), keep the top K and restore temporal order. | Selected token positions |

Equal scores favor earlier positions. Merged indices describe representative times,
not the complete sets of averaged inputs. At 100% the selector returns the original
tensor directly. The Triage control implements the multiple-choice global ranking
only. A transcription result with this setting is a stress test of that same ranking.
The [paper](https://arxiv.org/abs/2609.38878) also explores other selection rules and
a second cut inside the language model.

Use the Qwen3-Omni prior `priors/qwen3_omni_30b.npy` for the 30B model. Record the
prior file digest with each run. Its width must equal the encoder embedding dimension
plus one bias. The release includes [fit-clip notes](https://github.com/kyoungjunpark/triage/blob/main/priors/clips/NOTES.md).
Keep these recordings out of independent evaluation. Changing a prior, processor,
model revision or selector invalidates the corresponding policy comparison and any
cached compressed representation.

## Fit from three paired QA runs

Use the YODAS training manifest for labels. Run the benchmark with the same model,
prompts, question IDs, generation settings and request order at full, 50%, and 75%
budgets. The two compressed runs must use the same selector. Join the server traces
containing audio features with `scripts/bench_audio.py --trace`, or supply identical
precomputed features in the input manifest. Leave RACE and MMAU outside calibration.

```bash
python experiments/bandit/train_budget.py runs/full.jsonl runs/r50.jsonl runs/r75.jsonl \
    --method triage --epochs 80 --max-loss 0.02 \
    --out runs/policy.json --length-out runs/length-only.json \
    --report runs/calibration.json
```

Each JSONL row needs a stable string question `id`, a string `audio_id` shared by all
questions about the same recording, nominal `ratio`, boolean `correct` and eight
`features` computed by `budget_features(mel)`. Exclude failed arms by rerunning them.
The trainer rejects incomplete or duplicate triples. Supply at least five distinct
recordings for a smoke test. The main experiment targets 1,200 examples.

The features are the log frame count, mean, standard deviation and range of
frame energy (mean log-Mel value over frequency), the fraction of frames within
the bottom 10% of that range, and mean, standard deviation and maximum absolute
temporal change averaged over frequency. Use the same audio preprocessing at
training and inference. Remove time padding according to the feature mask.

The trainer reserves 20% of unique recordings, rounded up, in SHA-256 order of
`audio_id`. All questions on a recording stay together. For each of the two lower
budgets it predicts the event that the full model answered correctly and the
compressed model answered incorrectly. Features are standardized using the fit
split only. Three CPU MLPs (8 → 16 → 2, tanh, seeds 17/23/42) optimize binary
cross entropy with full-batch AdamW at 0.01. The policy averages their probabilities.
The length-only control uses the same procedure with only log frame count active.

The policy tries 50%, then 75%, then 100%. Calibration sweeps a common risk
threshold and minimizes the mean nominal ratio subject to the fraction of all
questions that lose a correct answer. At the default 0.02, gains on other questions
cannot compensate for losses. A threshold of −1 selects full length for every clip.

`calibration.json` reports the two fitted policies and fixed controls on the same
calibration split. These estimates are subject to threshold selection bias.
For a final comparison run each saved JSON policy on new recordings and report
observed token counts, answer accuracy, per-recording confidence intervals and
end-to-end latency. The ratio is a budget parameter. The actual savings also depend
on integer rounding, duration, encoder time and prefix reuse.

## Replay the decision

```python
from pulsespec.audio_budget import budget_features, compress, keep_count, load_policy, load_prior

# mel is unpadded [M,T], encoded is [N,D] for this clip.
select = load_policy("runs/policy.json")
ratio = select(budget_features(mel))
prior = load_prior("priors/qwen3_omni_30b.npy").to(encoded.device)
packed, positions = compress(encoded, keep_count(len(encoded), ratio), select.method, prior)
```

For serving, load the prior and policy once per worker. Validate the selector and
prior before inference. No question text or answer is an input to the policy.
Verify CPU behavior with `python -m pytest -q tests/test_audio_budget.py`. The same
command runs the additional device check when CUDA is available.
