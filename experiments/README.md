# Research archive

Run these scripts from the checkout root. The historical records stay under
[`results/`](../results/) with their original checksums. The optional
`pulsespec.ora` and policy readers keep their existing import paths for replay.

| Experiment | Reproduction | Scope |
|---|---|---|
| [Ora and DFlash2](ora/) | [Held-out replay](../docs/ORA.md) · [codec checks](../docs/METHODS.md) | Offline observations. The action-only draft accepted 0 of 492 proposals. No robot control. |
| [Audio budget policies](bandit/) | [Supervised control](../docs/AUDIO_BUDGET.md) · [bandit training](../docs/AUDIO_RL.md) · [demo](../docs/bandit_demo.html) | The supervised control spent fewer tokens on the synthetic calibration split. A recommendation needs held-out audio QA at matched budgets. |

For a local policy sanity check with the `audio` extra, run
`python experiments/bandit/bandit_demo.py --out .scratch/bandit-demo`.
The original [0.1 and 0.2 reports](../docs/V02_RESULTS.md) retain their
measurement conditions. The [segmented speech graphs](../docs/SPEECH.md)
remain optional reference implementations.
