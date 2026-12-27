# [Fix] multimodal: Pack Qwen3-Omni audio clips with different padded widths

Local PR draft. The [main-branch patch](../../patches/sglang-omni-ragged-main.patch) targets [4d0ac22](https://github.com/sgl-project/sglang/tree/4d0ac2222839a5f60eb1f14f326eab0acf1e4d20). The [v1.0.1 reproducer and fix](../../patches/sglang-omni-ragged.patch) targets [48602b7](https://github.com/sgl-project/sglang/tree/48602b700b00aab999a28a1925c8012bec4c604a). Each patch stands alone. Use a clean SGLang checkout for either. The PulseSpec selector hooks are a separate experiment.

## Motivation

The multimodal scheduler can ask the encoder to process cache misses from independent requests in one invocation. Their log-Mel tensors have shape `[batch, bins, width]`, with a separate padding width per item. Qwen3-Omni concatenates masks and features on the batch axis before removing padding. Unequal widths fail at the first concatenation.

## Modifications

Flatten each item's batch and time axes in the same order as its mask, concatenate the frames, and select valid frames. Calculate lengths per recording before combining masks. The audio tower still receives one packed batch in request order. Add a CPU regression using an instrumented tower to check packed inputs and length order.

## Accuracy tests

From the root of a clean SGLang v1.0.1 checkout with dependencies installed, set `PATCH` to the absolute path of `sglang-omni-ragged.patch`. The first run applies only the new regression and intentionally fails.

```bash
git apply --include='test/*' "$PATCH"
PYTHONPATH=python python -m pytest -q test/registered/unit/models/test_qwen3_omni_audio.py
git apply --include='python/*' "$PATCH"
PYTHONPATH=python python -m pytest -q test/registered/unit/models/test_qwen3_omni_audio.py
```

On CPU with the 1.0.1 package sources, single-item and equal-width cases passed before the fix. Both mixed orders failed with a tensor-size mismatch in `feature_attention_mask`. After the fix all four cases matched the concatenated single-request inputs exactly. The test also covers more than one recording in an item, trailing padding, per-recording valid lengths and one tower invocation. The main-branch patch has been checked for clean application against the pinned file.

## Speed tests and profiling

No speedup claim. Before submission, measure equal-width batches and mixed lengths on an accelerator, check real audio answers, and review the memory cost of materializing flattened frames. The unit test covers packing order, not GPU attention or end-to-end scheduler behavior.

## Checklist

- [x] Include a registered CPU regression.
- [x] Reproduce the original failure and test the fix on v1.0.1.
- [ ] Run the target branch's pre-commit hooks and registered CI suite.
- [ ] Verify native Qwen3-Omni on GPU and add profiling results.

## Real audio probe

With the standalone 1.0.1 fix, two recordings from the [rebuilt RACE input](../audio_manifest.json) produced 11,092 and 5,692 log-Mel frames. In one call to the patched SGLang feature method the packed frames matched the independently masked clips exactly. The Transformers audio tower produced a finite 2,182 × 2,048 FP32 tensor on CPU. [Raw check](../audio_mixed.json). This verifies inputs and output dimensions. It does not evaluate answer quality.

For this check set `SGLANG` to a separate checkout with the standalone fix applied. Run from the Spec-Omni root with the same model and manifest used for the [CPU checks](../SGLANG.md).

```bash
PYTHONPATH="$SGLANG/python:$PWD/src" CUDA_VISIBLE_DEVICES="" \
python scripts/check_sglang_audio.py --mixed-width --model "$MODEL" \
  --manifest .scratch/data/race.jsonl --out .scratch/mixed.json
```

## Follow-up on the existing upstream fix

Three related changes were already open when this work was prepared,
[35895](https://github.com/sgl-project/sglang/pull/35895),
[52148](https://github.com/sgl-project/sglang/pull/52148) and
[55719](https://github.com/sgl-project/sglang/pull/55719). The last one
fixed mixed widths but flattened multiple masks within an item into one
length. [The follow-up PR](https://github.com/Killer-Queue/sglang/pull/1)
targets the source branch of 55719 so its author can include the correction.
It preserves the per-recording sums when packing a mixed batch.

On the 1.0.1 CPU stack the [stock file](../audits/packing/stock-audio.jsonl)
failed on both mixed orders. [6198681](../audits/packing/proposed-audio.jsonl)
packed all frames but collapsed B's mask lengths 2 and 1 into 3. This changes
the number of encoded rows. The [updated file](../audits/packing/fixed-audio.jsonl)
matches the separate masks for A, B, AA, BB, AB and BA. The input masks were
`[[1,1,0]]` and `[[1,1],[1,0]]`. An instrumented tower inspected both frames
and lengths. These records concern the packing contract, with no speed claim.
