"""Portable admission tests and one optional real SGLang cache test (CPU)."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from pulsespec.sglang_audio import (
    CONFIG,
    SPAN,
    AudioBudget,
    encode_audio,
    prepare_request,
    runtime,
)

torch = pytest.importorskip("torch")


class Item(SimpleNamespace):
    def is_audio(self):
        return True

    def clear_identity(self):
        self.identity = None

    def set_pad_value(self):
        assert self.identity is None
        self.identity = hashlib.sha256(json.dumps(self.model_specific_data).encode()).digest()


class Output(SimpleNamespace):
    @staticmethod
    def build_padded_input_ids(ids, items):
        lo, hi = items[0].offsets[0]
        return (
            ids[:lo]
            + [int.from_bytes(items[0].identity[:5], "big")] * (hi + 1 - lo)
            + ids[hi + 1 :]
        )


def clip(t=101, pad=2):
    n = t // 100 * 13 + (t % 100 + 7) // 8
    mask = torch.arange(t + pad)[None, :] < t
    feature = torch.arange(128 * (t + pad), dtype=torch.float32).reshape(1, 128, -1)
    item = Item(
        feature=feature,
        feature_attention_mask=mask,
        offsets=[(2, n + 1)],
        model_specific_data={},
        identity=b"old",
        precomputed_embeddings=None,
    )
    ids = [2, 3] + [4] * n + [5, 6]
    return Output(
        input_ids=ids,
        padded_input_ids=[-1] * len(ids),
        mm_items=[item],
        audio_token_id=4,
        mrope_positions=torch.arange(len(ids)).expand(3, -1),
        mrope_position_delta=torch.zeros(1, 1, dtype=torch.long),
        token_type_ids=None,
    )


class Tower(torch.nn.Module):
    """Emit deterministic synthetic embeddings per clip, like the flattened encoder API."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.dtype = torch.float32
        self.widths = []

    def forward(self, packed, feature_lens):
        t = packed.size(-1)
        assert [t] == feature_lens.tolist()
        self.widths.append(t)
        n = t // 100 * 13 + (t % 100 + 7) // 8
        return SimpleNamespace(last_hidden_state=packed[:4, :n].T.contiguous())


@pytest.fixture(autouse=True)
def reset_config():
    runtime.cache_clear()
    yield
    runtime.cache_clear()


@pytest.mark.parametrize("frames", [1, 8, 9, 99, 100, 101, 207])
def test_compact_clock_and_cache(frames):
    x = clip(frames)
    budget = AudioBudget("uniform", 0.5)
    y = budget.prepare(x, "r1")
    n = len(x.input_ids) - 4
    k = (n + 1) // 2
    assert y.input_ids == [2, 3] + [4] * k + [5, 6]
    assert y.mrope_positions.tolist() == [list(range(k + 4))] * 3
    assert y.mrope_position_delta.item() == 0
    assert y.mm_items[0].offsets == [(2, k + 1)]
    assert len(y.padded_input_ids) == len(y.input_ids)
    assert x.mm_items[0].identity == b"old" and x.mm_items[0].model_specific_data == {}
    assert x.mm_items[0].offsets == [(2, n + 1)]
    assert AudioBudget("full").prepare(x, "r1") is x
    assert AudioBudget("merge", 1.0).prepare(x, "r1") is x
    if n != k:
        assert y.mm_items[0].identity == budget.prepare(x, "r2").mm_items[0].identity
        assert (
            y.mm_items[0].identity
            != AudioBudget("merge", 0.5).prepare(x, "r3").mm_items[0].identity
        )
        assert y.mm_items[0].feature is x.mm_items[0].feature


def test_reject_unsafe_paths():
    budget = AudioBudget("merge", 0.5)
    x = clip()
    with pytest.raises(ValueError, match="one audio"):
        budget.prepare(Output(mm_items=x.mm_items * 2), "req")
    with pytest.raises(ValueError, match="placeholder"):
        budget.prepare(clip(0), "req")
    x.mrope_positions = x.mrope_positions + 1
    with pytest.raises(ValueError, match="nonlinear"):
        budget.prepare(x, "req")
    with pytest.raises(ValueError, match="requires Qwen"):
        prepare_request(x, "req", "qwen3_vl")
    x = clip()
    x.mm_items[0].offsets = [(2, 7)]
    with pytest.raises(ValueError, match="placeholder"):
        budget.prepare(x, "req")
    for args in [("uniform", 0.9), ("adaptive", None), ("full", 0.5), ("triage", 0.5)]:
        with pytest.raises(ValueError):
            AudioBudget(*args)


def test_trace_and_batch_independence(monkeypatch, tmp_path):
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv(
        CONFIG, json.dumps(dict(method="merge", ratio=0.5, collect_features=True, trace=str(trace)))
    )
    a, b = [prepare_request(clip(t), str(t), "qwen3_omni_moe").mm_items[0] for t in (101, 173)]
    tower = Tower()
    one = encode_audio(tower, [a])
    assert torch.equal(one, encode_audio(tower, [b, a])[-len(one) :])
    assert torch.equal(one, encode_audio(tower, [a, b])[: len(one)])
    assert tower.widths == [101, 173, 101, 101, 173]
    rows = list(map(json.loads, trace.read_text().splitlines()))
    assert [r["rid"] for r in rows] == ["101", "173"]
    assert rows[0]["kept_tokens"] == 7 and len(rows[0]["features"]) == 8
    a.model_specific_data[SPAN][-1] = "different"
    with pytest.raises(ValueError, match="mismatch"):
        encode_audio(tower, [a])


def test_sglang_101_chunked_prefill(monkeypatch):
    sglang = pytest.importorskip("sglang")
    if sglang.__version__ != "1.0.1":
        pytest.skip("SGLang version differs from the patch target")
    from sglang.srt.managers import mm_schedule
    from sglang.srt.managers.req_types import (
        Modality,
        MultimodalDataItem,
        MultimodalProcessorOutput,
    )
    from sglang.srt.multimodal.mrope_rope_index import get_rope_index_qwen3_omni

    monkeypatch.setenv(CONFIG, json.dumps(dict(method="uniform", ratio=0.5)))
    x = clip()
    item = x.mm_items[0]
    positions, delta = get_rope_index_qwen3_omni(
        2,
        8,
        9,
        10,
        input_ids=torch.tensor([x.input_ids]),
        audio_token_id=4,
        audio_start_token_id=3,
        position_id_per_seconds=25,
        audio_seqlens=torch.tensor([101]),
    )
    real = MultimodalDataItem(
        modality=Modality.AUDIO,
        feature=item.feature,
        offsets=item.offsets,
        model_specific_data={"feature_attention_mask": item.feature_attention_mask},
    )
    real.set_pad_value()
    output = MultimodalProcessorOutput(
        mm_items=[real],
        input_ids=x.input_ids,
        audio_token_id=4,
        mrope_positions=positions.squeeze(1),
        mrope_position_delta=delta,
    )
    y = runtime().prepare(output, "test")
    admitted = y.mm_items[0]
    assert admitted.cache_key != real.cache_key
    assert admitted.cache_key == runtime().prepare(output, "another").mm_items[0].cache_key
    assert (
        admitted.cache_key != AudioBudget("merge", 0.5).prepare(output, "s").mm_items[0].cache_key
    )
    assert y.padded_input_ids[2:-2] == admitted.padding_sequence(7)
    monkeypatch.setattr(mm_schedule, "embedding_cache", None)
    mm_schedule.init_mm_embedding_cache(1 << 20)
    tower = Tower()

    def chunk(start, num):
        return mm_schedule._get_chunked_prefill_embedding(
            lambda items: encode_audio(tower, items),
            [admitted],
            [0, 1],
            [start],
            [num],
            [admitted.offsets],
            torch.tensor(y.padded_input_ids[start : start + num]),
        )[0]

    prefix = chunk(0, 5)
    suffix = chunk(5, 6)
    assert tower.widths == [101]
    mm_schedule.clear_mm_embedding_cache()
    assert torch.equal(torch.cat((prefix, suffix)), chunk(0, len(y.input_ids)))
    assert tower.widths == [101, 101]


def test_adaptive_request_uses_audio_only(tmp_path):
    from pulsespec.audio_budget import FEATURES, POLICY_FORMAT

    # A fixture whose 50% risk exceeds the limit, but whose 75% risk is low.
    policy = dict(
        format=POLICY_FORMAT,
        method="uniform",
        features=list(FEATURES),
        ratios=[0.5, 0.75],
        threshold=0.1,
        center=[0] * 8,
        scale=[1] * 8,
        w1=torch.zeros(3, 16, 8).tolist(),
        b1=torch.zeros(3, 16).tolist(),
        w2=torch.zeros(3, 2, 16).tolist(),
        b2=[[8, -8]] * 3,
    )
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    budget = AudioBudget("adaptive", policy=path)
    a, b = clip(), clip()
    b.input_ids[-1] += 5
    first = budget.prepare(a, "first")
    second = budget.prepare(b, "second")
    assert first.input_ids != second.input_ids
    assert first.mm_items[0].identity == second.mm_items[0].identity
    assert first.mm_items[0].model_specific_data[SPAN][:2] == [14, 11]
    assert budget.reduce(first.mm_items, torch.randn(14, 12)).shape == (11, 12)
    policy["threshold"] = -1
    path.write_text(json.dumps(policy))
    assert AudioBudget("adaptive", policy=path).prepare(a, "full") is a


def test_deployed_actor_trace_is_auditable(tmp_path):
    from pulsespec.audio_bench import _validate_trace
    from pulsespec.audio_budget import BANDIT_FORMAT, FEATURES

    data = dict(
        format=BANDIT_FORMAT,
        method="merge",
        features=list(FEATURES),
        ratios=[0.5, 0.75, 1.0],
        threshold=0.9,
        center=[0] * 8,
        scale=[1] * 8,
        w1=torch.zeros(3, 16, 8).tolist(),
        b1=torch.zeros(3, 16).tolist(),
        w2=torch.zeros(3, 3, 16).tolist(),
        b2=[[0.0, 2.0, 0.5]] * 3,
    )
    path = tmp_path / "actor.json"
    trace = tmp_path / "trace.jsonl"
    row = dict(rid="test", method="adaptive", ratio=None, audio_tokens=None)
    for threshold, ratio in [(0.9, 1.0), (0.5, 0.75)]:
        data["threshold"] = threshold
        path.write_text(json.dumps(data))
        budget = AudioBudget("adaptive", policy=path, trace=trace)
        admitted = budget.prepare(clip(), row["rid"])
        record = json.loads(trace.read_text().splitlines()[-1])
        _validate_trace(row, record)
        assert record["ratio"] == ratio
        assert len(admitted.input_ids) == 4 + record["kept_tokens"]
