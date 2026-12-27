"""Use the actual Qwen3-TTS predictor with tiny random weights, no CUDA download."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("qwen_tts")


@pytest.fixture
def predictor():
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerCodePredictorConfig
    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSTalkerCodePredictorModelForConditionalGeneration,
    )

    config = Qwen3TTSTalkerCodePredictorConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        num_code_groups=16,
        max_position_embeddings=32,
    )
    config._attn_implementation = "eager"
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(170)
            yield Qwen3TTSTalkerCodePredictorModelForConditionalGeneration(
                config, SimpleNamespace(hidden_size=48)
            ).eval()
    finally:
        torch.set_num_threads(before)


@torch.inference_mode()
def test_verify_every_width(predictor):
    from pulsespec.rvq import serial, verify_heads

    x = torch.randn(1, 2, 48)
    expected = serial(predictor, x)
    assert expected.shape == (1, 15)
    for width in range(2, 9):
        got, counts = verify_heads(predictor, x, width)
        assert torch.equal(got, expected)
        assert counts["accepted"] < counts["proposed"]
        assert counts["forwards"] <= 15 and counts["rejected_blocks"] > 0
    for width in [1, 9, False, 4.0]:
        with pytest.raises(ValueError):
            verify_heads(predictor, x, width)
    with pytest.raises(ValueError):
        verify_heads(predictor, torch.randn(2, 2, 48), 2)


@torch.inference_mode()
def test_all_accept_and_scoped_gate(predictor):
    from pulsespec.rvq import verify_heads
    from pulsespec.talker import accelerate

    for head in predictor.lm_head:
        head.weight.zero_()
    x = torch.randn(1, 2, 48)
    expected, counts = verify_heads(predictor, x, 8)
    assert counts == dict(forwards=3, proposed=13, accepted=13, rejected_blocks=0)
    assert expected.tolist() == [[0] * 15]
    engine = SimpleNamespace(
        model=SimpleNamespace(
            tts_model_type="custom_voice", talker=SimpleNamespace(code_predictor=predictor)
        )
    )
    original = predictor.generate
    with pytest.raises(ValueError):
        with accelerate(engine, verify_width=3):
            pass
    with accelerate(engine, segmented=False, sample=False, verify_width=8) as stats:
        args = dict(
            inputs_embeds=x,
            do_sample=False,
            max_new_tokens=15,
            return_dict_in_generate=True,
            temperature=0.9,
            top_k=20,
            top_p=0.9,
            output_hidden_states=True,
        )
        assert torch.equal(predictor.generate(**args).sequences, expected)
        assert stats["residual"]["calls"] == 1 and stats["residual"]["accepted"] == 13
        with pytest.raises(ValueError):
            predictor.generate(**dict(args, do_sample=True))
    assert predictor.generate == original and "generate" not in vars(predictor)


@torch.inference_mode()
def test_paired_frame_replay(predictor, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from bench_rvq_heads import replay

    from pulsespec.rvq import serial

    inputs = [torch.randn(1, 2, 48), torch.randn(1, 2, 48)]
    codes = torch.cat(
        [torch.cat([torch.tensor([[2]]), serial(predictor, x)], 1) for x in inputs], 0
    )
    rows = replay(predictor, inputs, codes)
    assert len(rows) == 2
    for row in rows:
        assert row["reference"] == row["serial"]
        assert len(row["windows"]) == 7
        assert [x["width"] for x in row["windows"]] == list(range(2, 9))
        assert all(w["codes"] == row["reference"] for w in row["windows"])
    codes[0, 1] += 1
    assert replay(predictor, inputs, codes)[0]["reference"] != rows[0]["serial"]
