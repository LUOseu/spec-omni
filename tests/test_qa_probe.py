"""Cross-check packed CPU multiple-choice scoring against independent HF passes."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_omni_moe")


@pytest.fixture
def qa(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import probe_omni_qa

    return probe_omni_qa


def test_branch_positions_and_masks(qa):
    mask, pos, ends = qa.branch_layout(2, [1, 2, 1])
    assert ends == [2, 4, 5]
    assert pos[0, 0].tolist() == [0, 1, 2, 2, 3, 2]
    allowed = [[0], [0, 1], [0, 1, 2], [0, 1, 3], [0, 1, 3, 4], [0, 1, 5]]
    for row, expected in zip(mask[0, 0], allowed, strict=True):
        assert torch.where(row)[0].tolist() == expected
    for prefix, lengths in [(5, []), (0, [0]), (-1, [1]), (5000, [1])]:
        with pytest.raises(ValueError):
            qa.branch_layout(prefix, lengths)


@pytest.mark.parametrize("prefix", [0, 5])
def test_shared_and_streamed_vs_independent(prefix, qa):
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
        Qwen3OmniMoeTextConfig,
    )
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
        Qwen3OmniMoeThinkerTextModel,
    )

    config = Qwen3OmniMoeTextConfig(
        vocab_size=60,
        num_hidden_layers=2,
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        moe_intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6, "mrope_section": [2, 1, 1]},
    )
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(566)
        model = Qwen3OmniMoeThinkerTextModel(config).eval()
        weights = {}
        for name, value in model.state_dict().items():
            key = "thinker.model." + name
            if name.endswith("experts.gate_up_proj"):
                dest = key.removesuffix("gate_up_proj")
                for i, expert in enumerate(value):
                    gate, up = expert.chunk(2)
                    weights[f"{dest}{i}.gate_proj.weight"] = gate
                    weights[f"{dest}{i}.up_proj.weight"] = up
            elif name.endswith("experts.down_proj"):
                dest = key.removesuffix("down_proj")
                for i, expert in enumerate(value):
                    weights[f"{dest}{i}.down_proj.weight"] = expert
            else:
                weights[key] = value
        a = torch.randn(1, prefix, 32)
        suffixes = [torch.randn(1, t, 32) for t in (2, 4, 3)]
        expected = [
            model(inputs_embeds=torch.cat((a, s), dim=1), use_cache=False).last_hidden_state
            for s in suffixes
        ]
        mask, position, ends = qa.branch_layout(prefix, [s.size(1) for s in suffixes])
        hidden = torch.cat([a, *suffixes], dim=1)
        rotary = qa.Qwen3OmniMoeThinkerTextRotaryEmbedding(config)(hidden, position)
        for i in range(2):
            layer = qa.load_decoder_layer(config, i, weights.__getitem__)
            hidden = layer(hidden, attention_mask=mask, position_embeddings=rotary)
        actual = model.norm(hidden)
        start = prefix
        for branch, end in zip(expected, ends, strict=True):
            torch.testing.assert_close(actual[:, :prefix], branch[:, :prefix], atol=2e-6, rtol=1e-5)
            torch.testing.assert_close(
                actual[:, start : end + 1], branch[:, prefix:], atol=2e-6, rtol=1e-5
            )
            start = end + 1
