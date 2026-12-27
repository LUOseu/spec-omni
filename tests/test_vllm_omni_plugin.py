"""Portable contract of the optional vLLM-Omni 0.34 audio adapter."""

import json
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from pulsespec.sglang_audio import AudioBudget


@dataclass(frozen=True)
class Span:
    offset: int
    length: int
    is_embed: object = None


def output():
    return dict(
        type="multimodal",
        prompt_token_ids=[8, 9] + [4] * 14 + [10, 11],
        mm_hashes={"audio": ["abc"]},
        mm_kwargs={"audio": ["original"]},
        cache_salt="user",
        mm_placeholders={"audio": [Span(2, 14)]},
    )


def test_version_and_disable(monkeypatch):
    import pulsespec_vllm_omni as plugin

    monkeypatch.delenv(plugin.CONFIG, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_omni", None)
    plugin.register()
    monkeypatch.setenv(plugin.CONFIG, json.dumps(dict(method="uniform", ratio=0.5)))
    monkeypatch.setattr(plugin, "version", lambda _: "0.35.0")
    with pytest.raises(ValueError, match="0.34"):
        plugin.register()


def test_admission_shapes_and_identity():
    import pulsespec_vllm_omni as plugin

    uniform = AudioBudget("uniform", 0.50)
    source = output()
    prepared = plugin.shorten(source, uniform)
    assert prepared["prompt_token_ids"] == [8, 9] + [4] * 7 + [10, 11]
    assert prepared["mm_placeholders"]["audio"] == [Span(2, 7)]
    assert prepared["mm_kwargs"] is source["mm_kwargs"]
    assert prepared["cache_salt"] == "user" and source == output()
    assert plugin.shorten(source, AudioBudget("full")) is source
    for changes in (
        dict(mm_placeholders={"audio": [Span(2, 14)], "image": [Span(15, 1)]}),
        dict(mm_placeholders={"audio": [Span(3, 14)]}),
        dict(mm_placeholders={"audio": [Span(2, 6), Span(8, 8)]}),
    ):
        with pytest.raises(ValueError):
            plugin.shorten(dict(source, **changes), uniform)
    assert plugin.shorten({"mm_placeholders": {}}, uniform) == {"mm_placeholders": {}}
    original = {"audio": ["abc"]}
    cache_key = plugin.salt_hashes(original, uniform)
    assert original == {"audio": ["abc"]} and cache_key != original
    assert plugin.salt_hashes(original, uniform) == cache_key
    assert plugin.salt_hashes(original, AudioBudget("merge", 0.5)) != cache_key
    assert plugin.salt_hashes(original, AudioBudget("uniform", 0.25)) != cache_key


def test_hook_contracts_and_repeat_registration():
    from pulsespec_vllm_omni import install

    class Processor:
        def _get_mm_hashes(self, inputs):
            return inputs["mm_hashes"]

        def apply(self, inputs, timing_ctx):
            return dict(inputs, mm_hashes=self._get_mm_hashes(inputs))

    class Thinker:
        def _compute_audio_token_count(self, audio_feature_length):
            return 14

        def _process_audio_input(self, audio_input):
            raise AssertionError("uncompressed branch")

    budget = AudioBudget("merge", 0.25)
    install(Processor, Thinker, budget)
    install(Processor, Thinker, budget)
    admitted = Processor().apply(output(), timing_ctx=None)
    assert len(admitted["prompt_token_ids"]) == 8 and admitted["mm_hashes"] != {"audio": ["abc"]}
    assert Thinker()._compute_audio_token_count(101) == 4
    with pytest.raises(ValueError, match="restart"):
        install(Processor, Thinker, AudioBudget("merge", 0.5))
    with pytest.raises(ValueError):
        install(Processor, Thinker, AudioBudget("merge", 0.5, trace="unavailable"))


def test_mixed_widths_never_cross_clips():
    torch = pytest.importorskip("torch")
    from pulsespec_vllm_omni import reduce_audio

    class Tower(torch.nn.Module):
        dtype = torch.float32

        def forward(self, input_features, feature_lens):
            length = feature_lens.tolist()[0]
            assert input_features.shape == (128, length)
            return SimpleNamespace(last_hidden_state=input_features[:3, : ((length + 7) // 8)].T)

    x = torch.cat((torch.zeros(128, 32), torch.ones(128, 49)), dim=1)
    data = dict(input_features=x, audio_feature_lengths=torch.tensor([32, 49]))
    a, b = reduce_audio(Tower(), data, AudioBudget("uniform", 0.5))
    assert a.tolist() == [[0.0] * 3] * 2 and b.tolist() == [[1.0] * 3] * 4
    with pytest.raises(ValueError):
        reduce_audio(Tower(), dict(data, input_features=x[:, :-1]), AudioBudget("uniform", 0.5))


def test_vllm_native_tensor_return_and_transition_tap():
    torch = pytest.importorskip("torch")
    from pulsespec_vllm_omni import reduce_audio

    class NativeTower(torch.nn.Module):
        dtype = torch.float32

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, input_features, feature_lens):
            states = self.layers[0](torch.tensor([[0.0], [1.0], [16.0], [17.0], [18.0], [40.0]]))
            # The native vLLM-Omni tower returns a tensor, not a model output.
            return torch.arange(len(states)).float()[:, None]

    packed = dict(input_features=torch.zeros(128, 48), audio_feature_lengths=torch.tensor([48]))
    for method, expected in [("tetris", [2, 5]), ("uniform", [1, 4]), ("full", list(range(6)))]:
        budget = AudioBudget(method, 1 if method == "full" else 0.25)
        (encoded,) = reduce_audio(NativeTower(), packed, budget)
        assert encoded.flatten().tolist() == expected
