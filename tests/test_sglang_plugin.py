"""The SRT plugin is an opt-in distribution, verified without importing CUDA."""

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from pulsespec.sglang_audio import CONFIG, SPAN, AudioBudget, encode_audio, runtime


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.delenv(CONFIG, raising=False)
    monkeypatch.delenv("SGLANG_PLUGINS", raising=False)
    runtime.cache_clear()
    yield
    runtime.cache_clear()


def test_disabled_and_version_checks(monkeypatch):
    import pulsespec_sglang as plugin

    monkeypatch.setitem(sys.modules, "sglang", None)
    plugin.register()
    for version in ("1.0.1", "1.0.1+cu130", "1.0.2"):
        plugin.check_version(version)
    for version in ("0.10.1", "1.0.0", "1.0.1rc0", "1.1.0", "dev"):
        with pytest.raises(ValueError):
            plugin.check_version(version)


def test_native_registration_and_no_source_mutation(monkeypatch):
    import pulsespec_sglang as plugin

    monkeypatch.setenv(CONFIG, '{"method":"full"}')
    calls = []
    registry = SimpleNamespace(register=lambda *args: calls.append(args))
    hooks = SimpleNamespace(HookRegistry=registry, HookType=SimpleNamespace(AROUND="around"))
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(__version__="1.0.1"))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", hooks)
    plugin.register()
    assert len(calls) == 2 and all(kind == "around" for _, _, kind in calls)
    assert calls[0][0].endswith("QwenVLImageProcessor.process_mm_data_async")
    assert calls[1][0].endswith("Qwen3OmniMoeThinkerForConditionalGeneration.get_audio_feature")
    assert calls[0][1] is plugin.process and calls[1][1] is plugin.encode


def test_pre_admission_salt_and_encoder(monkeypatch):
    pytest.importorskip("torch")
    import pulsespec_sglang as plugin
    from test_sglang_audio import Tower, clip

    processor = SimpleNamespace(model_type="qwen3_omni_moe")
    original_output = clip()

    async def original(self, image_data, input_text, request_obj, **kwargs):
        assert self is processor and request_obj.extra_key == "tenant"
        return original_output

    def execute(method, ratio, rid, salt):
        runtime.cache_clear()
        monkeypatch.setenv(CONFIG, json.dumps({"method": method, "ratio": ratio}))
        request = SimpleNamespace(rid=rid, cache_salt=salt, extra_key="tenant", audio_data=[1])
        y = asyncio.run(
            plugin.process(
                original, processor, image_data=None, input_text=rid, request_obj=request
            )
        )
        assert request.extra_key == "tenant" and request.cache_salt != salt
        return y, request.cache_salt

    a, one = execute("uniform", 0.5, "first", "alice")
    b, two = execute("uniform", 0.5, "other", "alice")
    assert one == two and a.input_ids == b.input_ids and len(a.input_ids) == 11
    assert a.mm_items[0].model_specific_data[SPAN][:2] == [14, 7]
    assert original_output.mm_items[0].model_specific_data == {}
    tower = Tower()
    encoded = plugin.encode(None, SimpleNamespace(audio_tower=tower), a.mm_items)
    assert encoded.size(0) == 7
    assert (
        len(
            {
                one,
                execute("merge", 0.5, "first", "alice")[1],
                execute("uniform", 0.25, "first", "alice")[1],
                execute("uniform", 0.5, "first", "bob")[1],
            }
        )
        == 4
    )
    processor.model_type = "qwen3_vl"
    request = SimpleNamespace(rid="other", extra_key="tenant", cache_salt="x")
    assert (
        asyncio.run(plugin.process(original, processor, None, "test", request)) is original_output
    )
    assert request.cache_salt == "x"


def test_transition_selection_uses_intermediate_state(monkeypatch):
    torch = pytest.importorskip("torch")
    from test_sglang_audio import Tower, clip

    from pulsespec.audio_budget import transition_indices

    states = torch.tensor([[0.0], [3.0], [6.0], [6.0], [11.0], [10.0]])
    assert transition_indices(states, 2).tolist() == [1, 4]
    assert transition_indices(states * 0, 2).tolist() == [0, 1]
    assert transition_indices(states[:1], 1).tolist() == [0]
    with pytest.raises(ValueError):
        transition_indices(states, 0)

    class Layer(torch.nn.Module):
        def forward(self, x):
            return (x,)

    class WithLayers(Tower):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([Layer(), Layer()])

        def forward(self, packed, feature_lens):
            self.layers[0](states)
            self.layers[1](states * 0)
            return SimpleNamespace(last_hidden_state=torch.arange(6).float()[:, None])

    tower = WithLayers()
    monkeypatch.setenv(CONFIG, '{"method":"tetris","ratio":0.25}')
    item = AudioBudget("tetris", 0.25).prepare(clip(48), "test").mm_items[0]
    assert encode_audio(tower, [item]).flatten().tolist() == [1, 4]
    assert not tower.layers[0]._forward_hooks
    with pytest.raises(ValueError, match="encoder"):
        encode_audio(Tower(), [item])


def test_sweep_supports_single_gpu_and_paired_blocks(tmp_path):
    from test_sweep_audio import sweep

    args = sweep.parse(
        [
            "--preset",
            "eval",
            "--gpus",
            "0",
            "--model",
            "weights",
            "--manifest",
            "data",
            "--out",
            str(tmp_path),
            "--methods",
            "tetris",
            "--ratios",
            "0.25",
            "0.5",
            "--concurrency",
            "1",
            "2",
            "--orders",
            "grouped",
            "--cache",
            "on",
            "--abba",
        ]
    )
    plan = sweep.plan(args)
    assert len(plan) == 16 and len({row["name"] for row in plan}) == 16
    for i in range(0, len(plan), 4):
        a, b, c, d = plan[i : i + 4]
        assert [x["method"] for x in (a, b, c, d)] == ["full", "tetris", "tetris", "full"]
        assert b["baseline"] == a["name"] and c["baseline"] == d["name"]
        assert d["baseline"] == a["name"]
        cmd = sweep.commands(args, b, 30000)["server"]
        assert cmd[cmd.index("--tp-size") + 1] == "1"


def test_launcher_and_output_metadata():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts/sglang_audio.py"), "--help"],
        env={**__import__("os").environ, "PYTHONPATH": str(root / "src")},
        text=True,
        capture_output=True,
        check=True,
    )
    assert "revert" not in result.stdout and "patch," not in result.stdout
    assert "serve" in result.stdout and "check" in result.stdout
    from pulsespec.audio_bench import _metrics, _validate_method

    _validate_method("tetris", 0.25)
    metrics = _metrics(
        [
            dict(task="qa", correct=True, ttft_ms=i, e2e_ms=i + 10, finish_reason="stop")
            for i in range(1, 101)
        ]
    )
    assert metrics["ttft"]["p99_ms"] == 99 and metrics["latency"]["p99_ms"] == 109


def test_controlled_encoder_capture():
    torch = pytest.importorskip("torch")
    from pulsespec.sglang_audio import encode_clip

    class TinyTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

        def forward(self, packed, feature_lens):
            states = self.layers[0](packed.T)
            return SimpleNamespace(last_hidden_state=self.layers[1](states + 1))

    tower = TinyTower()
    x = torch.arange(16).float().reshape(2, 8)
    out, mid = encode_clip(tower, x, torch.tensor([8]), capture_middle=True)
    assert torch.equal(out, x.T + 1) and torch.equal(mid, x.T)
    assert not tower.layers[0]._forward_hooks
    assert encode_clip(tower, x, torch.tensor([8]), capture_middle=False)[1] is None


def test_srt_keeps_singleton_batch_axis_in_encoder(monkeypatch):
    torch = pytest.importorskip("torch")
    from test_sglang_audio import Tower, clip

    class NativeTower(Tower):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])

        def forward(self, packed, feature_lens):
            states = super().forward(packed, feature_lens).last_hidden_state
            return SimpleNamespace(last_hidden_state=self.layers[0](states.unsqueeze(0)))

    for method in ("uniform", "tetris", "full"):
        runtime.cache_clear()
        config = {"method": method, "ratio": 1.0 if method == "full" else 0.5}
        monkeypatch.setenv(CONFIG, json.dumps(config))
        a, b = [runtime().prepare(clip(t), "id").mm_items[0] for t in (101, 173)]
        tower = NativeTower()
        first, second = (encode_audio(tower, [item]) for item in (a, b))
        assert first.shape == (14 if method == "full" else 7, 4)
        assert torch.equal(encode_audio(tower, [b, a]), torch.cat([second, first]))
        assert torch.equal(encode_audio(tower, [a, b]), torch.cat([first, second]))
    from pulsespec.sglang_audio import encode_clip

    with pytest.raises(ValueError, match="one packed"):
        encode_clip(
            lambda x, feature_lens: SimpleNamespace(last_hidden_state=x),
            torch.zeros(2, 7, 4),
            torch.tensor([7]),
            capture_middle=False,
        )
