"""PCM repeat statistics need sample-level equality and no int16 overflow."""

import importlib.util
from pathlib import Path

import pytest


def test_pcm_repeat_stats():
    np = pytest.importorskip("numpy")
    file = Path(__file__).resolve().parents[1] / "scripts/probe_vocoder.py"
    spec = importlib.util.spec_from_file_location("probe_vocoder", file)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    first = np.array([1.0, 0.0, 0.5], dtype=np.float32)
    second = first.copy()
    second[0] = -1
    stats = tool.repeats([first, second, first])
    assert stats["runs"] == 3 and stats["distinct_pcm"] == 2
    assert stats["max_delta_pcm16"] == 65535 and stats["samples"] == 3
    assert tool.repeats([first, first])["max_delta_pcm16"] == 0
    for bad in ([first], [first, first[1:]], [first, np.array([1.0, np.nan, 0.5])]):
        with pytest.raises(ValueError):
            tool.repeats(bad)


def test_factory_uses_the_deterministic_entrypoint():
    file = Path(__file__).resolve().parents[1] / "scripts/probe_vocoder.py"
    spec = importlib.util.spec_from_file_location("probe_vocoder", file)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    options = tool.factory_options(Path("test-model"))
    assert options["model_path"] == "test-model"
    assert options["device"] == "cuda" and options["gpu_id"] == 0
    assert options["enable_deterministic_inference"]
    assert options["initial_cuda_graph"] is False
    assert options["followup_cuda_graph"] is False
