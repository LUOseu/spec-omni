"""Portable checks of the offline token report. No audio or accelerator required."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("view_tokens", ROOT / "scripts/view_audio_tokens.py")
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


def sample():
    return {
        "model": "fixture",
        "backend": "test",
        "clips": [
            {
                "audio_id": "clip-A",
                "seconds": 1.0,
                "source_tokens": 5,
                "frames": 80,
                "features": [0.0] * 8,
                "energy": [0.1, 0.3, 0.5, 0.1, -0.5],
                "selections": [
                    {"method": "uniform", "ratio": 0.5, "indices": [0, 2, 4]},
                    {"method": "merge", "ratio": 0.25, "indices": [1, 3]},
                ],
            }
        ],
    }


def test_offline_roundtrip_and_allowlist(tmp_path, monkeypatch):
    trace = sample()
    trace["clips"][0]["audio_id"] = "中文 </script><script>alert('BAD')</script>"
    trace["clips"][0]["raw_audio"] = "NEVER_INCLUDE"
    trace["clips"][0]["selections"][0]["other"] = "NEVER_INCLUDE"
    src, dest = tmp_path / "input.json", tmp_path / "site" / "report.html"
    src.write_text(json.dumps(trace))
    monkeypatch.setattr(sys, "argv", ["viewer", str(src), "--out", str(dest)])
    viewer.main()
    page = dest.read_text()
    assert "NEVER_INCLUDE" not in page
    assert "http://" not in page and "https://" not in page
    assert page.count("</script>") == 2
    assert "音频 Token 分布" in page and "Audio token map" in page
    public = json.loads(page.split('id="trace">')[1].split("</script>")[0])
    assert public["clips"][0]["audio_id"] == trace["clips"][0]["audio_id"]
    assert public["clips"][0]["selections"][0]["indices"] == [0, 2, 4]


@pytest.mark.parametrize(
    "change",
    [
        {"indices": [1, 2]},
        {"indices": [0, 0, 3]},
        {"indices": [1, 3, 2]},
        {"indices": [False, 1, 2]},
        {"indices": [1, 2, 5]},
        {"ratio": 0.7},
        {"method": "missing"},
    ],
)
def test_invalid_selection(change):
    data = sample()
    data["clips"][0]["selections"][0].update(change)
    with pytest.raises(ValueError):
        viewer.render(data)


def test_invalid_measurements():
    for key, value in (
        ("frames", True),
        ("energy", [0.1, 0.2]),
        ("energy", [math.nan] * 5),
        ("seconds", 0.0),
        ("features", [1.0] * 7),
        ("selections", []),
    ):
        data = sample()
        data["clips"][0][key] = value
        with pytest.raises(ValueError):
            viewer.render(data)
    data = sample()
    data["clips"][0]["selections"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        viewer.render(data)
