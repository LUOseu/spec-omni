"""Public records should fail closed on missing data or excessive stream error."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_evidence", ROOT / "scripts/evidence.py")
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def test_release():
    data = evidence.collect()
    assert data["wave"]["same"] == {"codes": 24, "waveform": 24, "rng": 24}
    assert evidence.markdown(data) == (ROOT / "docs/RESULTS.md").read_text()


@pytest.mark.parametrize("damage", ["missing", "large", "nan"])
def test_stream_guard(monkeypatch, damage):
    read = evidence.read

    def damaged(name):
        data = read(name)
        if name == "gdn-3090-fused":
            if damage == "missing":
                data["streams"].pop()
            else:
                data["streams"][0]["max_error"]["journal"] = (
                    float("nan") if damage == "nan" else 0.1
                )
        return data

    monkeypatch.setattr(evidence, "read", damaged)
    with pytest.raises(ValueError):
        evidence.gdn()


def test_release_hashes():
    evidence.collect()
    for path, sha in evidence.FILES.items():
        assert f"{sha}  {path}\n" in (ROOT / "results/SHA256SUMS").read_text()
        if path.endswith(".json"):
            assert isinstance(json.loads((ROOT / "results" / path).read_bytes()), dict)
