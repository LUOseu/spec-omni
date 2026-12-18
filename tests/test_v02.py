"""Mutation tests for the release's paired controls."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release02", ROOT / "scripts/release.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)


def test_graph_counters():
    data = e.read("tts-routes")
    e.routes(data)
    data["pairs"][3]["upstream"]["residual_graph"] = 1
    with pytest.raises(ValueError, match="graph counts"):
        e.routes(data)
    data = e.read("tts-transfer")
    data["pairs"][2]["segmented"]["outer_graph"] = 0
    with pytest.raises(ValueError, match="graph counts"):
        e.graph_calls(data)


def test_warmups_derived():
    data = e.read("tts-presets")
    data["runs"]["segmented"]["setup"][0]["ms"] = 8132.0
    assert e.modes(data)["segmented"]["setup"] == 8.132


@pytest.mark.parametrize("bad", ["anchor", "mode", "shape", "count"])
def test_bad_proposal(monkeypatch, bad):
    read = e.read

    def changed(name):
        data = read(name)
        runs = data["records"][0]["runs"]
        if bad == "anchor":
            runs[0]["rounds"][0]["inputs"][0] = -1
        if bad == "mode":
            runs[0]["mode"] = "missing"
        if bad == "shape":
            runs[0]["actions"][0].pop()
        if bad == "count":
            runs[1]["rounds"][0]["committed"] = 0
        return data

    monkeypatch.setattr(e, "read", changed)
    with pytest.raises(ValueError):
        e.ora_generated()


def test_oracle_required(monkeypatch):
    read = e.read

    def damaged(name, *args):
        data = read(name, *args)
        if name == "dflash-oracle":
            data["tests"] = []
        return data

    monkeypatch.setattr(e, "read", damaged)
    with pytest.raises(ValueError, match="draft control"):
        e.collect()


def test_latest_manifest():
    data = e.collect()
    assert e.rendering(data) == (ROOT / "docs/V02_RESULTS.md").read_text()
    expected = "".join(f"{v}  {k}\n" for k, v in sorted(e.FILES.items()))
    assert expected == (e.D / "SHA256SUMS").read_text()
