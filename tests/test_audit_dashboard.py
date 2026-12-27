"""Static assets must track the audited data and run without remote resources."""

import hashlib
import importlib.util
import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/audit_dashboard.py"


@pytest.fixture
def renderer():
    spec = importlib.util.spec_from_file_location("audit_dashboard", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class External(HTMLParser):
    def __init__(self):
        super().__init__()
        self.loaded = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "src" in values or tag in ("iframe", "object", "form", "link", "base"):
            self.loaded.append((tag, attrs))
        assert not any(k.startswith("on") for k in values)


def test_deterministic_offline_view_and_closed_inputs(renderer):
    source = ROOT / "docs/audits/summary.json"
    tag = "2026-12-27T13:00:00Z"
    result = renderer.render(tag)
    assert tag in result
    assert hashlib.sha256(source.read_bytes()).hexdigest() in result
    assert "docs/audits/summary.json" in result
    assert result == renderer.render(tag)
    parser = External()
    parser.feed(result)
    assert not parser.loaded
    assert "https://cdn" not in result and "{{PAYLOAD}}" not in result
    assert "innerHTML" not in result


def test_replay_thresholds_are_computed_from_chunk_arrivals(renderer):
    data = renderer.dashboard_data()
    study = json.loads((ROOT / "docs/audits/summary.json").read_text())
    for arm in "ab":
        groups = data["delay"][arm]
        assert [len(g) for g in groups] == [64] * 5
        assert [sum(t > 100 for t in group) for group in groups] == study["omni_live"][arm][
            "stream"
        ]["stalls_with_100_ms"]
    assert len(data["histograms"]) == 48
    for row in data["histograms"]:
        assert len(row["paths"]) == len(row["counts"]) == len(row["target"])
        assert sum(row["counts"]) == 4096


def test_script_escape_keeps_untrusted_text_as_data(renderer):
    danger = "</script><img src=x onerror=alert(0)>&\u2028"
    encoded = renderer.embedded({"data": danger})
    assert "<" not in encoded and "&" not in encoded
    assert json.loads(encoded)["data"] == danger


def test_checked_in_view_is_current(renderer):
    path = ROOT / "docs/auditor.html"
    renderer.verify(path)


def test_dashboard_shows_vllm_coverage_without_merging_sglang_counts(renderer):
    data = renderer.dashboard_data()
    assert data["slots"]["ngram"]["partial_rounds"] == 4
    assert data["vllmSlots"]["ngram"]["partial_min"] == 2
    assert data["vllmSlots"]["ngram"]["rounds"] == 24
    assert len(data["vllmSampling"]) == 6
    for case in data["vllmSampling"]:
        assert case["fine"]["df"] == 63
        assert case["projected"]["df"] == 15
