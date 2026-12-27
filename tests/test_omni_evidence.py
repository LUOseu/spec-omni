"""Recompute the portable claims in the audio demo from both CPU runs."""

import hashlib
import importlib.util
import json
import struct
from pathlib import Path

from pulsespec.audio_budget import METHODS, RATIOS

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_audio_snapshot():
    spec = importlib.util.spec_from_file_location("tokens", ROOT / "scripts/view_audio_tokens.py")
    viewer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(viewer)
    data = json.loads((DOCS / "audio_tokens.json").read_text())
    cache = json.loads((DOCS / "audio_cache.json").read_text())
    assert viewer.render(data) == (DOCS / "audio_tokens.html").read_text(encoding="utf-8")
    assert data["tensors"] == cache["tensors"] == 525
    assert (
        data["prior_sha256"] == "e754c56fbc0ed44955d11be137f3e4590d7239dd0c1db3897cb24a9e18b5eadd"
    )
    assert [clip["seconds"] for clip in data["clips"]] == [110.925, 56.925]
    for clip, n in zip(data["clips"], [1442, 740], strict=True):
        assert n == clip["source_tokens"]
        assert clip["frames"] // 100 * 13 + (clip["frames"] % 100 + 7) // 8 == n
        assert clip["audio_id"] == clip["audio_sha256"]
        arms = {(x["method"], x["ratio"]): x["indices"] for x in clip["selections"]}
        assert set(arms) == {(m, r) for m in METHODS for r in RATIOS}
        for method in METHODS:
            assert arms[method, 1.0] == list(range(n))
        if clip["audio_id"] == cache["audio_id"]:
            indices = arms[cache["selector"], 0.5]
            digest = hashlib.sha256(b"".join(struct.pack("<q", i) for i in indices))
            assert digest.hexdigest() == cache["selection_sha256"]
            assert len(indices) == cache["kept_tokens"] == 721
            assert len(set(indices).intersection(arms["uniform", 0.5])) == 362
    assert cache["audio_id"] == data["clips"][0]["audio_id"]
    assert cache["source_tokens"] == 1442
    assert cache["original_prompt"] - cache["compressed_prompt"] == 721
    assert cache["requests"] == cache["exact_vs_reference"] == 3
    assert cache["chunks_per_request"] == 2 and cache["encoder_batches"] == [1, 1]
    assert cache["eviction_before_request"] == 3


def test_mixed_width_evidence():
    trace = json.loads((DOCS / "audio_tokens.json").read_text())
    mixed = json.loads((DOCS / "audio_mixed.json").read_text())
    manifest = json.loads((DOCS / "audio_manifest.json").read_text())
    assert manifest["subset"] == "race-rebuilt"
    assert manifest["recordings"] == len(trace["clips"]) == 2
    assert manifest["questions"] == 7
    assert mixed["packed_equal"] and mixed["finite"]
    assert mixed["frames"] == [x["frames"] for x in trace["clips"]]
    assert mixed["output_shape"] == [sum(x["source_tokens"] for x in trace["clips"]), 2048]


def test_rl_demo_is_explicitly_synthetic():
    html = (DOCS / "bandit_demo.html").read_text(encoding="utf-8")
    assert "合成环境" in html
    reports = json.loads(html.split('id="raw">')[1].split("</script>")[0])
    assert set(reports) == {"exact", "reinforce"}
    for mode, r in reports.items():
        assert r["synthetic"] and r["estimator"] == mode
        assert r["questions"] == 1200 and r["calibration_questions"] == 240
        assert r["epochs"] == 100 and r["seeds"] == [17, 23, 42]
        assert len(r["preview"]) == 101
        for action, probabilities in r["preview"]:
            assert abs(sum(probabilities) - 1) < 1e-5
            best = max(probabilities)
            expected = (0.5, 0.75, 1.0)[probabilities.index(best)]
            assert action == (expected if best >= r["bandit"]["threshold"] else 1.0)
        assert r["bandit"]["constraint_met"]
        assert r["controls"]["supervised"]["constraint_met"]
        assert r["controls"]["supervised"]["kept_tokens"] < r["bandit"]["kept_tokens"]
