"""Llama.cpp should see the same residual identity and exact transition table."""

import json

import pytest

from pulsespec.cli import main
from pulsespec.lut import matrix


def test_gguf_export(tmp_path, capsys):
    gguf = pytest.importorskip("gguf")
    import numpy as np

    assert main(["lut", "gguf", "--directory", str(tmp_path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["alphabet"] == "ABCD"
    for role in ("target", "draft"):
        reader = gguf.GGUFReader(tmp_path / f"{role}.gguf")
        tensors = {t.name: t.data for t in reader.tensors}
        embed = tensors["token_embd.weight"]
        assert reader.get_field("tokenizer.ggml.eos_token_id").contents() == 5
        assert np.array_equal(embed[:4], np.eye(4, 64))
        logits = 8 * embed[:4] @ tensors["output.weight"].T
        assert logits.shape == (4, 7)
        assert np.exp(logits[:, 4:]).sum() == 0.0
        assert np.array_equal(logits[:, :4], matrix(role == "draft"))
        assert not any(
            t.any() for name, t in tensors.items() if name.startswith("blk.") and "norm" not in name
        )
        assert not reader.get_field("tokenizer.ggml.add_bos_token").contents()
    assert main(["lut", "gguf", "--directory", str(tmp_path)]) == 2


def test_llama_metrics_count_real_proposals(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_lut_llama as bench

    metrics = bench.counters(
        "# comment\nllamacpp:spec_decode_num_drafts_total 128\n"
        "llamacpp:spec_decode_num_draft_tokens_total 144\n"
        "llamacpp:spec_decode_num_accepted_tokens_total 42\n"
        "llamacpp:tokens_predicted_total 600\nllamacpp:tokens_predicted_seconds_total 12.2"
    )
    assert metrics == dict(drafts=128, proposed=144, accepted=42, generated=600)
    with pytest.raises(ValueError):
        bench.counters("llamacpp:tokens_predicted_total 1")
