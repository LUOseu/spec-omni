"""A post-run digest is distinguishable from a digest captured at measurement."""

import hashlib
import json

import pytest


def test_selected_weight_shards_and_no_absolute_paths(tmp_path):
    from pulsespec.provenance import checkpoint

    files = {"config.json": b"{}", "first.safetensors": b"one", "second.safetensors": b"two"}
    for path, data in files.items():
        (tmp_path / path).write_bytes(data)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps(
            {
                "weight_map": {
                    "thinker.a": "first.safetensors",
                    "thinker.b": "first.safetensors",
                    "talker.c": "second.safetensors",
                }
            }
        )
    )
    result = checkpoint(tmp_path, prefix="thinker.")
    assert set(result) == {"config.json", "model.safetensors.index.json", "first.safetensors"}
    assert result["first.safetensors"] == {"bytes": 3, "sha256": hashlib.sha256(b"one").hexdigest()}
    assert str(tmp_path) not in json.dumps(result)
    with pytest.raises(ValueError):
        checkpoint(tmp_path, prefix="unknown.")
    for name in ("../escape.safetensors", "/absolute.safetensors", "unexpected.txt"):
        index.write_text(json.dumps({"weight_map": {"thinker.c": name}}))
        with pytest.raises(ValueError):
            checkpoint(tmp_path)


def test_single_file_checkpoint(tmp_path):
    from pulsespec.provenance import checkpoint

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    assert set(checkpoint(tmp_path)) == {"config.json", "model.safetensors"}
    with pytest.raises(ValueError):
        checkpoint(tmp_path, prefix="thinker.")


def test_new_known_law_and_slot_records_expose_reference_type(capsys):
    from pulsespec.cli import main
    from pulsespec.lut import report

    law = report([256] * 16, 0.001)
    assert law["ground_truth_type"] == "analytical_distribution"
    assert main(["audit-lut", "--case", "residual"]) == 0
    suite = json.loads(capsys.readouterr().out)
    assert suite["cases"]["residual"]["ground_truth_type"] == "analytical_distribution"
    assert main(["audit-ssm"]) == 0
    program = json.loads(capsys.readouterr().out)
    assert program["ground_truth_type"] == "synthetic_program"
    assert program["source"] == "simulation"
