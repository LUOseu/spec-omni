"""Portable cache probes examine identifiers and never infer downstream hit rates."""

import json

import pytest

from pulsespec.cli import main


def write(folder, name, keys, ids=("a", "b", "a", "b")):
    path = folder / (name + ".json")
    path.write_text(
        json.dumps(
            dict(
                namespace=name,
                rows=[
                    dict(audio_id=clip, media_hash=key) for clip, key in zip(ids, keys, strict=True)
                ],
            )
        )
    )
    return str(path)


@pytest.mark.parametrize(
    "keys, verdict, status",
    [
        (["1", "2", "1", "2"], "ISOLATED", 0),
        (["sensitive", "2", "sensitive", "2"], "ALIASED", 1),
        (["1", "1", "1", "1"], "ALIASED", 1),
        (["1", "2", "3", "2"], "UNSTABLE", 1),
    ],
)
def test_cache_key_gate(tmp_path, keys, verdict, status, capsys):
    a = write(tmp_path, "half", ["sensitive", "private", "sensitive", "private"])
    b = write(tmp_path, "quarter", keys)
    assert main(["audit-cache", a, b]) == status
    report = capsys.readouterr().out
    assert "sensitive" not in report and "private" not in report
    result = json.loads(report)
    assert result["verdict"] == verdict
    assert result["recordings"] == 2
    assert result["observations"] == 8
    assert result["hits"] == "unobserved"


def test_invalid_and_insufficient_cache_records(tmp_path, capsys):
    a = write(tmp_path, "a", ["only"], ("one",))
    b = write(tmp_path, "b", ["other"], ("one",))
    assert main(["audit-cache", a, b]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "INCONCLUSIVE"
    for mismatch in [
        a,
        write(tmp_path, "c", ["invalid"], ("two",)),
        write(tmp_path, "d", [""], ("one",)),
        write(tmp_path, "e", [False], ("one",)),
        write(tmp_path, "f", ["1", "2"], ("one", "one")),
    ]:
        assert main(["audit-cache", a, mismatch]) == 2
