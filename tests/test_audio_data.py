import hashlib
import io
import json
import wave

import pytest

from pulsespec import audio_data as ad


def wav_bytes():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(b"\x00\x00\x00\x01" * 800)
    return buf.getvalue()


def test_exclude_missing_and_possible_fit_groups():
    wavs = [f"test/article_{i}/audio.wav" for i in range(1000, 1104)]
    paths = wavs + [name.replace("audio.wav", "metadata.json") for name in wavs[:-1]]
    index = [{"audio_path": wavs[100]}, {"audio_path": "test/article_89/audio.wav"}]
    selected, info = ad.race_selection(index, paths)
    assert selected == wavs[101:103]
    assert info["indexed_available"] == 1
    assert info["wavs_with_metadata"] == 103


def test_rebuilt_race_manifest(tmp_path, monkeypatch):
    data = wav_bytes()
    digest = hashlib.sha256(data).hexdigest()
    tree = {"sha": ad.SOURCES["race"][1], "siblings": []}
    for i in range(1000, 1524):
        for suffix in ("audio.wav", "metadata.json"):
            tree["siblings"].append(
                {"rfilename": f"race_audio/test/article_{i}/{suffix}", "lfs": {"sha256": digest}}
            )
    questions = [
        {"question_idx": n, "question": "Why?", "options": list("1234"), "answer": "D"}
        for n in (33, 22)
    ]
    metadata = dict(
        audio_file="test/article_1100/audio.wav",
        article_id=1100,
        questions=questions,
        questions_count=2,
    )
    monkeypatch.setattr(ad, "RACE_INDEX_HASH", hashlib.sha256(b"[]").hexdigest())

    def get(url, **kwargs):
        if "blobs=true" in url:
            return json.dumps(tree)
        if "race_benchmark.json" in url:
            return b"[]"
        assert "/article_1100/" in url
        return data if url.endswith("/audio.wav") else json.dumps(metadata)

    monkeypatch.setattr(ad, "_get", get)
    manifest = tmp_path / "test.jsonl"
    summary = ad.prepare("race", manifest, limit=1)
    assert summary["questions"] == 2 and summary["recordings"] == 1
    assert summary == json.loads((tmp_path / "test.jsonl.meta.json").read_text())
    rows = [json.loads(v) for v in manifest.read_text().splitlines()]
    assert rows[0]["id"] == "race-rebuilt-1100-22"
    assert rows[0]["audio_id"] == rows[1]["audio_id"] == digest
    assert rows[0]["choices"] == list("1234")
    wav = tmp_path / rows[0]["audio"]
    assert wav.read_bytes() == data
    wav.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        ad.prepare("race", manifest, limit=1)
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == summary["sha256"]
    with pytest.raises(ValueError, match="Metadata"):
        list(ad.race_questions("test/article_1101/audio.wav", metadata))


def test_yodas_format_and_label():
    prompt = "Where? Provide only the choice number and the statement.\n(1) A\n(2) B\n(3) C\n(4) D"
    question = ad._yodas_qa(91, prompt, "3")
    assert question["question"] == "Where?"
    assert question["choices"] == list("ABCD")
    assert question["answer"] == "C"
    with pytest.raises(ValueError):
        ad._yodas_qa(0, prompt, "0")
    with pytest.raises(ValueError):
        ad._yodas_qa(0, prompt.replace("(3)", "(2)"), "2")


@pytest.mark.parametrize("count", (2, 4, 5, 8))
def test_mmau_variable_options(count):
    choices = [f"({letter}) music" for letter in "ABCDEFGH"[:count]]
    row = {
        "other_attributes": '{"task": "music", "id": "test"}',
        "instruction": "Genre?",
        "choices": choices,
        "answer": choices[-1],
    }
    question = ad._mmau_qa(row)
    assert question["category"] == "music"
    assert question["answer"] == "ABCDEFGH"[count - 1]
    assert question["choices"] == ["music"] * count


def test_parquet_shards(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("soundfile")
    clips = {
        "yodas": {
            "audio_array": [0.1] * 1800,
            "sampling_rate": 16000,
            "question": "Choose.\n(1) cat\n(2) bird\n(3) fox\n(4) dog",
            "label": "4",
        },
        "librispeech": {"audio": {"bytes": wav_bytes()}, "id": "abc", "text": "TRANSCRIPT"},
        "mmau": {
            "context": {"bytes": wav_bytes()},
            "other_attributes": '{"task":"sound","id":"abc"}',
            "instruction": "Object?",
            "choices": ["(A) flute", "(B) piano"],
            "answer": "(A) flute",
        },
    }
    shard = tmp_path / "batch.parquet"
    for dataset, row in clips.items():
        pq.write_table(pa.Table.from_pylist([row, row]), shard)
        monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **kw: shard)
        dest = tmp_path / f"{dataset}.jsonl"
        ad.prepare(dataset, dest, limit=1)
        result = json.loads(dest.read_bytes())
        assert result["answer"] == {"mmau": "A", "librispeech": "TRANSCRIPT", "yodas": "D"}[dataset]
        assert result["task"] == ("asr" if dataset == "librispeech" else "qa")
        with wave.open(str(tmp_path / result["audio"]), "rb") as wav:
            assert wav.getparams()[:3] == (1, 2, 16000)


def test_audio_validation_and_resample(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    with pytest.raises(ValueError):
        ad._pcm16(np.array([1.0, np.nan]), 16000)
    data = ad._pcm16(np.zeros((800, 2)), 8000)
    with wave.open(io.BytesIO(data), "rb") as wav:
        assert wav.getparams()[:4] == (1, 2, 16000, 1600)
    with pytest.raises(ValueError):
        ad._write_clip(tmp_path, data[:-1])


def test_compare_prepared_clips_measures_sample_units_and_counts_repeats_once(
    tmp_path, monkeypatch
):
    import hashlib
    import struct
    import wave
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_audio_inputs import compare

    def write(name, samples):
        wav = tmp_path / (name + ".wav")
        with wave.open(str(wav), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", ""))
            file.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        data = dict(
            audio=wav.name,
            audio_id=hashlib.sha256(wav.read_bytes()).hexdigest(),
            category="music",
            task="qa",
            question="Q",
            choices=["a", "b"],
            answer="A",
        )
        manifest = tmp_path / (name + ".jsonl")
        manifest.write_text("".join(json.dumps(dict(data, id=str(i))) + "\n" for i in range(2)))
        return manifest

    a = write("a", [0, 1, -1, 32767])
    b = write("b", [0, 2, -1, -32768])
    assert compare(a, a)["unequal"] == []
    changed = compare(a, b)
    assert changed["recordings"] == 1 and changed["samples"] == 4 and changed["questions"] == 2
    assert changed["unequal"][0]["maximum"] == 65535
    assert changed["unequal"][0]["different"] == 2
    assert changed["unequal"][0]["first"] == dict(offset=1, reference=1, candidate=2)
    with pytest.raises(ValueError):
        compare(a, write("c", [0]))
    b.write_text(b.read_text().replace('"Q"', '"Changed"'))
    with pytest.raises(ValueError):
        compare(a, b)
