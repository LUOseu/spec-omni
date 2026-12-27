"""Public speech corpora for the SGLang benchmark. No dataset code is executed."""

import hashlib
import io
import json
import re
import string
import time
import urllib.error
import urllib.request
import wave
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

SOURCES = {
    "race": ("AudioMarathon/AudioMarathon", "68dd695283723a78d850895466b9a380f630b561"),
    "mmau": ("gamma-lab-umd/MMAU-test-mini", "ccd9696c0111ea7060827598f310558df0b71b0a"),
    "librispeech": ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"),
    "yodas": ("yophis/yodas2-mcqa", "0487f9c80ca7d43b0d780b0f8d354c5cdffc7e71"),
}
RACE_INDEX_HASH = "7219108ab164b832a71e3f43c530c40a7367f4a619b92384f2946c4a1487266b"
SUBSETS = {
    "race": "race-rebuilt",
    "mmau": "mmau-test-mini",
    "librispeech": "librispeech-test-other",
    "yodas": "yodas2-2mins-train",
}


def _get(url, *, maximum=16 << 20):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(maximum + 1)
            if len(data) > maximum:
                raise ValueError(f"Oversize response for {url}")
            return data
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 2 or getattr(exc, "code", 500) in (401, 403, 404):
                raise
            time.sleep(2**attempt)


def race_selection(index, paths):
    """Select complete recordings outside both published and possible fit lists."""
    indexed = sorted({row["audio_path"] for row in index})
    wavs = sorted(p for p in paths if re.fullmatch(r"test/article_\d+/audio\.wav", p))
    complete = {p for p in wavs if p.replace("audio.wav", "metadata.json") in paths}
    # Exclude every index entry, plus the first 100 actual recordings. The
    # published index and the recordings on the dataset branch disagree.
    kept = sorted(complete.difference(indexed, wavs[:100]))
    return kept, {
        "indexed": len(indexed),
        "questions_in_index": len(index),
        "indexed_available": len(set(indexed).intersection(wavs)),
        "indexed_after_100_available": len(set(indexed[100:]).intersection(wavs)),
        "wavs": len(wavs),
        "wavs_with_metadata": len(complete),
        "rebuilt_candidates": len(kept),
    }


def _qa(uid, question, choices, answer, category):
    choices = [c.strip() for c in choices]
    if (
        not 2 <= len(choices) <= 26
        or not all(choices)
        or not question.strip()
        or answer not in list(string.ascii_uppercase[: len(choices)])
    ):
        raise ValueError(f"Invalid question {uid}")
    return dict(
        id=uid,
        task="qa",
        question=question.strip(),
        choices=choices,
        answer=answer,
        category=category,
    )


def race_questions(path, meta):
    if (
        meta["audio_file"] != path
        or f"test/article_{meta['article_id']}/audio.wav" != path
        or len(meta["questions"]) != meta["questions_count"]
        or not meta["questions"]
    ):
        raise ValueError(f"Metadata does not match {path}")
    for q in sorted(meta["questions"], key=lambda q: q["question_idx"]):
        yield _qa(
            f"race-rebuilt-{meta['article_id']}-{q['question_idx']}",
            q["question"],
            q["options"],
            q["answer"],
            "race-rebuilt",
        )


def _race(limit, root, report):
    repo, rev = SOURCES["race"]
    base = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/race_audio/"
    index = _get(base + "race_benchmark.json")
    if hashlib.sha256(index).hexdigest() != RACE_INDEX_HASH:
        raise ValueError("Unexpected RACE index")
    tree = json.loads(_get(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true"))
    paths = {
        f["rfilename"].removeprefix("race_audio/"): f
        for f in tree["siblings"]
        if f["rfilename"].startswith("race_audio/test/")
    }
    selected, report["coverage"] = race_selection(json.loads(index), paths)
    if tree["sha"] != rev or len(selected) != 424:
        raise ValueError(f"Incomplete or changed RACE tree: {report['coverage']}")
    for name in selected[:limit]:
        meta = json.loads(_get(base + name.replace("audio.wav", "metadata.json")))
        digest = paths[name]["lfs"]["sha256"]
        cached = root / "audio" / (digest + ".wav")
        data = cached.read_bytes() if cached.exists() else _get(base + name, maximum=128 << 20)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected audio digest for {name}")
        yield data, race_questions(name, meta)


def _write_clip(root, data):
    with wave.open(io.BytesIO(data), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16")
        count = wav.getnframes()
        if not count or len(wav.readframes(count)) != 2 * count:
            raise ValueError("Empty or truncated waveform")
    digest = hashlib.sha256(data).hexdigest()
    relative = f"audio/{digest}.wav"
    dest = root / relative
    if not dest.exists():
        with NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
            handle.write(data)
        Path(handle.name).replace(dest)
    elif hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Corrupt cached clip {relative}")
    return digest, relative


def prepare(dataset, out, *, limit=None):
    """Write an atomic JSONL manifest and return a small reproducibility report."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if limit is None and dataset == "yodas":
        limit = 1200
    repo, revision = SOURCES[dataset]
    report = dict(subset=SUBSETS[dataset], repo=repo, revision=revision, limit=limit)
    out = Path(out)
    root = out.parent
    (root / "audio").mkdir(exist_ok=True, parents=True)
    records = _race(limit, root, report) if dataset == "race" else _parquet(dataset, limit)
    ids, clips = set(), set()
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as handle:
        temp = Path(handle.name)
        try:
            for data, questions in records:
                digest, relative = _write_clip(root, data)
                clips.add(digest)
                for q in questions:
                    if q["id"] in ids:
                        raise ValueError(f"Duplicate question {q['id']}")
                    ids.add(q["id"])
                    q.update(audio_id=digest, audio=relative)
                    handle.write(json.dumps(q, ensure_ascii=False) + "\n")
            if not ids:
                raise ValueError("No questions available")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(out)
    report.update(
        questions=len(ids),
        recordings=len(clips),
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    )
    out.with_suffix(out.suffix + ".meta.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _pcm16(samples, rate):
    import numpy as np

    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if samples.ndim != 1 or not samples.size or rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("Invalid audio array or sample rate")
    if rate != 16000:
        from scipy.signal import resample_poly

        samples = resample_poly(samples, 16000, rate)
    pcm = np.rint(samples * 32768).clip(-32768, 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm.tobytes())
    return out.getvalue()


def _decode(encoded):
    import soundfile as sf

    if not encoded["bytes"]:
        raise ValueError("Expected audio embedded in parquet")
    samples, rate = sf.read(io.BytesIO(encoded["bytes"]), dtype="float32")
    return _pcm16(samples, rate)


def _yodas_qa(number, question, label):
    parts = re.split(r"\n\s*\(([1-4])\)\s*", question)
    if parts[1::2] != list("1234") or label not in ("1", "2", "3", "4"):
        raise ValueError(f"Unknown MCQ format in YODAS row {number}")
    prompt = parts[0].strip().removesuffix("Provide only the choice number and the statement.")
    return _qa(
        f"yodas2-2mins-train-{number}", prompt, parts[2::2], "ABCD"[int(label) - 1], "speech"
    )


def _mmau_qa(row):
    meta = json.loads(row["other_attributes"])
    options = row["choices"]
    choices = []
    for label, option in zip(string.ascii_uppercase[: len(options)], options, strict=True):
        if not option.startswith(f"({label})"):
            raise ValueError(f"Unexpected choice label in MMAU {meta['id']}")
        choices.append(option[3:])
    return _qa(
        f"mmau-{meta['id']}",
        row["instruction"],
        choices,
        string.ascii_uppercase[options.index(row["answer"])],
        meta["task"],
    )


def _batches(dataset):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo, rev = SOURCES[dataset]
    files = {
        "mmau": ["test_mini.parquet"],
        "librispeech": ["other/test/0000.parquet"],
        "yodas": [f"2mins/train-{i:05d}-of-00035.parquet" for i in range(35)],
    }[dataset]
    for name in files:
        path = hf_hub_download(repo, name, revision=rev, repo_type="dataset", token=False)
        with pq.ParquetFile(path) as table:
            yield from table.iter_batches(batch_size=1, use_threads=False)


def _parquet(dataset, limit):
    for number, batch in enumerate(islice(_batches(dataset), limit)):
        if dataset == "yodas":
            # Keep long arrays out of Python lists. Rows have up to 1.92M samples.
            data = _pcm16(
                batch.column("audio_array")[0].values.to_numpy(),
                batch.column("sampling_rate")[0].as_py(),
            )
            question = _yodas_qa(
                number, batch.column("question")[0].as_py(), batch.column("label")[0].as_py()
            )
        elif dataset == "mmau":
            row = batch.to_pylist()[0]
            data, question = _decode(row["context"]), _mmau_qa(row)
        else:
            row = batch.to_pylist()[0]
            data = _decode(row["audio"])
            question = dict(
                id=f"libri-test-other-{row['id']}",
                task="asr",
                question="Transcribe this audio in English. Return just the transcript.",
                answer=row["text"].strip(),
                category="test-other",
            )
        yield data, [question]
