"""Audit whether two prepared manifests represent the same questions and PCM16 inputs."""

import argparse
import hashlib
import io
import json
import sys
import wave
from array import array
from pathlib import Path

from pulsespec.audio_bench import read_manifest


def decode(row):
    raw = row["audio"].read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["audio_id"]:
        raise ValueError("recording checksum mismatch")
    with wave.open(io.BytesIO(raw)) as wav:
        samples = array("h", wav.readframes(wav.getnframes()))
        if len(samples) != wav.getnframes():
            raise ValueError("truncated samples")
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def compare(reference, candidate):
    left, right = map(read_manifest, (reference, candidate))
    mapping, reverse = {}, {}
    mismatches = []
    samples = 0
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("id", "prompt", "task", "category", "answer")):
            raise ValueError("question, order or answer changed")
        x, y = a["audio_id"], b["audio_id"]
        if x in mapping:
            if mapping[x] != y:
                raise ValueError("question grouping changed")
            continue
        if y in reverse:
            raise ValueError("candidate merged distinct recordings")
        mapping[x], reverse[y] = y, x
        aa, bb = decode(a), decode(b)
        if len(aa) != len(bb):
            raise ValueError("clip duration changed")
        samples += len(aa)
        if x != y:
            first = None
            different = maximum = 0
            for i, (lval, rval) in enumerate(zip(aa, bb, strict=True)):
                if lval != rval:
                    if first is None:
                        first = dict(offset=i, reference=lval, candidate=rval)
                    different += 1
                    maximum = max(maximum, abs(lval - rval))
            mismatches.append(
                dict(
                    reference_hash=x,
                    candidate_hash=y,
                    samples=len(aa),
                    different=different,
                    maximum=maximum,
                    first=first,
                )
            )
    return dict(
        reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        questions=len(left),
        recordings=len(mapping),
        samples=samples,
        unequal=mismatches,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.reference, args.candidate)
        with args.out.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, wave.Error) as error:
        parser.error(str(error))
    print(report["recordings"], "recordings,", len(report["unequal"]), "changed digests")
    raise SystemExit(int(bool(report["unequal"])))
