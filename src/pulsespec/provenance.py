"""Portable, path-free evidence for locally supplied model files."""

import argparse
import hashlib
import json
import re
from pathlib import Path


def fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    begin = path.stat()
    with path.open("rb") as file:
        while chunk := file.read(4 << 20):
            digest.update(chunk)
    end = path.stat()
    if (begin.st_dev, begin.st_ino, begin.st_size, begin.st_mtime_ns) != (
        end.st_dev,
        end.st_ino,
        end.st_size,
        end.st_mtime_ns,
    ):
        raise ValueError(f"{path.name} changed while computing its digest")
    return dict(bytes=begin.st_size, sha256=digest.hexdigest())


def checkpoint(folder, *, prefix=""):
    """Read each unique shard once. Include config and index metadata in the manifest."""
    root = Path(folder)
    names = {"config.json"}
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weights, dict):
            raise ValueError("expected an indexed safetensors checkpoint")
        files = {v for key, v in weights.items() if key.startswith(prefix)}
        if not files or any(
            not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", name)
            for name in files
        ):
            raise ValueError("missing matching weights or invalid shard name")
        names.update(files)
        names.add(index.name)
    elif prefix:
        raise ValueError("prefix selection requires a safetensors index")
    else:
        names.add("model.safetensors")
    return {name: fingerprint(root / name) for name in sorted(names)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output file")
    records = checkpoint(args.checkpoint, prefix=args.prefix)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(records, file, indent=2)
        file.write("\n")
    print(f"{len(records)} files, {sum(v['bytes'] for v in records.values())} bytes")
