"""Measure nonlocal effects of a one-slot edit with the frozen Ora FSQ codec.

Synthetic normalized inputs only. No robot interface or policy inference.
"""

import argparse
import hashlib
import importlib
import json
import random
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch

ORA = "88b958391af7f29bcbbd166727d104d45391b713"
CODE = "a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da"
WEIGHTS = "200caf41da4b27de896d8e0c8b6119055f5f0523355bcb1566e337c80ee28737"
SOURCES = {
    "loader.py": "5c96e0b3b841585ddc26d2142805cca8026c9325ac527f1e10915dd7662de670",
    "model.py": "2a35d9adc56c5668124b40a05984641e46dfa661111b028538668e2b36817a1a",
    "quantizer.py": "ff87220b4166941dea2fb93acc6d0467c7a984ebd78df5719a9436fa8bce8785",
    "transformer.py": "1ac453300cd4fdfe21aaa4e8e8ab8ded0beec7c4638aafe1eac90bd6e669fb0e",
}


def checked(path, url, expected, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path}: provide local files or use --download")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{url}: unexpected digest")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path}: unexpected digest")
    return data


def load_codec(root, download):
    # Isolate the four pinned upstream modules from the rest of the checkout.
    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp) / "_pulsespec_fsq"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, sha in SOURCES.items():
            url = f"https://raw.githubusercontent.com/amazon-far/Ora/{CODE}/ora/models/tokenizers/fsq/{name}"
            (package / name).write_bytes(checked(root / "fsq" / name, url, sha, download))
        sys.path.insert(0, tmp)
        try:
            loader = importlib.import_module("_pulsespec_fsq.loader")
        finally:
            sys.path.pop(0)
    weights = root / "action_tokenizer.pt"
    url = f"https://huggingface.co/Amazon-FAR/Ora-BF16/resolve/{ORA}/action_tokenizer.pt"
    checked(weights, url, WEIGHTS, download)
    ckpt = torch.load(str(weights), map_location="cpu", weights_only=True, mmap=True)
    model = loader.build_fsq_codec(ckpt["arguments"])
    model.load_state_dict(ckpt["model"], strict=True)
    if model.spec.fsq_levels != (8, 8, 8, 8) or model.spec.latent_positions != 5:
        raise ValueError("unexpected codec geometry")
    return model.eval()


def anchors(seed, n):
    """Five-point linear interpolants, with the two grippers in [0,1]."""
    rng = torch.Generator().manual_seed(seed)
    ends = torch.rand(n, 2, 2, 10, generator=rng)
    ends[:, :, :, :9] -= 0.5
    return torch.lerp(
        ends[:, :1], ends[:, 1:], torch.linspace(0, 1, 5)[None, :, None, None]
    ).flatten(2)


def substitutions(token, rng):
    # ID + 1 and a Cartesian grid step coincide only when there is no carry.
    yield "control", token
    for direction in [-1, 1]:
        neighbor = token + direction
        if 0 <= neighbor < 4096:
            carry = token // 8 != neighbor // 8
            yield ("carry" if carry else "unit"), neighbor
        for stride in [8, 64, 512]:
            if 0 <= ((token // stride) % 8) + direction < 8:
                yield "unit", token + direction * stride
    yield "random", (token + rng.randrange(1, 4096)) % 4096


def probe(codec, seed, n):
    tokens = codec.encode_policy_tokens(anchors(seed, n))
    changes = []
    rng = random.Random(seed)
    for i, chunk in enumerate(tokens.tolist()):
        for slot, token in enumerate(chunk):
            for kind, other in substitutions(token, rng):
                changes.append((i, slot, kind, other))
    ids = torch.tensor([r[0] for r in changes])
    edits = tokens[ids].clone()
    edits[torch.arange(len(ids)), [r[1] for r in changes]] = torch.tensor([r[3] for r in changes])

    # Fixed shapes for both baseline and perturbations, including the tail.
    def decode(x):
        pad = (-len(x)) % 64
        x = torch.cat([x, x[:1].expand(pad, -1)])
        return torch.cat([codec.decode_policy_tokens(part) for part in x.split(64)])[: len(x) - pad]

    delta = (decode(edits) - decode(tokens[ids])).reshape(-1, 5, 2, 10)
    motion = delta[:, :, :, :9].square().mean((2, 3)).sqrt()
    grip = delta[:, :, :, 9].abs().amax((1, 2))
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite action")
    rows = [
        [*r, *[round(x, 8) for x in m], round(g, 8)]
        for r, m, g in zip(changes, motion.tolist(), grip.tolist(), strict=True)
    ]
    return dict(seed=seed, tokens=tokens.tolist(), rows=rows)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".scratch/ora"))
    parser.add_argument(
        "--download", action="store_true", help="fetch verified upstream sources and checkpoint"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    codec = load_codec(args.cache, args.download)
    result = dict(
        torch=torch.__version__,
        backend="cpu",
        source=CODE,
        revision=ORA,
        weights=WEIGHTS,
        columns=[
            "anchor",
            "slot",
            "kind",
            "replacement",
            *[f"motion_rms_{i}" for i in range(5)],
            "max_gripper_change",
        ],
        probes=[probe(codec, seed, 32) for seed in range(3)],
    )
    args.out.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(sum(len(p["rows"]) for p in result["probes"]), "paired decodes")


if __name__ == "__main__":
    main()
