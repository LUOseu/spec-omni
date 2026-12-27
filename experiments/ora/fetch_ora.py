"""Fetch the pinned BF16 policy, drafter and prepared probes, about 23 GB total."""

import argparse
import hashlib
from pathlib import Path

POLICY = "88b958391af7f29bcbbd166727d104d45391b713"
DRAFT = "edc254f2a90b2c44d5eaeb570988ac6c915742d4"
ARTIFACTS = [
    (
        "target",
        "Amazon-FAR/Ora-BF16",
        POLICY,
        {
            "config.json": "7f56f41b6c18538bef6793272a8346af3cc96a7a62a998fd65a4aa0b4760ac13",
            "action_config.json": "146e3dabffa562a333c0b5c16baa9c8aaa084b2a174f789983583de25bc8ebcd",
            "model.safetensors": "0e2b03e6a19cdfa0ba7eb0df8831ab181622934b37a345f7688bdf3a9bad6884",
        },
    ),
    (
        "draft",
        "Amazon-FAR/Ora-DFlash2-BF16",
        DRAFT,
        {
            "config.json": "53be0fef28768a82fa213431d7cef7645421b4fae617c52c905f16d600bc23c1",
            "draft_vocab.safetensors": "56f39e4ec6b803a9e668144c7d7396071f42029a40dc18981a85e8101435f6d1",
            "model.safetensors": "5f5f71de9230ce36c118901fe0cbced08dd535298cc0ab296a1bd5fd44d27b68",
            "calibrations/heldout-probes.tar": "d1bfca3c2631f7448e3a4198acba4f60b04721c4a99bd9e00b2ee6d726de7271",
        },
    ),
]


def verify(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"{path}: wrong SHA256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for folder, repo, rev, files in ARTIFACTS:
        for name, digest in files.items():
            dest = args.root / folder / name
            if not args.check_only and not dest.exists():
                from huggingface_hub import hf_hub_download

                hf_hub_download(repo, name, revision=rev, local_dir=args.root / folder)
            verify(dest, digest)
            print(folder, name, "verified", flush=True)


if __name__ == "__main__":
    main()
