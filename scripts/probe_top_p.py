"""Reproduce the top-p counterexample using a clean faster-qwen3-tts checkout."""

import argparse
import json
import subprocess
from pathlib import Path
from unittest.mock import patch


def measure():
    import torch
    import transformers
    from faster_qwen3_tts import sampling

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(Path(sampling.__file__).parent), *args], text=True
        ).strip()

    if git("status", "--porcelain", "--", "sampling.py"):
        raise ValueError("use a clean sampling.py")
    seed = 17
    torch.manual_seed(seed)
    probabilities = [0.6, 0.3, 0.1]
    batch = torch.tensor(probabilities).log().repeat(4096, 1)
    with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw:
        ids = sampling.sample_logits(batch, temperature=1.0, top_k=0, top_p=0.8, do_sample=True)
        distribution = draw.call_args.args[0]
    if draw.call_count != 1 or not torch.equal(
        distribution, distribution[:1].expand_as(distribution)
    ):
        raise ValueError("expected one categorical draw per repeated row")
    return dict(
        engine="faster-qwen3-tts",
        commit=git("rev-parse", "HEAD"),
        torch=torch.__version__,
        transformers=transformers.__version__,
        device="CPU",
        seed=seed,
        probabilities=probabilities,
        top_p=0.8,
        target=[2 / 3, 1 / 3, 0],
        sampling_probabilities=distribution[0].tolist(),
        counts=ids.bincount(minlength=3).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = measure()
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
