"""Cross-check the portable proposal model against the pinned upstream CPU reference."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

from pulsespec.ora import ACTION_END, ACTION_START, THINK, DFlash2


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hashes = {
        "pdl.py": "76952ed39669070e888b04ace7118cabde22929c5e5524771179fe5afc9c7b77",
        "dflash.py": "2fc39672088e7742c14185b881c9cb9511c5d0106fd6bb940ddf5e046fde30f5",
        "fp8_weights.py": "8fd524c37810a936de26b64068e1f2cb62db52ce33d05a071c6915b31166a073",
    }
    for name, value in hashes.items():
        p = args.checkout / "ora/inference/trtllm" / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != value:
            raise ValueError(f"wrong upstream revision: {name}")
    sys.path.insert(0, str(args.checkout.resolve()))
    from ora.inference.trtllm.dflash import DFlashDrafter, DFlashDrafterWeights

    torch.set_num_threads(4)
    with safe_open(args.model / "model.safetensors", framework="pt") as f:
        embedding = f.get_tensor("model.language_model.embed_tokens.weight")
        head = f.get_tensor("lm_head.weight")
        ours = DFlash2(args.draft, embedding, head)
        loaded = DFlashDrafterWeights.load(
            args.draft, lm_head=head, device="cpu", dtype=torch.bfloat16, precision="bf16"
        )
        reference = DFlashDrafter(loaded, embed_tokens=embedding, lm_head=head, capacity_rows=128)
        result = dict(
            upstream=hashes,
            torch=torch.__version__,
            draft_vocab=ours.vocab.numel(),
            action_overlap=int(((ours.vocab >= ACTION_START) & (ours.vocab < ACTION_END)).sum()),
            tests=[],
        )
        torch.manual_seed(17)
        for count in (12, 5, 20):
            features = torch.randn(count, 8, 4096, dtype=torch.bfloat16)
            ours.ingest(features)
            reference.ingest(reference.rows, features)
            anchor = torch.tensor(THINK)
            reference.anchor_row.fill_(reference.rows)
            reference.anchor_token.copy_(anchor)
            gold = reference.draft_scores(reference.rows + 16)
            unary, idx = gold.float().topk(16, dim=-1)
            path, _ = reference.select_drafts(unary, reference.draft_vocab[idx])
            actual = ours.scores(anchor)
            guess = ours.propose(anchor, 15)
            result["tests"].append(
                dict(
                    rows=reference.rows,
                    max_abs=float((actual - gold).abs().max()),
                    top_equal=int((actual.argmax(-1) == gold.argmax(-1)).sum()),
                    oracle=path.tolist(),
                    ours=guess.tolist(),
                )
            )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
    if any(t["oracle"] != t["ours"] for t in result["tests"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
