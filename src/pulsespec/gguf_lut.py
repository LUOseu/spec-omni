"""Write the same one-layer Llama fixture for a llama.cpp server."""

from pathlib import Path

from .lut import ALPHABET, matrix


def export(root):
    import gguf
    import numpy as np

    root = Path(root)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("use an empty export directory")
    root.mkdir(parents=True, exist_ok=True)
    for role in ("target", "draft"):
        writer = gguf.GGUFWriter(root / f"{role}.gguf", "llama")
        writer.add_name("PulseSpec ABCD " + role)
        writer.add_file_type(gguf.LlamaFileType.ALL_F32)
        writer.add_vocab_size(7)
        writer.add_context_length(256)
        writer.add_embedding_length(64)
        writer.add_block_count(1)
        writer.add_feed_forward_length(128)
        writer.add_head_count(1)
        writer.add_head_count_kv(1)
        writer.add_rope_dimension_count(64)
        writer.add_layer_norm_rms_eps(1e-12)
        writer.add_tokenizer_model("llama")
        writer.add_token_list([*ALPHABET, "<s>", "</s>", "<unk>"])
        writer.add_token_types(
            [gguf.TokenType.NORMAL] * 4 + [gguf.TokenType.CONTROL] * 2 + [gguf.TokenType.UNKNOWN]
        )
        writer.add_token_scores([0.0] * 7)
        writer.add_add_bos_token(False)
        writer.add_add_eos_token(False)
        writer.add_add_space_prefix(False)
        # SentencePiece falls back to IDs 1 and 2 when BOS/EOS are absent.
        # Reserve unreachable special tokens so ordinary C never ends a path.
        writer.add_bos_token_id(4)
        writer.add_eos_token_id(5)
        writer.add_unk_token_id(6)
        embedding = np.eye(7, 64, dtype=np.float32)
        table = np.full((7, 7), -1024, dtype=np.float32)
        table[:4, :4] = matrix(role == "draft")
        writer.add_tensor("token_embd.weight", embedding)
        writer.add_tensor("output.weight", table.T @ embedding / 8)
        for name in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
            writer.add_tensor(name + ".weight", np.ones(64, dtype=np.float32))
        for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            shape = (
                (64, 64)
                if name.startswith("attn")
                else (64, 128)
                if name == "ffn_down"
                else (128, 64)
            )
            writer.add_tensor(f"blk.0.{name}.weight", np.zeros(shape, dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return dict(directory=str(root), alphabet=ALPHABET, target=matrix(), draft=matrix(True))
