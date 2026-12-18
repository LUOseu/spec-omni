import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if transformers.__version__ != "5.11.0":
    pytest.skip("requires transformers 5.11.0", allow_module_level=True)

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel  # noqa: E402

from pulsespec.hybrid import Trial, prepare_cache_  # noqa: E402


@torch.inference_mode()
def exercise(device, mode):
    torch.manual_seed(100)
    torch.set_num_threads(2)
    cfg = Qwen3_5TextConfig(
        hidden_size=64,
        vocab_size=128,
        num_hidden_layers=2,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
        },
    )
    model = Qwen3_5TextModel(cfg).eval().to(device)
    ids = torch.arange(16, device=device).unsqueeze(0)
    prefill = model(input_ids=ids[:, :7], use_cache=True)
    for n in range(7):
        base = prepare_cache_(copy.deepcopy(prefill.past_key_values))
        control = prepare_cache_(copy.deepcopy(prefill.past_key_values))
        trial = Trial(model, base, mode=mode)
        out = trial.verify(ids[:, 7:13])
        assert base.get_seq_length() == 7
        for name in ["conv_states", "recurrent_states"]:
            assert torch.equal(getattr(base.layers[0], name), getattr(control.layers[0], name))
        with pytest.raises(ValueError):
            trial.commit_(7)
        trial.commit_(n)
        assert base.get_seq_length() == 7 + n
        with pytest.raises(RuntimeError):
            trial.commit_(n)
        for t in range(n):
            ar = model(input_ids=ids[:, 7 + t : 8 + t], past_key_values=control, use_cache=True)
            torch.testing.assert_close(
                out[:, t : t + 1], ar.last_hidden_state, atol=2e-5, rtol=2e-5
            )
        for name in ["conv_states", "recurrent_states"]:
            torch.testing.assert_close(
                getattr(base.layers[0], name),
                getattr(control.layers[0], name),
                atol=2e-5,
                rtol=2e-5,
            )

        # A new correction token should see exactly the committed prefix.
        def next_hidden(cache):
            return model(
                input_ids=ids[:, 14:15], past_key_values=cache, use_cache=True
            ).last_hidden_state

        torch.testing.assert_close(next_hidden(base), next_hidden(control), atol=2e-5, rtol=2e-5)


def test_portable():
    exercise("cpu", "portable")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
@pytest.mark.parametrize("mode", ["snapshots", "replay", "journal"])
def test_device(mode):
    exercise("cuda", mode)


@torch.inference_mode()
def test_greedy_correction_and_eos():
    from pulsespec.hybrid import greedy_round

    cfg = Qwen3_5TextConfig(
        hidden_size=64,
        vocab_size=128,
        num_hidden_layers=2,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
        },
    )
    model = Qwen3_5TextModel(cfg).eval()

    def head(hidden):
        return torch.nn.functional.one_hot(torch.tensor([[4, 5, 6, 7]]), 128).float()

    for draft, eos, expected, next_id in [
        ([4, 5, 6], None, [3, 4, 5, 6], 7),
        ([4, 8, 6], None, [3, 4], 5),
        ([9, 5, 6], None, [3], 4),
        ([4, 5, 6], 4, [3, 4], None),
        ([4, 5, 6], 3, [3], None),
    ]:
        cache = prepare_cache_(
            model(input_ids=torch.arange(6)[None], use_cache=True).past_key_values
        )
        committed, pending = greedy_round(
            model, head, cache, torch.tensor([[3]]), torch.tensor([draft]), mode="portable", eos=eos
        )
        assert committed.tolist() == [expected]
        assert cache.get_seq_length() == 6 + len(expected)
        assert (pending.item() if pending is not None else None) == next_id


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_same_kernel():
    from pulsespec.hybrid import triton_decode

    with torch.inference_mode():
        cfg = Qwen3_5TextConfig(
            hidden_size=64,
            vocab_size=128,
            num_hidden_layers=2,
            intermediate_size=96,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 1, 1],
                "partial_rotary_factor": 0.5,
            },
        )
        net = Qwen3_5TextModel(cfg).eval().cuda()
        ids = torch.arange(16, device="cuda")[None]
        cache = prepare_cache_(net(input_ids=ids[:, :7], use_cache=True).past_key_values)
        a, b, c = (copy.deepcopy(cache) for _ in range(3))
        with triton_decode(net):
            seq = torch.cat(
                [
                    net(input_ids=t, past_key_values=a, use_cache=True).last_hidden_state
                    for t in ids[:, 7:12].split(1, 1)
                ],
                1,
            )
            block = net(input_ids=ids[:, 7:12], past_key_values=b, use_cache=True).last_hidden_state
            trial = Trial(net, c)
            replay = trial.verify(ids[:, 7:12])
            trial.commit_(5)
        torch.testing.assert_close(seq, block, atol=2e-5, rtol=2e-5)
        assert torch.equal(replay, block)
        assert torch.equal(c.layers[0].recurrent_states, b.layers[0].recurrent_states)
