"""Portable recurrent-state conformance test and optional CUDA kernel comparison."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch

from pulsespec.gdn import Block, reference, replay_


def fixture(seed, b, h, t, v, k):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(*shape, generator=gen)

    def unit(n):
        return torch.nn.functional.normalize(rand(b, h, t, n).double() * 2 - 1, dim=-1).float()

    return (
        rand(b, h, v, k) - 0.5,
        Block(unit(k), unit(k), rand(b, h, t, v) * 2 - 1, 0.8 + 0.2 * rand(b, h, t), rand(b, h, t)),
    )


def digest(tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def err(x, y):
    error = float((x.cpu() - y.cpu()).abs().max())
    if not math.isfinite(error):
        raise ValueError("nonfinite stream or fixture")
    return error


def oracle(s, data, cuts):
    # FP64 reductions, rounded once at the end so x86 and ARM fixtures can
    # be compared byte-for-byte before using a tolerance on device outputs.
    state = s.double()
    final = state
    ys = []
    for i in range(data.q.shape[2]):
        q, k, v, a, b = (x[:, :, i].double() for x in data)
        state = state * a[..., None, None]
        r = v - torch.einsum("bhvk,bhk->bhv", state, k)
        state = state + torch.einsum("bhv,bhk->bhvk", b[..., None] * r, k)
        ys.append(torch.einsum("bhvk,bhk->bhv", state, q))
        final = torch.where((cuts > i)[:, None, None, None], state, final)
    return torch.stack(ys, dim=2).float(), final.float()


def conformance(device, seed, allow_fusion=False):
    t = 8
    s0, block = fixture(seed, t + 1, 2, t, 37, 64)
    cuts = torch.arange(t + 1, dtype=torch.int32)
    y0, c0 = oracle(s0, block, cuts)
    # A row-by-row, physically truncated check of each length, including zero.
    for n in range(1, t + 1):
        clipped = Block(*(x[n : n + 1, :, :n].contiguous() for x in block))
        _, truncated = reference(s0[n : n + 1], clipped, cuts[n : n + 1])
        torch.testing.assert_close(c0[n : n + 1], truncated, atol=1e-6, rtol=1e-6)
    s = s0.to(device)
    data = Block(*(x.to(device) for x in block))
    lengths = cuts.to(device)
    y, c = reference(s, data, lengths)
    result = dict(
        seed=seed,
        inputs=digest([s0, *block, cuts]),
        cpu_reference=digest([y0, c0]),
        errors=dict(
            portable_output=err(y, y0),
            portable_state=err(c, c0),
            portable_replay=err(replay_(s.clone(), data, lengths), c0),
        ),
    )
    if device == "cuda":
        from pulsespec.triton_gdn import Verifier

        for label in ["snapshots", "replay", "journal"]:
            verifier = Verifier(s.clone(), data, mode=label, allow_fusion=allow_fusion)
            out = verifier.verify()
            result["errors"][label + "_read_only"] = err(verifier.state, s)
            verifier.commit_(lengths)
            result["errors"][label + "_output"] = err(out, y0)
            result["errors"][label + "_state"] = err(verifier.state, c0)
    return result


def capture(fn):
    for _ in range(4):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(10):
        graph.replay()
    return graph


def measure(graph, inner):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(inner):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / inner


def bench(b, t, cut, reps, allow_fusion):
    from pulsespec.triton_gdn import Verifier

    s0, block = fixture(17, b, 32, t, 128, 128)
    cuts = torch.full((b,), cut, dtype=torch.int32)
    y0, c0 = oracle(s0, block, cuts)
    s = s0.cuda()
    data = Block(*(x.cuda() for x in block))
    lengths = cuts.cuda()
    row = dict(batch=b, steps=t, accepted=cut, state_bytes=s.numel() * 4, errors={})
    # Two kernels in all variants, no host decisions inside the timed graph.
    variants = ["snapshots", "replay", "journal"]
    graphs, workspaces = {}, {}
    for key in variants:
        verifier = Verifier(s.clone(), data, mode=key, allow_fusion=allow_fusion)
        out = verifier.verify()
        verifier.commit_(lengths)
        row["errors"][key + "_state"] = err(verifier.state, c0)
        row["errors"][key + "_output"] = err(out, y0)

        def run(verifier=verifier):
            verifier.verify()
            verifier._commit_validated(lengths)

        workspaces[key] = verifier
        graphs[key] = capture(run)
        row[key] = dict(extra_state_bytes=verifier.snap.numel() * 4, us=[])
    for i in range(reps):
        start = i % len(variants)
        for key in variants[start:] + variants[:start]:
            row[key]["us"].append(measure(graphs[key], 40))
    for key in variants[1:]:
        row["errors"][key + "_stream"] = err(workspaces[key].state, workspaces["snapshots"].state)
    row["journal_speedup"] = statistics.median(row["snapshots"]["us"]) / statistics.median(
        row["journal"]["us"]
    )
    row["speedup"] = statistics.median(row["snapshots"]["us"]) / statistics.median(
        row["replay"]["us"]
    )
    return row


def stream(seed, dtype, allow_fusion):
    """Changing inputs and mixed prefix lengths, compare every committed state."""
    from pulsespec.triton_gdn import Verifier

    b, h, t, v, k = 9, 3, 8, 47, 128
    s0, block = fixture(seed, b, h, t, v, k)
    data = Block(*(x.to(device="cuda", dtype=dtype) for x in block))
    variants = [
        Verifier(s0.cuda(), data, mode=key, allow_fusion=allow_fusion)
        for key in ["snapshots", "replay", "journal"]
    ]
    report = dict(
        seed=seed,
        dtype=str(dtype),
        steps=64,
        different=0,
        max_error={"replay": 0.0, "journal": 0.0},
        first=None,
    )
    for i in range(report["steps"]):
        _, new = fixture(1000 * seed + i + 1, b, h, t, v, k)
        for dst, src in zip(data, new, strict=True):
            dst.copy_(src)
        cuts = (torch.arange(b, device="cuda", dtype=torch.int32) + i) % (t + 1)
        for variant in variants:
            variant.verify()
            variant.commit_(cuts)
        for variant in variants[1:]:
            delta = max(
                err(variant.state, variants[0].state), err(variant.output, variants[0].output)
            )
            report["max_error"][variant.mode] = max(report["max_error"][variant.mode], delta)
            if delta:
                report["different"] += 1
                if report["first"] is None:
                    report["first"] = [i, variant.mode]
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "npu", "cuda"], default="cpu")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--allow-fusion", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = dict(torch=torch.__version__, backend=args.device)
    if args.device == "npu":
        import torch_npu

        result.update(extension=torch_npu.__version__, device=torch.npu.get_device_name(0))
    if args.device == "cuda":
        import triton

        result.update(
            cuda=torch.version.cuda, triton=triton.__version__, device=torch.cuda.get_device_name(0)
        )
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.device == "cuda":
        result["conformance_allow_fusion"] = args.allow_fusion
    result["checks"] = [conformance(args.device, i, args.allow_fusion) for i in range(3)]
    result["cases"] = []
    if args.bench:
        if args.device != "cuda":
            parser.error("--bench requires CUDA")
        result["allow_fusion"] = args.allow_fusion
        result["streams"] = [
            stream(seed, dtype, args.allow_fusion)
            for seed in range(3)
            for dtype in [torch.float32, torch.bfloat16, torch.float16]
        ]
        for b in [1, 8, 32]:
            for t in [4, 8, 16]:
                for cut in [0, t // 2, t]:
                    row = bench(b, t, cut, 15, args.allow_fusion)
                    print(b, t, cut, round(row["speedup"], 3), flush=True)
                    result["cases"].append(row)
    ok = all(e <= 1e-4 for c in result["checks"] + result["cases"] for e in c["errors"].values())
    if args.bench:
        ok = ok and all(
            0 <= error <= 1e-4 for row in result["streams"] for error in row["max_error"].values()
        )
        result["matches_snapshots"] = all(
            row["different"] == 0 for row in result["streams"]
        ) and all(
            c["errors"][k + "_stream"] == 0 for c in result["cases"] for k in ("journal", "replay")
        )
        if not args.allow_fusion:
            ok = ok and result["matches_snapshots"]
    result["passed"] = ok
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.out, ok)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
