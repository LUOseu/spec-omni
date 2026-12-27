"""No optional accelerator packages are needed for this entry point."""

import argparse
import http.client
import json
import sys
from pathlib import Path

from . import audit_cache, audit_lut, audit_ssm, audit_tts
from .audit import compare
from .law import demo, goodness


def main(argv=None):
    cli = argparse.ArgumentParser(
        prog="pulsespec", description="PulseSpec · Lossless Speculative & Omni Inference Auditor"
    )
    subs = cli.add_subparsers(dest="command", required=True)
    subs.add_parser("self-test", help="verify the auditor against paired controls on CPU")
    audit_lut.add_parser(subs)
    audit_ssm.add_parser(subs)
    audit_tts.add_parser(subs)
    cache = subs.add_parser("audit-cache", help="check media key isolation between two budgets")
    cache.add_argument("reference", type=Path)
    cache.add_argument("candidate", type=Path)
    traces = subs.add_parser("compare", help="compare two greedy JSONL traces")
    traces.add_argument("reference", type=Path)
    traces.add_argument("candidate", type=Path)
    traces.add_argument("--deadline-ms", type=float, help="strict per-request budget")
    law = subs.add_parser("law", help="Pearson test on fixed independent categorical path counts")
    law.add_argument("input", type=Path, help="JSON object with target and counts arrays")
    law.add_argument("--alpha", type=float, default=0.001)
    subs.add_parser("demo", help="run the known-law sampler and biased negative control")
    rtf = subs.add_parser("rtf", help="paired synthesis RTF from sample counts and wall time")
    rtf.add_argument("input", type=Path)
    rtf.add_argument("--candidate", default="graph")
    lut = subs.add_parser("lut", help="known-law Llama sampler canary")
    lut.add_argument("backend", choices=["export", "gguf", "hf", "http"])
    lut.add_argument("--directory", type=Path)
    lut.add_argument("--vocab-size", type=int, choices=(4, 8), help="HF export width, default 4")
    lut.add_argument(
        "--narrow-draft", action="store_true", help="export an ABC draft with the ABCD target"
    )
    lut.add_argument("--base-url")
    lut.add_argument("--model")
    lut.add_argument("--samples", type=int, default=4096)
    lut.add_argument("--batch", type=int, default=32)
    lut.add_argument("--seed", type=int, default=17)
    lut.add_argument("--alpha", type=float, default=0.001)
    try:
        args = cli.parse_args(argv)
        if args.command == "self-test":
            from .self_test import run

            report = run()
            ok = report["verdict"] == "PASS"
        elif args.command in ("audit-lut", "audit-ssm"):
            runner = {"audit-lut": audit_lut, "audit-ssm": audit_ssm}[args.command]
            report = runner.run(args)
            ok = report["verdict"] == "MATCHES_CORRECT"
        elif args.command == "audit-cache":
            report = audit_cache.run(args)
            ok = report["verdict"] == "ISOLATED"
        elif args.command == "audit-tts":
            report = audit_tts.run(args)
            ok = report["verdict"] in ("IDENTICAL", "MEASURED") and not report.get(
                "candidate", {}
            ).get("misses")
        elif args.command == "rtf":
            from .rtf import paired

            report = paired(json.loads(args.input.read_text()), args.candidate)
            ok = "speedup" in report
        elif args.command == "lut":
            from . import lut

            if args.samples < 1 or not 0 < args.alpha < 1:
                raise ValueError("need samples>0 and 0<alpha<1")
            if (args.narrow_draft or args.vocab_size) and args.backend != "export":
                raise ValueError("--narrow-draft and --vocab-size require lut export")
            if args.backend in ("export", "gguf"):
                if not args.directory:
                    raise ValueError("--directory required")
                if args.backend == "gguf":
                    from . import gguf_lut

                    report = gguf_lut.export(args.directory)
                else:
                    report = lut.export(
                        args.directory, narrow=args.narrow_draft, width=args.vocab_size or 4
                    )
                ok = True
            elif args.backend == "hf":
                import torch

                torch.set_num_threads(1)
                report = lut.hf(args.samples, args.seed, args.alpha)
                ok = all(report[k]["verdict"] == "NOT_REJECTED" for k in ("ar", "assisted"))
            else:
                if not args.base_url:
                    raise ValueError("provide --base-url and --model")
                report = lut.http(
                    args.base_url, args.model, args.samples, args.seed, args.alpha, args.batch
                )
                ok = report["verdict"] == "NOT_REJECTED"
        elif args.command == "compare":
            report = compare(args.reference, args.candidate, args.deadline_ms)
            ok = report["verdict"] == "IDENTICAL" and not report.get("candidate", {}).get("misses")
        elif args.command == "law":
            data = json.loads(args.input.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not {"target", "counts"} <= data.keys():
                raise ValueError("expected a JSON object with target and counts")
            report = goodness(data["target"], data["counts"], args.alpha)
            ok = report["verdict"] in ("NOT_REJECTED", "ON_SINGLETON_SUPPORT")
        else:
            report = demo()
            ok = (
                report["correct"]["verdict"] == "NOT_REJECTED"
                and report["resample_target_on_reject"]["verdict"] == "REJECT"
            )
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, ImportError, http.client.HTTPException) as e:
        print(f"pulsespec: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
