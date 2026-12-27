"""Audit faster-qwen3-tts 0.5.4 CustomVoice through its public streaming path."""

import argparse
import importlib.metadata
import json
import os
import secrets
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from pulsespec import audit_tts
from pulsespec.audit import compare
from pulsespec.provenance import fingerprint


@contextmanager
def serve(stream):
    """Expose only the measured call over authenticated loopback. Serialize model access."""
    import numpy as np

    key = secrets.token_urlsafe(24)
    lock = threading.Lock()

    class Server(ThreadingHTTPServer):
        request_queue_size = 64

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            if (
                self.path != "/v1/audio/speech"
                or self.headers.get("Authorization") != "Bearer " + key
            ):
                self.send_error(403)
                return
            size = int(self.headers.get("content-length", "0"))
            if not 0 < size <= 65536:
                self.send_error(400)
                return
            body = json.loads(self.rfile.read(size))
            self.send_response(200)
            self.send_header("Content-Type", "audio/pcm")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            with lock:
                for samples, rate, _ in stream(body):
                    if rate != 24000 or not np.isfinite(samples).all():
                        raise ValueError("invalid PCM output")
                    pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
                    if pcm:
                        self.wfile.write(f"{len(pcm):x}\r\n".encode() + pcm + b"\r\n")
                        self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

    with (
        Server(("127.0.0.1", 0), Handler) as server,
        patch.dict(os.environ, PULSESPEC_TTS_API_KEY=key),
    ):
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1"
        finally:
            server.shutdown()
            worker.join()


def paired_codes(engine, prompts, folder, limit):
    import torch
    from faster_qwen3_tts.streaming import fast_generate_streaming, parity_generate_streaming

    files = [folder / "dynamic.jsonl", folder / "fast.jsonl"]
    with torch.inference_mode(), files[0].open("x") as ref, files[1].open("x") as candidate:
        for i, (language, speaker, text) in enumerate(prompts):
            _, talker, cfg, x, mask, trailing, pad = engine._prepare_generation_custom(
                text=text,
                language=language,
                speaker=speaker,
                instruct=None,
                non_streaming_mode=True,
            )
            kwargs = dict(
                talker=talker,
                talker_input_embeds=x,
                attention_mask=mask,
                trailing_text_hiddens=trailing,
                tts_pad_embed=pad,
                config=cfg,
                max_new_tokens=limit,
                min_new_tokens=2,
                do_sample=False,
                repetition_penalty=1.0,
                chunk_size=8,
            )
            graphs = dict(predictor_graph=engine.predictor_graph, talker_graph=engine.talker_graph)
            for seed in (17, 41):
                for out, generate, extra in (
                    (ref, parity_generate_streaming, {}),
                    (candidate, fast_generate_streaming, graphs),
                ):
                    torch.manual_seed(seed)
                    start = torch.cuda.get_rng_state()
                    result = torch.cat([chunk for chunk, _ in generate(**kwargs, **extra)], dim=0)
                    same_rng = torch.equal(start, torch.cuda.get_rng_state())
                    row = dict(
                        id=f"prompt-{i}/seed-{seed}",
                        tokens=result.tolist(),
                        rng_unchanged=same_rng,
                        stop="cap" if len(result) == limit else "eos",
                    )
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    out.flush()
    return compare(*files)


def main():
    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("codes", "stream"), required=True)
    cli.add_argument("--frames", type=int, default=12)
    cli.add_argument("--requests", type=int, default=16)
    cli.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    args = cli.parse_args()
    if args.frames < 2 or args.requests < max(args.concurrency):
        cli.error("need at least two frames and enough requests for all client counts")
    args.out.mkdir(parents=True, exist_ok=False)
    prompts = json.loads(Path("examples/prompts.json").read_text())
    torch.cuda.set_device(0)
    torch.manual_seed(17)
    started = time.perf_counter()
    engine = FasterQwen3TTS.from_pretrained(
        str(args.model),
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        backend="torch",
    )
    torch.cuda.synchronize()
    meta = dict(
        load_s=time.perf_counter() - started,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        mode=args.mode,
        dtype="bfloat16",
        versions={
            k: importlib.metadata.version(k)
            for k in ("faster-qwen3-tts", "qwen-tts-hf", "transformers")
        },
    )
    if args.mode == "codes":
        report = paired_codes(engine, prompts, args.out, args.frames)
        meta.update(limit=args.frames, do_sample=False, seeds=[17, 41])
    else:

        def generate(body):
            torch.cuda.set_device(0)
            torch.manual_seed(body["seed"])
            yield from engine.generate_custom_voice_streaming(
                text=body["input"],
                language="English",
                speaker=body["voice"],
                do_sample=True,
                non_streaming_mode=True,
                chunk_size=8,
                max_new_tokens=96,
            )

        meta.update(
            prompt_index=0,
            chunk_size=8,
            seed=17,
            do_sample=True,
            limit=96,
            service="loopback HTTP. One locked model, concurrent clients",
        )
        parser = argparse.ArgumentParser()
        audit_tts.add_parser(parser.add_subparsers())
        with serve(generate) as base:
            options = parser.parse_args(
                [
                    "audit-tts",
                    "--base-url",
                    base,
                    "--model",
                    "custom",
                    "--voice",
                    prompts[0][1],
                    "--input",
                    prompts[0][2],
                    "--rate",
                    "24000",
                    "--seed",
                    "17",
                    "--requests",
                    str(args.requests),
                    "--trace-out",
                    str(args.out / "streams.jsonl"),
                    "--check-repeat",
                    "--concurrency",
                    *map(str, args.concurrency),
                ]
            )
            report = audit_tts.run(options)
    meta["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    meta["ground_truth_type"] = "model_reference" if args.mode == "codes" else "measured_response"
    meta["weight_digests"] = {
        name: fingerprint(args.model / name)
        for name in ("model.safetensors", "speech_tokenizer/model.safetensors")
        if (args.model / name).is_file()
    }
    with (args.out / "result.json").open("x") as f:
        json.dump(dict(meta=meta, report=report), f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["verdict"], flush=True)
    return int(report["verdict"] == "DIVERGED")


if __name__ == "__main__":
    raise SystemExit(main())
