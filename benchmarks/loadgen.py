"""The SAME load as the platform's capacity measurement, against an OpenAI-compatible server.

Prompt generation, request format (streaming, `ignore_eos`, `usage`) and the summary
metrics come from the platform's own measurement (`app.workers.inference_benchmark`);
so a platform session, plain vLLM and TensorRT-LLM are measured with the same client.

  python loadgen.py --backend <backend/> --url http://127.0.0.1:8001 \
      --model qwen --out result.json [--header 'Authorization: Bearer ...']
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path


async def run(args: argparse.Namespace) -> dict:
    import os

    import httpx
    from app.workers import inference_benchmark as bench

    headers = dict(h.split(": ", 1) for h in args.header)
    # Keep the access token off the command line (out of the process list).
    if os.environ.get("LOADGEN_BEARER"):
        headers["Authorization"] = f"Bearer {os.environ['LOADGEN_BEARER']}"
    timeout = httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=900.0)
    limits = httpx.Limits(max_connections=max(args.levels) + 2)
    salt = uuid.uuid4().hex[:8]
    levels = []
    async with httpx.AsyncClient(timeout=timeout, limits=limits, headers=headers) as client:
        # Warm-up: keep the CUDA graph/compile cost of the first request out of the measurement.
        await bench._one_request(client, args.url, args.model, "Merhaba", 8)
        for concurrency in args.levels:
            gate = asyncio.Semaphore(concurrency)

            async def one(index: int, gate: asyncio.Semaphore = gate) -> dict:
                prompt = bench.prompt_text(index, args.input_tokens, shared_prefix=False, salt=salt)
                async with gate:
                    return await bench._one_request(
                        client, args.url, args.model, prompt, args.output_tokens
                    )

            started = time.monotonic()
            outcomes = await asyncio.gather(
                *(one(i + concurrency * 1000) for i in range(args.requests))
            )
            levels.append(
                bench.summarize_level(concurrency, list(outcomes), time.monotonic() - started)
            )
    return {
        "url": args.url,
        "model": args.model,
        "input_tokens": args.input_tokens,
        "output_tokens": args.output_tokens,
        "requests_per_level": args.requests,
        "levels": bench.with_speedup(levels),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--header", action="append", default=[])
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--input-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=128)
    args = parser.parse_args()
    sys.path.insert(0, str(args.backend))
    result = asyncio.run(run(args))
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for level in result["levels"]:
        print(
            f"c={level['concurrency']} ok={level['succeeded']}/{level['requests']} "
            f"ttft_p50={level['ttft_ms']['p50']}ms tok/s={level['output_tok_s_total']} "
            f"stream={level['decode_tok_s_per_stream']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
