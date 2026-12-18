"""Capacity measurement of an inference session (DGX Spark guide Phase 5).

The guide's question: how does TOTAL throughput change as concurrency goes 1 -> 4 -> 8?
In an MoE model the requests activate different experts, so the gain from batching
may be lower than in a dense model; capacity planning is done with this measurement,
not with guesses.

For each level, `requests_per_level` requests are sent streaming, at most
`concurrency` of them at once. Measured:

- time to first token (TTFT), end-to-end latency (p50/p95, ms),
- per-stream decode speed: (generated tokens - 1) / (latency - TTFT),
- total throughput: tokens generated at the level / the level's wall time,
- speedup relative to 1 (total throughput ratio).

The counts come from `usage` in the response (not estimates). With `ignore_eos`
every request generates exactly `output_tokens`, so the levels are comparable.
The measurement runs in the worker (no container): the engine uses the GPU, the
client is only HTTP.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from typing import Any

import httpx

from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.session import session_scope
from app.models.inference import InferenceBenchmark, InferenceSession
from app.schemas.inference import BenchmarkCreate
from app.services import inference as service

log = get_logger(__name__)

# Stored summary sentences (defined in services/failure_text; the UI has two languages).
NOT_READY = "The session was not ready when the benchmark started."
NO_SUCCESS = "No request succeeded: "

# Prompt body: a domain vocabulary (ASCII). The token count comes from `usage` in the response.
_WORDS = [
    "oturum",
    "erisim",
    "yetki",
    "denetim",
    "kayit",
    "sunucu",
    "istemci",
    "politika",
    "parola",
    "anahtar",
    "sertifika",
    "ag",
    "guvenlik",
    "duvari",
    "kural",
    "istisna",
    "olay",
    "alarm",
    "kullanici",
    "rol",
    "grup",
    "kaynak",
    "hedef",
    "baglanti",
    "komut",
    "cikti",
    "dosya",
    "dizin",
    "surec",
    "servis",
    "port",
    "protokol",
    "oturum_acma",
    "oturum_kapatma",
    "yonetici",
    "operator",
    "denetci",
    "izleme",
    "rapor",
    "ozet",
    "risk",
    "seviye",
    "oncelik",
    "kanit",
    "zaman",
    "damgasi",
]


def prompt_text(index: int, input_tokens: int, *, shared_prefix: bool, salt: str) -> str:
    """A prompt of roughly `input_tokens` length. The real length is read from `usage`.

    Without a shared prefix every request differs FROM THE VERY START: the prefix
    cache cannot improve the measurement (worst case).
    """
    # Vocabulary words are ~3 tokens (measured: Qwen2.5 tokenizer); the real length
    # is read from `usage.prompt_tokens` on every request and reported.
    words = max(4, input_tokens // 3)
    body = " ".join(_WORDS[(position * 7 + 3) % len(_WORDS)] for position in range(words))
    head = "" if shared_prefix else f"[{salt}-{index}] "
    return f"{head}Asagidaki kayitlari ozetle:\n{body}"


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank method; None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return round(ordered[rank - 1], 2)


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


async def _one_request(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    prompt: str,
    output_tokens: int,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # vLLM and the transformers engine: do not stop at EOS, generate exactly `max_tokens`.
        "ignore_eos": True,
    }
    started = time.monotonic()
    first: float | None = None
    usage: dict[str, Any] = {}
    chunks = 0
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=body) as reply:
            if reply.status_code != 200:
                text = (await reply.aread()).decode("utf-8", "replace")
                return {"ok": False, "error": f"HTTP {reply.status_code}: {text[:200]}"}
            async for line in reply.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        chunks += 1
                        if first is None:
                            first = time.monotonic()
    except httpx.HTTPError as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    finished = time.monotonic()
    completion = int(usage.get("completion_tokens") or chunks)
    return {
        "ok": True,
        "ttft_ms": round(((first or finished) - started) * 1000, 2),
        "latency_ms": round((finished - started) * 1000, 2),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": completion,
        "decode_tok_s": (
            round((completion - 1) / (finished - first), 2)
            if first is not None and completion > 1 and finished > first
            else None
        ),
    }


def summarize_level(
    concurrency: int, outcomes: list[dict[str, Any]], wall_seconds: float
) -> dict[str, Any]:
    ok = [o for o in outcomes if o.get("ok")]
    errors = [str(o.get("error")) for o in outcomes if not o.get("ok")]
    completion_total = sum(int(o["completion_tokens"]) for o in ok)
    return {
        "concurrency": concurrency,
        "requests": len(outcomes),
        "succeeded": len(ok),
        "failed": len(errors),
        "errors": errors[:3],
        "wall_seconds": round(wall_seconds, 3),
        "ttft_ms": {
            "p50": percentile([o["ttft_ms"] for o in ok], 0.5),
            "p95": percentile([o["ttft_ms"] for o in ok], 0.95),
            "mean": _mean([o["ttft_ms"] for o in ok]),
        },
        "latency_ms": {
            "p50": percentile([o["latency_ms"] for o in ok], 0.5),
            "p95": percentile([o["latency_ms"] for o in ok], 0.95),
        },
        "decode_tok_s_per_stream": _mean(
            [o["decode_tok_s"] for o in ok if o.get("decode_tok_s") is not None]
        ),
        "output_tok_s_total": (
            round(completion_total / wall_seconds, 2) if wall_seconds > 0 and ok else None
        ),
        "prompt_tokens_mean": _mean([float(o["prompt_tokens"]) for o in ok]),
        "completion_tokens_mean": _mean([float(o["completion_tokens"]) for o in ok]),
    }


def with_speedup(levels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each level's total throughput as a ratio to concurrency 1 (if measured)."""
    base = next(
        (level["output_tok_s_total"] for level in levels if level["concurrency"] == 1), None
    )
    for level in levels:
        total = level.get("output_tok_s_total")
        level["speedup_vs_1"] = round(total / base, 2) if base and total else None
    return levels


async def _run_level(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    concurrency: int,
    config: BenchmarkCreate,
    salt: str,
) -> dict[str, Any]:
    gate = asyncio.Semaphore(concurrency)

    async def one(index: int) -> dict[str, Any]:
        prompt = prompt_text(
            index, config.input_tokens, shared_prefix=config.shared_prefix, salt=salt
        )
        async with gate:
            return await _one_request(client, base_url, model, prompt, config.output_tokens)

    started = time.monotonic()
    outcomes = await asyncio.gather(
        *(one(index + concurrency * 1000) for index in range(config.requests_per_level))
    )
    return summarize_level(concurrency, list(outcomes), time.monotonic() - started)


async def run_inference_benchmark(ctx: dict[str, Any], benchmark_id: str) -> dict[str, Any]:
    benchmark_uuid = uuid.UUID(benchmark_id)
    async with session_scope() as session:
        benchmark = await session.get(InferenceBenchmark, benchmark_uuid)
        if benchmark is None:
            return {"status": "missing"}
        if benchmark.status != "queued":
            return {"status": "skipped", "reason": benchmark.status}
        record = (
            await session.get(InferenceSession, benchmark.session_id)
            if benchmark.session_id
            else None
        )
        if record is None or record.status != service.READY:
            benchmark.status = "failed"
            benchmark.error_message = NOT_READY
            benchmark.finished_at = utcnow()
            return {"status": "failed"}
        benchmark.status = "running"
        benchmark.started_at = utcnow()
        base_url = service.job_base_url(record)
        model = record.served_model_name
        config = BenchmarkCreate.model_validate(benchmark.config_json)

    salt = uuid.uuid4().hex[:8]
    levels: list[dict[str, Any]] = []
    timeout = httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=900.0)
    limits = httpx.Limits(max_connections=max(config.concurrency_levels) + 2)
    try:
        async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
            for concurrency in config.concurrency_levels:
                levels.append(await _run_level(client, base_url, model, concurrency, config, salt))
                # Progress: recorded as each level finishes (the UI sees it level by level).
                async with session_scope() as session:
                    benchmark = await session.get(InferenceBenchmark, benchmark_uuid)
                    if benchmark is not None:
                        benchmark.results_json = {"levels": with_speedup(list(levels))}
    except Exception as exc:
        log.exception("inference.benchmark_failed", benchmark=benchmark_id, error=str(exc))
        async with session_scope() as session:
            benchmark = await session.get(InferenceBenchmark, benchmark_uuid)
            if benchmark is not None:
                benchmark.status = "failed"
                benchmark.error_message = f"{type(exc).__name__}: {exc}"[:1000]
                benchmark.finished_at = utcnow()
        return {"status": "failed"}

    every_failed = all(level["succeeded"] == 0 for level in levels)
    async with session_scope() as session:
        benchmark = await session.get(InferenceBenchmark, benchmark_uuid)
        if benchmark is not None:
            benchmark.results_json = {"levels": with_speedup(levels)}
            benchmark.finished_at = utcnow()
            if every_failed:
                first_error = next((e for level in levels for e in level["errors"]), "")
                benchmark.status = "failed"
                benchmark.error_message = f"{NO_SUCCESS}{first_error}"[:1000]
            else:
                benchmark.status = "completed"
    return {"status": "failed" if every_failed else "completed", "levels": len(levels)}
