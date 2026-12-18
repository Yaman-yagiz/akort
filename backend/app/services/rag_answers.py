"""End-to-end RAG measurement: an inference session answers from the retrieved chunks.

Retrieval metrics measure whether the right chunk came back; this module
measures how close the answer GENERATED from those chunks is to the reference
and how long it took. Note from the DGX Spark guide: long context does not
replace good retrieval (AA-LCR 62%); both must be measured together.

Answer metrics are computed only for queries that have a `reference_answer`;
the answer to a query without a reference is stored (for manual review) but
not scored.

Raw and normalized scores are reported SEPARATELY (like WER in ASR). The raw
score uses the same rule as the evaluation sets; the normalized score ignores
case and punctuation differences ("Parametreli sorgular." and "parametreli
sorgular" are the same answer).
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.services import metrics_compute as mc

DEFAULT_SYSTEM_PROMPT = (
    "Yalnızca verilen bağlamdaki bilgilere dayanarak yanıtla. Yanıt bağlamda yoksa bunu "
    "açıkça söyle. Answer only from the given context; if the answer is not there, say so."
)
DEFAULT_CONTEXT_TOP_N = 5
DEFAULT_MAX_TOKENS = 256


def normalize_answer(text: str) -> str:
    """Language-independent answer normalization; same rule as the evaluation sets
    (`metrics_compute.normalize_text`)."""
    return mc.normalize_text(text)


def build_messages(
    query: str,
    contexts: list[str],
    system_prompt: str | None,
    *,
    closed_book: bool = False,
) -> list[dict[str, str]]:
    """In the closed-book baseline (`context_top_n=0`) only the question is sent.

    The "answer based only on the context" system prompt pushes the model to
    "I don't know" for a question without context; that is meaningless as a
    baseline. If the user gave an explicit system prompt, that one is used. If
    retrieval found no chunks at all, this is NOT closed-book: the model is
    asked with an empty context and is expected to say "not in the context".
    """
    if closed_book:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        return [*messages, {"role": "user", "content": query}]
    context = "\n\n".join(f"[{index + 1}] {text}" for index, text in enumerate(contexts))
    return [
        {"role": "system", "content": system_prompt or DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Bağlam:\n{context}\n\nSoru: {query}"},
    ]


async def generate(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
) -> dict[str, Any]:
    """Answer for a single query. An error does not drop the query; it is recorded."""
    started = time.monotonic()
    try:
        response = await client.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0,
            },
        )
    except httpx.HTTPError as exc:
        return {"answer": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
    latency = round((time.monotonic() - started) * 1000, 2)
    if response.status_code != 200:
        return {
            "answer": None,
            "latency_ms": latency,
            "error": f"HTTP {response.status_code}: {response.text[:300]}",
        }
    body = response.json()
    usage = body.get("usage") or {}
    message = (body.get("choices") or [{}])[0].get("message") or {}
    return {
        "answer": str(message.get("content") or ""),
        "latency_ms": latency,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(fraction * (len(ordered) - 1))))
    return round(ordered[index], 2)


def answer_metrics(per_query: list[dict[str, Any]]) -> dict[str, Any]:
    """Answer metrics: ROUGE-L and exact match on queries with a reference; latency."""
    answered = [q for q in per_query if q.get("answer") is not None]
    scored = [q for q in answered if str(q.get("reference_answer") or "").strip()]
    references = [str(q["reference_answer"]) for q in scored]
    hypotheses = [str(q["answer"]) for q in scored]
    normalized_refs = [normalize_answer(text) for text in references]
    normalized_hyps = [normalize_answer(text) for text in hypotheses]
    latencies = [float(q["latency_ms"]) for q in answered if q.get("latency_ms") is not None]
    completion = [
        float(q["completion_tokens"]) for q in answered if q.get("completion_tokens") is not None
    ]
    return {
        "queries": len(per_query),
        "answered": len(answered),
        "failed": len(per_query) - len(answered),
        "scored": len(scored),
        "answer_rouge_l": round(mc.rouge_l(references, hypotheses), 4) if scored else None,
        "answer_exact_match": round(mc.exact_match(references, hypotheses), 4) if scored else None,
        "answer_rouge_l_normalized": (
            round(mc.rouge_l(normalized_refs, normalized_hyps), 4) if scored else None
        ),
        "answer_exact_match_normalized": (
            round(mc.exact_match(normalized_refs, normalized_hyps), 4) if scored else None
        ),
        "latency_ms_p50": _percentile(latencies, 0.5),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "completion_tokens_mean": (
            round(sum(completion) / len(completion), 2) if completion else None
        ),
    }


def score_rows(per_query: list[dict[str, Any]]) -> None:
    """Writes each query with a reference its own ROUGE-L score (in place)."""
    rows = [
        q
        for q in per_query
        if q.get("answer") is not None and str(q.get("reference_answer") or "").strip()
    ]
    if not rows:
        return
    references = [str(q["reference_answer"]) for q in rows]
    answers = [str(q["answer"]) for q in rows]
    raw = mc.rouge_l_scores(references, answers)
    normalized = mc.rouge_l_scores(
        [normalize_answer(text) for text in references],
        [normalize_answer(text) for text in answers],
    )
    for row, value, folded in zip(rows, raw, normalized, strict=True):
        row["answer_rouge_l"] = round(value, 4)
        row["answer_rouge_l_normalized"] = round(folded, 4)
