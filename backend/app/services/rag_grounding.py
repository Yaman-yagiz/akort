"""Whether a RAG answer is grounded in the retrieved chunks: explicit rules, no judge.

Live (2026-10-04): on a question that is not in the corpus ("Tuketicinin cayma
hakki kac gundur?") the base and fine-tuned models made up an answer ("8 yil")
despite the "if it is not in the context, say so" instruction. The platform did
not measure the answer's faithfulness to the source.

Two indicators, both computed from the answer itself and the chunks:

  support               share of the answer's content words that appear in the
                        chunks (0-1). Words are normalized (`normalize_answer`),
                        words shorter than 3 letters and common words are
                        dropped; for Turkish suffixes the first 5 letters of a
                        word are matched ("sozlesmesini" ~ "sozlesme").
  unsupported_numbers   numbers that appear in the answer but in none of the
                        chunks (thousands separator ignored: "1.000" = "1000").

Limits: support is word overlap, not a check of meaning; a WRONG sentence built
from the chunk's words scores high. The number check does not see numbers
written as words ("sekiz"). So both are a "check this answer" flag, not a
verdict on correctness.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from app.services.rag_answers import normalize_answer

PREFIX = 5
MIN_WORD = 3
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

STOPWORDS = frozenset(
    # Turkish
    [
        "ve",
        "ile",
        "bir",
        "bu",
        "şu",
        "o",
        "da",
        "de",
        "ki",
        "mi",
        "mu",
        "mı",
        "mü",
        "için",
        "gibi",
        "olan",
        "olarak",
        "daha",
        "çok",
        "en",
        "her",
        "ancak",
        "veya",
        "ya",
        "ise",
        "değil",
        "kadar",
        "sonra",
        "önce",
        "göre",
        "ait",
        "üzere",
        "tarafından",
        "içinde",
        "olur",
        "olup",
        "olması",
        "olduğu",
        "olan",
        "olarak",
        "bunun",
        "bunlar",
        "şekilde",
        "yani",
        "hem",
        "ayrıca",
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "that",
        "this",
        "with",
        "from",
        "which",
        "have",
        "has",
        "not",
        "can",
        "will",
        "also",
        "its",
        "their",
        "there",
        "these",
        "those",
        "into",
        "than",
        "then",
        "them",
        "they",
        "been",
        "being",
    ]
)


def _fold(word: str) -> str:
    return normalize_answer(word)


def content_words(text: str) -> list[str]:
    """Normalized words, with common words and numbers removed."""
    stop = {_fold(word) for word in STOPWORDS}
    return [
        word
        for word in normalize_answer(text).split()
        if len(word) >= MIN_WORD and word not in stop and not word.isdigit()
    ]


def numbers(text: str) -> set[str]:
    return {re.sub(r"[.,]", "", match) for match in _NUMBER.findall(text)}


def grounding(answer: str, contexts: Iterable[str]) -> dict[str, Any]:
    """Grounding indicators for a single answer."""
    context = " ".join(contexts)
    prefixes = {word[:PREFIX] for word in content_words(context)}
    words = content_words(answer)
    supported = sum(1 for word in words if word[:PREFIX] in prefixes)
    missing_numbers = sorted(numbers(answer) - numbers(context), key=lambda n: (len(n), n))
    return {
        "support": round(supported / len(words), 4) if words else None,
        "content_words": len(words),
        "unsupported_numbers": missing_numbers,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean support and number-warning rate over answered (with context) queries."""
    measured = [row for row in rows if row.get("support") is not None]
    flagged = [row for row in rows if row.get("unsupported_numbers")]
    return {
        "support_mean": (
            round(sum(float(row["support"]) for row in measured) / len(measured), 4)
            if measured
            else None
        ),
        "answers_with_unsupported_numbers": len(flagged),
        "unsupported_numbers_rate": round(len(flagged) / len(rows), 4) if rows else None,
    }
