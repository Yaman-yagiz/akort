"""RAG cevabinin getirilen parcalara dayanip dayanmadigi: acik kurallarla, hakemsiz.

Canli (2026-10-04): korpusta olmayan bir soruda ("Tuketicinin cayma hakki kac
gundur?") taban ve ince ayarli model "baglamda yoksa soyle" talimatina ragmen
uydurdu ("8 yil"). Platform cevabin kaynaga sadakatini olcmuyordu.

Iki gosterge, ikisi de cevabin kendisinden ve parcalardan hesaplanir:

  support               cevaptaki icerik kelimelerinin kaci parcalarda geciyor
                        (0-1). Kelimeler normalize edilir (`normalize_answer`),
                        3 harften kisa olanlar ve sik kullanilan kelimeler
                        atilir; Turkce ekler icin kelimenin ilk 5 harfi
                        eslestirilir ("sozlesmesini" ~ "sozlesme").
  unsupported_numbers   cevapta gecen ama parcalarin hicbirinde gecmeyen sayilar
                        (binlik ayiraci yok sayilir: "1.000" = "1000").

Sinirlar: support kelime ortusmesidir, anlam denetimi degildir; parcadaki
kelimelerle YANLIS bir cumle kurmak yuksek puan alir. Sayi denetimi yaziyla
yazilan sayilari ("sekiz") gormez. Bu yuzden ikisi de "kontrol edilecek cevap"
isaretidir, dogruluk hukmu degildir.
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
    # Turkce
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
    """Normalize edilmis, sik kullanilanlari ve sayilari atilmis kelimeler."""
    stop = {_fold(word) for word in STOPWORDS}
    return [
        word
        for word in normalize_answer(text).split()
        if len(word) >= MIN_WORD and word not in stop and not word.isdigit()
    ]


def numbers(text: str) -> set[str]:
    return {re.sub(r"[.,]", "", match) for match in _NUMBER.findall(text)}


def grounding(answer: str, contexts: Iterable[str]) -> dict[str, Any]:
    """Tek cevabin parcalara dayanma gostergeleri."""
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
    """Cevaplanan (baglamli) sorgularda ortalama destek ve sayi uyarisi orani."""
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
