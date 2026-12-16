"""Beyan formlari: veri seti datasheet'i ve model beyanlari icin ortak altyapi.

Iki form ayni sekle sahip: sabit bir soru listesi, her sorunun cevabi
ya da "uygulanmaz" isareti, ve hangi zorunlu sorularin YANITSIZ
kaldigi. Iki ayri uygulama olsaydi biri "uygulanmaz"i kabul eder
digeri etmezdi - bu depoda tekrar eden hata sinifi.

Uygulanmaz neden var
--------------------
Sentetik bir veri setinde "riza nasil alindi" sorusunun dogru cevabi
yoktur. Zorunlu alani doldurmak icin uydurulmus bir cevap, bos bir
alandan KOTUDUR: okuyan kisi onu olgu sanar. "Uygulanmaz" + gerekce,
durumu oldugu gibi soyler.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.core.errors import ValidationError

MAX_ANSWER_LENGTH = 4000


@dataclass(frozen=True, slots=True)
class Section:
    """Soru bolumu: kararli anahtar + ASCII Turkce baslik.

    Baslik API'de `section` olarak kalir; arayuz basligi `section_key`den
    kendi dilinde kurar (soru metni de `key`den).
    """

    key: str
    label: str


@dataclass(frozen=True, slots=True)
class Question:
    key: str
    section: Section
    question: str
    required: bool = True
    # Ek XI'in hangi maddesine veri sagladigi; uyum dosyasi buradan okur.
    annex_xi: str | None = None


def merge_answers(
    questions: tuple[Question, ...],
    existing: dict[str, Any] | None,
    incoming: dict[str, Any],
    *,
    user_id: str | None,
) -> dict[str, Any]:
    """Gelen cevaplari dogrular ve mevcut kayitla birlestirir.

    Bilinmeyen anahtar REDDEDILIR: sessizce atilsaydi kullanici
    cevabinin kaydedildigini sanardi.
    """
    known = {q.key for q in questions}
    unknown = sorted(set(incoming) - known)
    if unknown:
        raise ValidationError(
            f"Bilinmeyen alan(lar): {', '.join(unknown)}.",
            code="unknown_questionnaire_field",
            detail={"unknown": unknown, "allowed": sorted(known)},
        )

    merged = dict(existing or {})
    now = datetime.now(UTC).isoformat()
    for key, raw in incoming.items():
        if raw is None:
            merged.pop(key, None)
            continue
        if not isinstance(raw, dict):
            raise ValidationError(
                f"'{key}' icin {{answer, not_applicable}} bekleniyor.",
                code="invalid_questionnaire_answer",
            )
        answer = str(raw.get("answer") or "").strip()
        not_applicable = bool(raw.get("not_applicable"))
        if len(answer) > MAX_ANSWER_LENGTH:
            raise ValidationError(
                f"'{key}' cevabi en fazla {MAX_ANSWER_LENGTH} karakter olabilir.",
                code="questionnaire_answer_too_long",
            )
        if not_applicable and not answer:
            # Gerekcesiz "uygulanmaz", zorunlu alani atlamanin kisa yolu
            # olurdu.
            raise ValidationError(
                f"'{key}' uygulanmaz isaretlendiyse NEDENI yazilmalidir.",
                code="not_applicable_requires_reason",
            )
        if not answer:
            merged.pop(key, None)
            continue
        merged[key] = {
            "answer": answer,
            "not_applicable": not_applicable,
            "updated_at": now,
            "updated_by": user_id,
        }
    return merged


def is_answered(answers: dict[str, Any] | None, key: str) -> bool:
    entry = (answers or {}).get(key)
    return isinstance(entry, dict) and bool(str(entry.get("answer") or "").strip())


def completeness(questions: tuple[Question, ...], answers: dict[str, Any] | None) -> dict[str, Any]:
    required = [q for q in questions if q.required]
    missing = [q.key for q in required if not is_answered(answers, q.key)]
    return {
        "required": len(required),
        "answered": len(required) - len(missing),
        "missing": missing,
        "complete": not missing,
    }


def describe(
    questions: tuple[Question, ...], answers: dict[str, Any] | None
) -> list[dict[str, Any]]:
    """Arayuz ve dosya icin soru + cevap listesi."""
    out: list[dict[str, Any]] = []
    for question in questions:
        entry = (answers or {}).get(question.key)
        entry = entry if isinstance(entry, dict) else {}
        out.append(
            {
                "key": question.key,
                "section": question.section.label,
                "section_key": question.section.key,
                "question": question.question,
                "required": question.required,
                "annex_xi": question.annex_xi,
                "answer": entry.get("answer"),
                "not_applicable": bool(entry.get("not_applicable")),
                "updated_at": entry.get("updated_at"),
            }
        )
    return out
