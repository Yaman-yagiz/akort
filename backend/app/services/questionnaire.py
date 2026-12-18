"""Declaration forms: shared infrastructure for the dataset datasheet and model declarations.

Both forms have the same shape: a fixed list of questions, each question's answer
or a "not applicable" mark, and which required questions were left
UNANSWERED. With two separate implementations one would accept "not applicable"
and the other would not - a recurring bug class in this repo.

Why "not applicable" exists
---------------------------
For a synthetic dataset the question "how was consent obtained" has no correct
answer. An answer made up to fill a required field is WORSE than an empty
field: the reader takes it as fact. "Not applicable" + a justification
states the situation as it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.core.errors import ValidationError

MAX_ANSWER_LENGTH = 4000


@dataclass(frozen=True, slots=True)
class Section:
    """Question section: stable key + ASCII Turkish title.

    The title stays in the API as `section`; the UI builds the title from
    `section_key` in its own language (the question text from `key` as well).
    """

    key: str
    label: str


@dataclass(frozen=True, slots=True)
class Question:
    key: str
    section: Section
    question: str
    required: bool = True
    # Which item of Annex XI it provides data for; the compliance file reads it from here.
    annex_xi: str | None = None


def merge_answers(
    questions: tuple[Question, ...],
    existing: dict[str, Any] | None,
    incoming: dict[str, Any],
    *,
    user_id: str | None,
) -> dict[str, Any]:
    """Validates incoming answers and merges them with the existing record.

    An unknown key is REJECTED: if it were silently dropped the user would
    think their answer was saved.
    """
    known = {q.key for q in questions}
    unknown = sorted(set(incoming) - known)
    if unknown:
        raise ValidationError(
            f"Unknown field(s): {', '.join(unknown)}.",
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
                f"'{key}' expects {{answer, not_applicable}}.",
                code="invalid_questionnaire_answer",
            )
        answer = str(raw.get("answer") or "").strip()
        not_applicable = bool(raw.get("not_applicable"))
        if len(answer) > MAX_ANSWER_LENGTH:
            raise ValidationError(
                f"The answer to '{key}' can be at most {MAX_ANSWER_LENGTH} characters.",
                code="questionnaire_answer_too_long",
            )
        if not_applicable and not answer:
            # A "not applicable" without a justification would be a shortcut to
            # skipping a required field.
            raise ValidationError(
                f"If '{key}' is marked not applicable, the REASON must be written.",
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
    """Question + answer list for the UI and the file."""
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
