"""Is hata ozeti semasi (bkz. `app.services.failure_text`)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.services.failure_text import describe


class FailureOut(BaseModel):
    """`error_message`in kodlu ozeti ve AYRI ham ciktisi.

    `error_message` degismez; bu alan arayuzun ozeti kendi dilinde kurmasi
    ve konteyner ciktisini ayri gostermesi icindir.
    """

    code: str = Field(description="Ozet cumlesinin kararli kodu (arayuz: jobFailure.<kod>).")
    message: str = Field(description="Ozetin ASCII Turkce hali; ceviri yoksa gosterilir.")
    detail: dict[str, Any] = Field(
        default_factory=dict, description="Cumlenin sayilari ve `variant`."
    )
    output: str | None = Field(
        default=None,
        description="Ham cikti (yigin izi, betigin hatasi, konteyner ciktisi). Cevrilmez.",
    )


def failure_out(kind: str, message: str | None, error_code: str | None = None) -> FailureOut | None:
    described = describe(kind, message, error_code)
    return FailureOut(**described) if described is not None else None
