"""Job error summary schema (see `app.services.failure_text`)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.services.failure_text import describe


class FailureOut(BaseModel):
    """Coded summary of `error_message` and the SEPARATE raw output.

    `error_message` is unchanged; this field lets the UI build the summary in its
    own language and show the container output separately.
    """

    code: str = Field(description="Stable code of the summary sentence (UI: jobFailure.<code>).")
    message: str = Field(
        description="Server text of the summary; shown when there is no translation."
    )
    detail: dict[str, Any] = Field(
        default_factory=dict, description="The sentence's numbers and `variant`."
    )
    output: str | None = Field(
        default=None,
        description="Raw output (stack trace, script error, container output). Not translated.",
    )


def failure_out(kind: str, message: str | None, error_code: str | None = None) -> FailureOut | None:
    described = describe(kind, message, error_code)
    return FailureOut(**described) if described is not None else None
