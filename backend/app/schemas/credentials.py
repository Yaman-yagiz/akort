"""Credential schema.

Note: no field in this module returns the secret's PLAIN TEXT.
`CredentialIn` is for INPUT only; it is not used in any response model.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class CredentialStatusOut(BaseModel):
    """Status of a secret. Only a masked hint is returned instead of the value."""

    model_config = ConfigDict(from_attributes=True)

    name: str
    configured: bool
    source: Literal["managed", "env", "none"]
    hint: str | None = Field(
        default=None,
        description="Maskeli son karakterler, ornegin '••••••••mnop'. Tam deger degildir.",
    )
    description: str | None = None
    env_var: str | None = None
    rotated_at: datetime | None = None
    # For Hugging Face tokens, the scope read from the Hub (the value is not shown):
    # `read` / `write`; empty if the Hub cannot be reached.
    token_scope: Literal["read", "write"] | None = None
    rotated_by_email: str | None = None
    editable: bool = True


class CredentialCheckOut(BaseModel):
    """A single check result: the UI builds the text with `credentialCheck.<code>`."""

    code: str
    status: Literal["ok", "warn", "fail", "unknown"]
    detail: dict[str, Any] = Field(default_factory=dict)


class CredentialTestOut(BaseModel):
    """Test of the token against the real service. The token value is not included."""

    name: str
    ok: bool
    checked_at: datetime
    account: str | None = None
    token_name: str | None = None
    scope: Literal["read", "write"] | None = None
    checks: list[CredentialCheckOut]


class CredentialIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # SecretStr: shows as '**********' if logged by mistake.
    token: SecretStr = Field(min_length=1, max_length=400)
