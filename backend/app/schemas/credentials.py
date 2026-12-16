"""Kimlik bilgisi semasi.

Dikkat: bu modulde sirrin DUZ METNINI donduren hicbir alan yoktur.
`CredentialIn` yalnizca GIRIS icindir; hicbir response modelinde kullanilmaz.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class CredentialStatusOut(BaseModel):
    """Bir sirrin durumu. Deger yerine yalnizca maskeli ipucu doner."""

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
    # Hugging Face token'lari icin Hub'dan okunan yetki (deger gosterilmez):
    # `read` / `write`; Hub'a ulasilamazsa bos.
    token_scope: Literal["read", "write"] | None = None
    rotated_by_email: str | None = None
    editable: bool = True


class CredentialCheckOut(BaseModel):
    """Tek bir sinama sonucu: metni arayuz `credentialCheck.<code>` ile kurar."""

    code: str
    status: Literal["ok", "warn", "fail", "unknown"]
    detail: dict[str, Any] = Field(default_factory=dict)


class CredentialTestOut(BaseModel):
    """Token'in gercek servise karsi sinanmasi. Token degeri yer almaz."""

    name: str
    ok: bool
    checked_at: datetime
    account: str | None = None
    token_name: str | None = None
    scope: Literal["read", "write"] | None = None
    checks: list[CredentialCheckOut]


class CredentialIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # SecretStr: yanlislikla loglanirsa '**********' olarak gorunur.
    token: SecretStr = Field(min_length=1, max_length=400)
