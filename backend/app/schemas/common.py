"""Ortak Pydantic semalari."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    limit: int
    offset: int


class MessageResponse(BaseModel):
    message: str


class DeleteConfirmation(BaseModel):
    """Yikici islemler icin: kaynak adinin elle yazilmasi (Bolum 13.2)."""

    confirm_name: str = Field(min_length=1, max_length=300)
    reason: str | None = Field(default=None, max_length=1000)


class QuestionnaireUpdate(BaseModel):
    """Beyan formu guncellemesi: `{soru_anahtari: {answer, not_applicable}}`.

    Bir anahtara `null` gondermek cevabi siler.
    """

    answers: dict[str, dict[str, Any] | None] = Field(default_factory=dict)
