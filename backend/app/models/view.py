"""Kayitli gorunumler: bir kullanicinin adlandirdigi filtre ve siralama."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import ForeignKey, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin


class SavedView(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Bir sayfanin adlandirilmis durumu (filtreler, referans kosu).

    Kullaniciya OZELDIR. Paylasilan gorunum bilincli olarak yok: bir
    ekip uyesinin filtresini degistirmesi digerinin ekranini sessizce
    degistirmemeli.
    """

    __tablename__ = "saved_views"
    __table_args__ = (UniqueConstraint("user_id", "page", "name", name="uq_saved_views_name"),)

    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    page: Mapped[str] = mapped_column(String(40), nullable=False)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    params_json: Mapped[dict[str, Any]] = mapped_column(default=dict)
