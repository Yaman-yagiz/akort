"""SQLAlchemy base class, shared types and mixins.

NOTE: The schema is NOT created with `Base.metadata.create_all()`. All schema
changes are written as Alembic migrations (Section 0.2).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, MetaData, Uuid, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON

# Naming convention so that Alembic autogenerate produces stable names.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# JSONB on Postgres, JSON on other dialects (tests).
JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    # Server-generated values (such as `updated_at` below) are read back
    # with RETURNING in the SAME statement as the write.
    #
    # Without this, SQLAlchemy marks the attribute "expired" after an UPDATE;
    # the first code that reads it (for example Pydantic's `model_validate`)
    # triggers a synchronous database round trip and raises
    # `MissingGreenlet` in an async context. Three endpoints returned 500 because of this:
    # PATCH /projects/{id}, PATCH /datasets/{id}, PUT /datasets/{id}/card.
    #
    # INSERT was not affected (RETURNING is already used); the defect was
    # only on the UPDATE path and showed up in responses whose SCHEMA
    # CARRIES the `updated_at` field. `PATCH /users/{id}` worked
    # because `UserOut` does not carry this field - that confirmed the mechanism.
    __mapper_args__ = {"eager_defaults": True}

    type_annotation_map = {
        dict[str, Any]: JSONType,
        list[Any]: JSONType,
    }


def utcnow() -> datetime:
    return datetime.now(UTC)


class UUIDPrimaryKeyMixin:
    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
