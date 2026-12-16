"""Kayitli gorunumler (kullaniciya ozel)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
)
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.models.view import SavedView
from app.schemas.common import ORMModel

router = APIRouter(tags=["views"])

# Gorunum kaydedilebilen sayfalar. Bilinmeyen sayfa adi reddedilir:
# yazim hatasiyla kaydedilen bir gorunum hicbir ekranda gorunmezdi.
PAGES = frozenset({"runs", "compare", "evaluations", "sweeps"})

# Bir gorunum parametre sozlugudur, veri degil. Sinir, bu tablonun
# yanlislikla bir depolama alanina donusmesini engeller.
MAX_PARAMS_BYTES = 4000
MAX_VIEWS_PER_PAGE = 30


class SavedViewCreate(BaseModel):
    page: str = Field(min_length=1, max_length=40)
    name: str = Field(min_length=1, max_length=80)
    params: dict[str, Any] = Field(default_factory=dict)


class SavedViewOut(ORMModel):
    id: uuid.UUID
    page: str
    name: str
    params_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


def _check_page(page: str) -> None:
    if page not in PAGES:
        raise ValidationError(
            f"Bilinmeyen sayfa: '{page}'.",
            code="unknown_view_page",
            detail={"allowed": sorted(PAGES)},
        )


@router.get(
    "/saved-views",
    response_model=list[SavedViewOut],
    summary="Kayitli gorunumler",
    dependencies=[Allow("authenticated")],
)
async def list_views(
    session: DbSession, user: CurrentUser, page: str = Query(min_length=1, max_length=40)
) -> list[SavedViewOut]:
    _check_page(page)
    rows = (
        await session.execute(
            select(SavedView)
            .where(SavedView.user_id == user.id, SavedView.page == page)
            .order_by(SavedView.name)
        )
    ).scalars()
    return [SavedViewOut.model_validate(row) for row in rows]


@router.post(
    "/saved-views",
    response_model=SavedViewOut,
    status_code=201,
    summary="Gorunum kaydet",
    dependencies=[Allow("authenticated")],
)
async def create_view(
    payload: SavedViewCreate, session: DbSession, user: CurrentUser
) -> SavedViewOut:
    """Ayni adla kayit GUNCELLER: kullanici "Kaydet"e ikinci kez bastiginda
    ikinci bir kopya degil, guncel filtre beklenir."""
    import json

    _check_page(payload.page)
    if len(json.dumps(payload.params)) > MAX_PARAMS_BYTES:
        raise ValidationError("Gorunum parametreleri cok buyuk.", code="view_params_too_large")
    existing = (
        await session.execute(
            select(SavedView).where(
                SavedView.user_id == user.id,
                SavedView.page == payload.page,
                SavedView.name == payload.name.strip(),
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        existing.params_json = payload.params
        await session.commit()
        return SavedViewOut.model_validate(existing)

    count = len(
        list(
            (
                await session.execute(
                    select(SavedView.id).where(
                        SavedView.user_id == user.id, SavedView.page == payload.page
                    )
                )
            ).scalars()
        )
    )
    if count >= MAX_VIEWS_PER_PAGE:
        raise ConflictError(
            f"Bu sayfada en fazla {MAX_VIEWS_PER_PAGE} gorunum kaydedilebilir.",
            code="too_many_views",
        )
    view = SavedView(
        user_id=user.id, page=payload.page, name=payload.name.strip(), params_json=payload.params
    )
    session.add(view)
    await session.commit()
    return SavedViewOut.model_validate(view)


@router.delete(
    "/saved-views/{view_id}",
    status_code=204,
    response_class=Response,
    summary="Gorunumu sil",
    dependencies=[Allow("authenticated")],
)
async def delete_view(view_id: uuid.UUID, session: DbSession, user: CurrentUser) -> Response:
    view = (
        await session.execute(
            select(SavedView).where(SavedView.id == view_id, SavedView.user_id == user.id)
        )
    ).scalar_one_or_none()
    if view is None:
        # Baskasinin gorunumu de "bulunamadi" doner: varligi bile sizmamali.
        raise NotFoundError("Gorunum bulunamadi.")
    await session.delete(view)
    await session.commit()
    return Response(status_code=204)
