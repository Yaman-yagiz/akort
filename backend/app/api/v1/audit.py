"""Audit log goruntuleme ve disa aktarma (Bolum 13.3).

Audit kayitlari DEGISTIRILEMEZ: bu router yalnizca okuma ve disa aktarma
sunar; guncelleme veya silme endpoint'i yoktur. Tek silme yolu
yapilandirilmis saklama suresidir (`AUDIT_RETENTION_DAYS`, CPU worker'in
gunluk isi) ve o temizligin kendisi de denetim kaydina yazilir.
"""

from __future__ import annotations

import csv
import io
import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
)
from app.models.identity import AuditLog
from app.schemas.common import Page
from app.services.audit import known_actions

router = APIRouter(prefix="/audit-logs", tags=["audit"])


@router.get(
    "", response_model=Page[dict], summary="Audit kayitlari", dependencies=[Allow("audit:read")]
)
async def list_audit_logs(
    session: DbSession,
    _admin: CurrentUser,
    action: str | None = Query(default=None, max_length=80),
    object_type: str | None = Query(default=None, max_length=60),
    object_id: str | None = Query(default=None, max_length=64),
    user_id: uuid.UUID | None = Query(default=None),
    project_id: uuid.UUID | None = Query(default=None),
    result: str | None = Query(default=None, pattern="^(success|denied|error)$"),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    search: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> Page[dict[str, Any]]:
    stmt = select(AuditLog)
    count_stmt = select(func.count(AuditLog.id))
    filters = _filters(
        action=action,
        object_type=object_type,
        object_id=object_id,
        user_id=user_id,
        project_id=project_id,
        result=result,
        since=since,
        until=until,
        search=search,
    )
    for condition in filters:
        stmt = stmt.where(condition)
        count_stmt = count_stmt.where(condition)

    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(stmt.order_by(AuditLog.ts.desc()).limit(limit).offset(offset))
    ).scalars()
    return Page(
        items=[_row(row) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


def _filters(
    *,
    action: str | None,
    object_type: str | None,
    object_id: str | None,
    user_id: uuid.UUID | None,
    project_id: uuid.UUID | None,
    result: str | None,
    since: datetime | None,
    until: datetime | None,
    search: str | None,
) -> list[Any]:
    """Liste ve disa aktarma AYNI filtreleri kullanir.

    Iki ayri filtre kodu olsaydi ekranda gorulen ile indirilen dosya
    ayrisabilirdi - denetci iki farkli gercek gorurdu.
    """
    filters: list[Any] = []
    if action:
        filters.append(AuditLog.action == action)
    if object_type:
        filters.append(AuditLog.object_type == object_type)
    if object_id:
        filters.append(AuditLog.object_id == object_id)
    if user_id:
        filters.append(AuditLog.user_id == user_id)
    if project_id:
        filters.append(AuditLog.project_id == project_id)
    if result:
        filters.append(AuditLog.result == result)
    if since:
        filters.append(AuditLog.ts >= since)
    if until:
        filters.append(AuditLog.ts <= until)
    if search:
        filters.append(AuditLog.actor_email.ilike(f"%{search}%"))
    return filters


def _row(row: AuditLog) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "ts": row.ts,
        "user_id": str(row.user_id) if row.user_id else None,
        "actor_email": row.actor_email,
        "action": row.action,
        "object_type": row.object_type,
        "object_id": row.object_id,
        "project_id": str(row.project_id) if row.project_id else None,
        "ip": row.ip,
        "user_agent": row.user_agent,
        "result": row.result,
        "detail": row.detail_json,
    }


EXPORT_BATCH = 1000
EXPORT_COLUMNS = (
    "id",
    "ts",
    "user_id",
    "actor_email",
    "action",
    "object_type",
    "object_id",
    "project_id",
    "ip",
    "user_agent",
    "result",
    "detail",
)


@router.get(
    "/export",
    summary="Denetim kaydini disa aktar (JSONL / CSV)",
    dependencies=[Allow("audit:export")],
)
async def export_audit_logs(
    request: Request,
    session: DbSession,
    admin: CurrentUser,
    fmt: str = Query(default="jsonl", alias="format", pattern="^(jsonl|csv)$"),
    action: str | None = Query(default=None, max_length=80),
    project_id: uuid.UUID | None = Query(default=None),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
) -> StreamingResponse:
    """Kayitlar parca parca, eskiden yeniye akitilir; bellege toplanmaz.

    Disa aktarimin KENDISI de kayda gecer: denetim kaydini kimin ne zaman
    disari aldigi, kaydin kendisi kadar onemlidir.
    """
    from app.services.audit import AuditAction, record_audit

    filters = _filters(
        action=action,
        object_type=None,
        object_id=None,
        user_id=None,
        project_id=project_id,
        result=None,
        since=since,
        until=until,
        search=None,
    )
    await record_audit(
        session,
        action=AuditAction.AUDIT_EXPORT,
        user_id=admin.id,
        actor_email=admin.email,
        object_type="audit_log",
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "format": fmt,
            "action": action,
            "since": str(since) if since else None,
            "until": str(until) if until else None,
        },
    )
    await session.commit()

    async def chunks() -> AsyncIterator[str]:
        if fmt == "csv":
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(EXPORT_COLUMNS)
            yield buffer.getvalue()
        # Istegin oturumu yanit akarken kapanmis olabilir (bagimlilik
        # cikisi yanittan once calisir); akis kendi oturumunu acar.
        from app.db.session import session_scope

        # Keyset sayfalama: her parti son gorulen (ts, id)'den devam eder.
        # Eskiden OFFSET kullaniliyordu; her parti o ana kadarki TUM satirlari
        # yeniden tariyordu (1M satirda disa aktarma O(n^2): ~250 sn).
        cursor: tuple[datetime, uuid.UUID] | None = None
        while True:
            stmt = select(AuditLog)
            for condition in filters:
                stmt = stmt.where(condition)
            if cursor is not None:
                last_ts, last_id = cursor
                # `ts >= x` indeksi kullanir; ayni ts'deki esitlik id ile cozulur.
                stmt = stmt.where(
                    AuditLog.ts >= last_ts,
                    or_(AuditLog.ts > last_ts, AuditLog.id > last_id),
                )
            async with session_scope() as stream_session:
                rows = list(
                    (
                        await stream_session.execute(
                            stmt.order_by(AuditLog.ts.asc(), AuditLog.id.asc()).limit(EXPORT_BATCH)
                        )
                    ).scalars()
                )
            if not rows:
                return
            cursor = (rows[-1].ts, rows[-1].id)
            if fmt == "jsonl":
                yield "".join(
                    json.dumps(_row(row), ensure_ascii=False, default=str) + "\n" for row in rows
                )
            else:
                buffer = io.StringIO()
                writer = csv.writer(buffer)
                for row in rows:
                    item = _row(row)
                    item["detail"] = json.dumps(item["detail"], ensure_ascii=False, default=str)
                    writer.writerow([item[column] for column in EXPORT_COLUMNS])
                yield buffer.getvalue()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    media = "application/x-ndjson" if fmt == "jsonl" else "text/csv; charset=utf-8"
    return StreamingResponse(
        chunks(),
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="audit-{stamp}.{fmt}"'},
    )


@router.get(
    "/facets", summary="Filtrelenebilir degerler ve sayilari", dependencies=[Allow("audit:read")]
)
async def list_facets(session: DbSession, _admin: CurrentUser) -> dict[str, Any]:
    """Arayuzun filtre kutularini dolduran degerler.

    Liste KAYNAK KODDAN gelir (`AuditAction`), yalnizca veritabaninda
    gorulenlerden degil: arayuzde elle tutulan bir kopya vardi ve 39
    islemin 19'unu iceriyordu; kalanlar hic filtrelenemiyordu. Sayilar
    veritabanindan gelir, boylece hangi islemin kaydi oldugu gorulur.
    """
    action_counts = {
        row[0]: int(row[1])
        for row in (
            await session.execute(select(AuditLog.action, func.count()).group_by(AuditLog.action))
        ).all()
    }
    object_counts = {
        row[0]: int(row[1])
        for row in (
            await session.execute(
                select(AuditLog.object_type, func.count())
                .where(AuditLog.object_type.is_not(None))
                .group_by(AuditLog.object_type)
            )
        ).all()
    }
    result_counts = {
        row[0]: int(row[1])
        for row in (
            await session.execute(select(AuditLog.result, func.count()).group_by(AuditLog.result))
        ).all()
    }

    known = known_actions()
    # Kodda olmayan ama kayitta bulunan bir islem gizlenmez: eski bir surum
    # yazmis olabilir ve denetim kaydi degistirilemez.
    extra = sorted(set(action_counts) - set(known))

    return {
        "actions": [
            {
                "value": action,
                "group": action.split(".", 1)[0],
                "count": action_counts.get(action, 0),
            }
            for action in [*known, *extra]
        ],
        "object_types": [
            {"value": value, "count": count} for value, count in sorted(object_counts.items())
        ],
        "results": [
            {"value": value, "count": count} for value, count in sorted(result_counts.items())
        ],
    }
