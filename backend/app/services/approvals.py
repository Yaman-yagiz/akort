"""Iki kisi kurali: terfi ve yayin icin istek sahibinden BASKA birinin onayi.

Neden bu modul var
------------------
Terfi kapisi ve kanit kapisi, bir modelin NEYE dayandigini denetler.
Ikisi de tek bir kisinin kararina aciktir: kapiyi override eden kisi,
override'i yazan kisidir. Denetim kaydi bunu kaydeder ama ENGELLEMEZ.

Kurumsal ortamlarda geri alinamaz iki islem - uretime terfi ve disari
yayin - dort goz ister. Bu modul onu saglar.

Tasarim kararlari
-----------------
- **Sessiz donusum yok.** Kural aciksa terfi ucu isi baska bir seye
  cevirmez (ornegin istege); `two_person_rule` hatasiyla reddeder ve
  istemci acikca bir onay istegi olusturur. Bir ucun cagrildiginda
  soyledigi seyden baska bir sey yapmasi, API'yi okuyani yaniltir.
- **Kendi istegini onaylamak yok.** Onaylayan istek sahibi olamaz.
- **Kapi onay aninda yeniden degerlendirilir.** Istek ile onay arasinda
  dosya eksilmis ya da daha iyi bir versiyon terfi etmis olabilir.
  Onaylayan kisi, istek anindaki degil ONAY anindaki gercekle karar verir.
- **Token ile onay yok.** Bir CI hattinin kendi istegini baska bir
  kullanicinin token'iyla onaylamasi kurali bosa cikarirdi.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError, ConflictError, ForbiddenError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.enterprise import ApprovalRequest
from app.models.identity import Project, User

PROMOTE = "model_version.promote"
PUBLISH = "model_version.publish"
ACTIONS = frozenset({PROMOTE, PUBLISH})

PENDING = "pending"
EXECUTED = "executed"
REJECTED = "rejected"
CANCELLED = "cancelled"
FAILED = "failed"


def two_person_error(action: str) -> ConflictError:
    return ConflictError(
        "Bu projede bu islem iki kisi onayi gerektirir. Onay istegi olusturun; "
        "istegi sizden baska biri onaylamalidir.",
        code="two_person_rule",
        detail={"action": action},
    )


async def project_requires_approval(session: AsyncSession, project_id: uuid.UUID) -> bool:
    project = (
        await session.execute(select(Project).where(Project.id == project_id))
    ).scalar_one_or_none()
    return bool(project and project.require_two_person)


async def create(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    action: str,
    object_id: uuid.UUID,
    payload: dict[str, Any],
    user: User,
) -> ApprovalRequest:
    if action not in ACTIONS:
        raise ValidationError(
            f"Bilinmeyen islem: '{action}'.",
            code="unknown_approval_action",
            detail={"allowed": sorted(ACTIONS)},
        )
    if action == PROMOTE:
        from app.models.enums import ModelVersionStatus
        from app.services import registry

        # Asla yurutulemeyecek bir istek olusturulmaz: onaylayan kisi
        # "onayladim" deyip gecersiz bir gecisle karsilasmamali.
        version = await registry.get_version(session, object_id)
        allowed = registry.ALLOWED_STATUS_TRANSITIONS.get(
            ModelVersionStatus(version.status), frozenset()
        )
        if ModelVersionStatus.PROMOTED not in allowed:
            raise ConflictError(
                f"Versiyon '{version.status}' durumunda; terfi icin once dogrulanmalidir.",
                code="invalid_model_status_transition",
                detail={"allowed": sorted(str(s) for s in allowed)},
            )
        # Kapi da ISTEK aninda denetlenir: gerekce gerektiren bir kapi icin
        # gerekcesiz istek, onaylayanin eline asla yurutulemeyecek bir is
        # verirdi. Kapi onay aninda YENIDEN degerlendirilir (arada degisebilir).
        gate = await registry.evaluate_promote_gate(session, version)
        reason = (payload.get("override_reason") or "").strip()
        if not gate.allowed and (not gate.requires_override or not reason):
            await registry._emit_gate_blocked(session, version, gate="promote", reason=gate.reason)
            raise ConflictError(
                gate.reason
                + ("" if not gate.requires_override else " Istege gerekce yazmalisiniz."),
                code="promote_blocked"
                if not gate.requires_override
                else "promote_gate_override_required",
                detail={"gate": gate.model_dump()},
            )
    if action == PUBLISH:
        from app.services import exports, registry

        version = await registry.get_version(session, object_id)
        # Yayin kapisinin kesin engelleri (checkpoint yok, uyum dosyasi eksik,
        # mock) istek aninda gosterilir; onaylayan kisi bunlari kesfetmemeli.
        readiness = await exports.publish_readiness(session, version)
        errors = [b for b in readiness.blockers if b.severity == "error"]
        if errors:
            await registry._emit_gate_blocked(
                session, version, gate="publish", reason=errors[0].message
            )
            raise ConflictError(
                errors[0].message,
                code=errors[0].code,
                detail={"blockers": [b.to_dict() for b in readiness.blockers]},
            )
    existing = (
        await session.execute(
            select(ApprovalRequest).where(
                ApprovalRequest.action == action,
                ApprovalRequest.object_id == str(object_id),
                ApprovalRequest.status == PENDING,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        # Ayni is icin ikinci bir bekleyen istek, iki onaylayicinin ayni
        # seyi iki kez yapmasina yol acardi.
        raise ConflictError(
            "Bu islem icin zaten bekleyen bir onay istegi var.",
            code="approval_already_pending",
            detail={"approval_request_id": str(existing.id)},
        )
    request = ApprovalRequest(
        project_id=project_id,
        action=action,
        object_type="model_version",
        object_id=str(object_id),
        payload_json=payload,
        status=PENDING,
        requested_by_id=user.id,
    )
    session.add(request)
    await session.flush()
    return request


async def get(session: AsyncSession, request_id: uuid.UUID) -> ApprovalRequest:
    request = (
        await session.execute(select(ApprovalRequest).where(ApprovalRequest.id == request_id))
    ).scalar_one_or_none()
    if request is None:
        raise NotFoundError("Onay istegi bulunamadi.")
    return request


def _assert_pending(request: ApprovalRequest) -> None:
    if request.status != PENDING:
        raise ConflictError(
            f"Istek '{request.status}' durumunda; karar verilemez.",
            code="approval_not_pending",
        )


async def _execute(
    session: AsyncSession, request: ApprovalRequest, approver: User
) -> dict[str, Any]:
    from app.models.enums import ExportTarget, ModelVersionStatus
    from app.services import exports, registry

    version = await registry.get_version(session, uuid.UUID(request.object_id))
    if request.action == PROMOTE:
        updated, gate = await registry.change_status(
            session,
            version,
            target=ModelVersionStatus.PROMOTED,
            user_id=approver.id,
            override_reason=(request.payload_json or {}).get("override_reason"),
        )
        return {
            "status": updated.status,
            "gate_allowed": gate.allowed if gate else None,
            "gate_reason": gate.reason if gate else None,
        }
    job = await exports.create_export_job(
        session,
        model_version_id=version.id,
        target=ExportTarget.HF_HUB,
        config=dict((request.payload_json or {}).get("config") or {}),
        user_id=request.requested_by_id or approver.id,
    )
    return {"export_job_id": str(job.id)}


async def approve(
    session: AsyncSession, request: ApprovalRequest, *, approver: User, note: str | None
) -> dict[str, Any]:
    _assert_pending(request)
    if request.requested_by_id == approver.id:
        raise ForbiddenError(
            "Kendi isteginizi onaylayamazsiniz; iki kisi kurali baska birinin onayini ister.",
            code="self_approval_forbidden",
        )
    request.decided_by_id = approver.id
    request.decided_at = utcnow()
    request.decision_note = note
    try:
        # Savepoint: yurutme yarida duserse YAPTIGI degisiklikler geri
        # alinir, istegin FAILED durumu ise disaridaki islemde kalir.
        async with session.begin_nested():
            result = await _execute(session, request, approver)
    except AppError as exc:
        # Onay aninda kapi dustuyse istek BASARISIZ kapanir ve nedeni
        # yazilir. Hata BURADA yukseltilmez: yukseltilseydi hata
        # isleyicisinin geri almasi (rollback) FAILED durumunu da silerdi
        # ve istek sonsuza kadar "bekliyor" gorunurdu. Uc once kaydeder,
        # sonra hatayi dondurur.
        request.status = FAILED
        request.result_json = {
            "error": exc.code,
            "message": str(exc.message),
            "status_code": exc.status_code,
            # Ayrinti UUID gibi JSON'a yazilamayan degerler tasiyabilir.
            "detail": json.loads(json.dumps(exc.detail, default=str)),
        }
        await session.flush()
        return {"failed": True, **request.result_json}
    request.status = EXECUTED
    request.result_json = result
    await session.flush()
    return result


async def reject(
    session: AsyncSession, request: ApprovalRequest, *, approver: User, note: str | None
) -> None:
    _assert_pending(request)
    if request.requested_by_id == approver.id:
        raise ForbiddenError(
            "Kendi isteginizi reddedemezsiniz; iptal edin.", code="self_approval_forbidden"
        )
    if not (note or "").strip():
        # Gerekcesiz ret, istek sahibinin neyi duzeltecegini bilmemesi demektir.
        raise ValidationError("Ret icin gerekce yazilmalidir.", code="rejection_reason_required")
    request.status = REJECTED
    request.decided_by_id = approver.id
    request.decided_at = utcnow()
    request.decision_note = note
    await session.flush()


async def cancel(session: AsyncSession, request: ApprovalRequest, *, user: User) -> None:
    _assert_pending(request)
    if request.requested_by_id != user.id:
        raise ForbiddenError("Yalnizca istek sahibi iptal edebilir.", code="not_request_owner")
    request.status = CANCELLED
    request.decided_at = utcnow()
    await session.flush()


def describe(request: ApprovalRequest, *, emails: dict[uuid.UUID, str]) -> dict[str, Any]:
    return {
        "id": str(request.id),
        "project_id": str(request.project_id),
        "action": request.action,
        "object_type": request.object_type,
        "object_id": request.object_id,
        "payload": request.payload_json,
        "status": request.status,
        "requested_by": emails.get(request.requested_by_id) if request.requested_by_id else None,
        "requested_by_id": str(request.requested_by_id) if request.requested_by_id else None,
        "decided_by": emails.get(request.decided_by_id) if request.decided_by_id else None,
        "decided_at": request.decided_at.isoformat() if request.decided_at else None,
        "decision_note": request.decision_note,
        "result": request.result_json,
        "created_at": request.created_at.isoformat() if request.created_at else None,
    }
