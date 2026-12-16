"""Ortak FastAPI dependency'leri: kimlik, yetki (RBAC), proje erisimi.

Yetki modeli `app/core/permissions.py`'dedir. Her rota istedigi yetkiyi
`dependencies=[Allow("kaynak:eylem")]` ile bildirir; bildirmeyen rota kapalidir
(`route_permission_missing`). Proje yetkisi `get_project_for_user` icinde, o
projedeki etkin yetkiyle denetlenir. Her ret denetim kaydina yazilir.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from contextvars import ContextVar
from typing import Annotated, Any, TypeVar

from fastapi import Depends, Header, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql import Select

from app.core import permissions as perms
from app.core.errors import (
    AuthenticationError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ValidationError,
)
from app.core.logging import get_logger, user_id_var
from app.core.security import decode_token, issued_before
from app.db.session import get_db
from app.models.enums import DataClassification, RoleName
from app.models.identity import Project, User
from app.services.auth_provider import get_auth_provider

# `scope="function"`: oturum (commit dahil) yanit GONDERILMEDEN kapanir.
# FastAPI 0.118+ yield'li bagimliligin kapanisini varsayilan olarak yanittan
# SONRA calistirir: istemci 201'i alip hemen okudugunda kayit henuz commit
# edilmemis oluyordu (canli: yeni versiyona dosya yuklemesi 404), commit
# hatasi da istemciye hic ulasmiyordu.
DbSession = Annotated[AsyncSession, Depends(get_db, scope="function")]

log = get_logger(__name__)

# Istek bir API token'iyla mi dogrulandi? Token HICBIR ZAMAN yonetici
# degildir (`services/api_tokens`): yonetici bir kullanicinin token'i bile
# yalnizca uyesi ya da sahibi oldugu projeleri gorur. `get_current_user`
# her istekte acikca ayarlar; varsayilan False'tur (ornegin SSE bileti).
_via_api_token: ContextVar[bool] = ContextVar("via_api_token", default=False)
# Rotanin bildirdigi yetki (`Allow`); `get_project_for_user` proje denetiminde kullanir.
_required_permission: ContextVar[str | None] = ContextVar("required_permission", default=None)
# Rota arsivlenmis projede de calisir mi (iptal, durdurma, silme).
_archived_ok: ContextVar[bool] = ContextVar("archived_ok", default=False)

_SelectT = TypeVar("_SelectT", bound=Select[Any])


def _bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Kimlik bilgisi eksik.", code="missing_credentials")
    return authorization.split(" ", 1)[1].strip()


async def get_current_user(
    request: Request,
    session: DbSession,
    authorization: Annotated[str | None, Header()] = None,
) -> User:
    token = _bearer_token(authorization)
    provider = get_auth_provider()
    from app.services import rbac

    rbac.reset()
    _require_declared_route(request)

    from app.services import api_tokens

    if api_tokens.looks_like_token(token):
        # API token'i: kapsam bu istegin rotasina gore dogrulanir. Rota
        # dependency'lerden ONCE cozulur; etiketleri buradan okunur.
        record = await api_tokens.resolve(session, token)
        route = request.scope.get("route")
        api_tokens.authorize(
            record,
            method=request.method,
            tags=[str(tag) for tag in (getattr(route, "tags", None) or [])],
        )
        user = await provider.get_by_id(session, str(record.user_id))
        request.state.api_token_id = str(record.id)
        request.state.api_token_scopes = list(record.scopes or [])
        _via_api_token.set(True)
    else:
        payload = decode_token(token, expected_type="access")
        user = await provider.get_by_id(session, str(payload.get("sub", "")))
        request.state.api_token_id = None
        _via_api_token.set(False)
        request.state.session_jti = await assert_session_open(session, user, payload)
    if user is None or not user.is_active:
        raise AuthenticationError("Kullanici bulunamadi veya pasif.", code="user_inactive")
    user_id_var.set(str(user.id))
    return user


async def assert_session_open(
    session: AsyncSession, user: User | None, payload: dict[str, Any]
) -> str | None:
    """Erisim belirtecinin oturumu hala acik mi; acik oturumun kimligini (`rt`) dondurur.

    - Parola degisti ya da calinmis oturum yakalandi: o andan ONCE verilmis
      erisim belirteci gecersizdir (services/auth.revoke_sessions).
    - Bu oturum kapatildi (cikis): ona bagli erisim belirteci de gecersizdir.
      Eskiden cikistan sonra suresi dolana kadar (30 dk) calisiyordu. `rt`
      olmayan eski belirtecler yalnizca ilk kurala tabidir.
    """
    revoked = getattr(user, "sessions_revoked_at", None)
    if revoked is not None and issued_before(payload, revoked):
        raise AuthenticationError(
            "Oturum sonlandirildi. Yeniden giris yapin.", code="session_revoked"
        )
    session_jti = payload.get("rt")
    if not session_jti:
        return None
    from app.services.auth import session_ended

    if await session_ended(session, str(session_jti)):
        raise AuthenticationError(
            "Oturum sonlandirildi. Yeniden giris yapin.", code="session_revoked"
        )
    return str(session_jti)


CurrentUser = Annotated[User, Depends(get_current_user)]


# --- Yetki bildirimi (RBAC) ------------------------------------------------------------

_DECLARED: dict[int, bool] = {}


def _route_is_declared(route: Any) -> bool:
    key = id(route)
    if key not in _DECLARED:
        dependant = getattr(route, "dependant", None)
        calls = [d.call for d in getattr(dependant, "dependencies", [])] if dependant else []
        _DECLARED[key] = any(isinstance(call, _Gate) for call in calls)
    return _DECLARED[key]


def _require_declared_route(request: Request) -> None:
    """Yetki bildirmeyen rota kapalidir: yeni bir uc sessizce acik kalamaz."""
    route = request.scope.get("route")
    if route is None or _route_is_declared(route):
        return
    log.error("rbac.route_permission_missing", path=getattr(route, "path", None))
    raise ForbiddenError(
        "Bu ucun yetki tanimi yok; erisim kapali.",
        code="route_permission_missing",
        detail={"path": getattr(route, "path", None)},
    )


async def _deny(
    session: AsyncSession,
    request: Request | None,
    user: User,
    code: str,
    *,
    project_id: uuid.UUID | None = None,
) -> None:
    from app.models.enums import AuditResult
    from app.services.audit import AuditAction, record_audit

    route = request.scope.get("route") if request is not None else None
    await record_audit(
        session,
        action=AuditAction.PERMISSION_DENIED,
        result=AuditResult.DENIED,
        user_id=user.id,
        actor_email=user.email,
        object_type="project" if project_id is not None else None,
        object_id=project_id,
        project_id=project_id,
        ip=client_ip(request) if request is not None else None,
        user_agent=request.headers.get("user-agent") if request is not None else None,
        detail={
            "permission": code,
            "method": request.method if request is not None else None,
            "path": getattr(route, "path", None),
            "via_api_token": _via_api_token.get(),
        },
    )
    await session.commit()
    permission = perms.BY_CODE.get(code)
    raise ForbiddenError(
        "Bu islem icin yetkiniz yok"
        + (f": {permission.description}." if permission is not None else "."),
        code="permission_denied",
        detail={"permission": code, **({"project_id": str(project_id)} if project_id else {})},
    )


async def current_grants(session: AsyncSession, user: User) -> perms.Grants:
    from app.services import rbac

    return await rbac.grants_for(session, user, via_api_token=_via_api_token.get())


class _Gate:
    """Rotanin yetki bildirimi. `Allow(...)` ile kullanilir."""

    def __init__(self, code: str, *, archived_ok: bool = False) -> None:
        if code not in perms.ALL_CODES and code != perms.AUTHENTICATED:
            raise ValueError(f"Bilinmeyen yetki: {code}")
        self.code = code
        self.archived_ok = archived_ok

    def __repr__(self) -> str:
        return f"Allow({self.code!r})"

    async def __call__(
        self, request: Request, session: DbSession, user: Annotated[User, Depends(get_current_user)]
    ) -> User:
        _required_permission.set(self.code)
        _archived_ok.set(self.archived_ok)
        if self.code == perms.AUTHENTICATED:
            return user
        grants = await current_grants(session, user)
        permission = perms.BY_CODE[self.code]
        if permission.scope == perms.Scope.GLOBAL:
            allowed = grants.has_global(self.code)
        elif permission.read:
            # Proje okuma: liste uclari gorunur projelere daraltilir, nesne uclari
            # projesinde denetlenir. Uyeligi olmayan kullanici bos liste gorur.
            allowed = True
        else:
            allowed = grants.has_anywhere(self.code)
        if not allowed:
            await _deny(session, request, user, self.code)
        if getattr(request.state, "api_token_id", None):
            from app.services import api_tokens

            api_tokens.authorize_permission(
                list(getattr(request.state, "api_token_scopes", []) or []), self.code
            )
        return user


class _PublicGate(_Gate):
    """Kimlik istemeyen rota (saglik, giris, konteyner olay ucu)."""

    def __init__(self) -> None:
        self.code = perms.PUBLIC
        self.archived_ok = False

    async def __call__(self) -> None:  # type: ignore[override]
        _required_permission.set(perms.PUBLIC)


def Allow(code: str, *, archived_ok: bool = False) -> Any:  # noqa: N802 - rota bildirimi
    """`@router.post(..., dependencies=[Allow("training:run")])`.

    `archived_ok`: arsivlenmis projede de calisir (iptal, durdurma, silme);
    olusturma ve duzenleme arsivde 409 `project_archived` doner.
    """
    if code == perms.PUBLIC:
        return Depends(_PublicGate())
    return Depends(_Gate(code, archived_ok=archived_ok))


async def require_project_permission(
    session: AsyncSession,
    user: User,
    project: Project,
    code: str,
    *,
    request: Request | None = None,
) -> None:
    """Projede `code` yetkisi yoksa 403 (denetim kaydiyla).

    Bir ucun bildirdiginden farkli ek bir yetki istedigi yerde kullanilir:
    ornegin model versiyonunu production'a almak (`model:promote`).
    """
    grants = await current_grants(session, user)
    if not grants.has_in_project(code, project.id):
        await _deny(session, request, user, code, project_id=project.id)


def is_admin(user: User) -> bool:
    """Proje sinirlarini asabilen yonetici mi?

    API token'iyla gelen istek yonetici SAYILMAZ (bkz. `require_roles`):
    sizan bir token tum projelerin verisine erisim anahtari olmamali.
    """
    return RoleName.ADMIN in user.role_names and not _via_api_token.get()


async def visible_project_ids(session: AsyncSession, user: User) -> list[uuid.UUID] | None:
    """Kullanicinin gorebilecegi projeler. None = hepsi (yonetici).

    `get_project_for_user` tek bir projeye erisimi denetler; liste uclari
    (proje secilmeden) ise bugune kadar TUM projelerin kayitlarini
    donduruyordu. Liste uclari bu kumeyle daraltilir.
    """
    grants = await current_grants(session, user)
    if "project:read" in grants.everywhere:
        # Yonetici ve guvenlik denetcisi butun projeleri gorur (token ile degil).
        return None
    return [uuid.UUID(pid) for pid, codes in grants.projects.items() if "project:read" in codes]


async def get_project_for_user(
    session: AsyncSession,
    project_id: uuid.UUID,
    user: User,
    *,
    permission: str | None = None,
) -> Project:
    """Satir duzeyi yetkilendirme: kullanici bu projede bu islemi yapabilir mi?

    Projeyi okuyamayan (uye degil, denetci degil) 403 `project.access_denied`.
    Istenen yetki (verilmezse rotanin bildirdigi) proje yetkisiyse o projedeki
    etkin yetkiyle denetlenir; yoksa 403 `permission.denied`. Arsivlenmis
    projede yalnizca okuma ve arsivden cikarma yapilir (409 `project_archived`).
    """

    project = (
        await session.execute(select(Project).where(Project.id == project_id))
    ).scalar_one_or_none()
    if project is None:
        raise NotFoundError("Proje bulunamadi.", detail={"project_id": str(project_id)})

    grants = await current_grants(session, user)
    granted = grants.in_project(project.id)
    if "project:read" not in granted:
        from app.models.enums import AuditResult
        from app.services.audit import AuditAction, record_audit

        await record_audit(
            session,
            action=AuditAction.PROJECT_ACCESS_DENIED,
            result=AuditResult.DENIED,
            user_id=user.id,
            actor_email=user.email,
            object_type="project",
            object_id=project_id,
            project_id=project_id,
        )
        await session.commit()
        raise ForbiddenError("Bu projeye erisiminiz yok.")

    code = permission or _required_permission.get()
    permission_def = perms.BY_CODE.get(code or "")
    if permission_def is not None and permission_def.scope == perms.Scope.PROJECT:
        if code not in granted:
            await _deny(session, None, user, code or "", project_id=project.id)
        if (
            project.archived_at is not None
            and not permission_def.read
            and code not in ARCHIVE_ALLOWED
            and not _archived_ok.get()
        ):
            raise ConflictError(
                "Proje arsivlenmis; arsivden cikarilmadan degisiklik yapilamaz.",
                code="project_archived",
                detail={"project_id": str(project.id), "permission": code},
            )
    return project


# Arsivlenmis projede de yapilabilen yazma islemleri.
ARCHIVE_ALLOWED = frozenset({"project:archive", "project:delete", "project:members"})


# --- Liste kapsami -----------------------------------------------------------


async def resolve_project_scope(
    session: AsyncSession, user: User, project_id: uuid.UUID | None
) -> list[uuid.UUID] | None:
    """Liste uclarinin proje kapsami.

    - `project_id` verildiyse erisim denetlenir (403) ve yalnizca o proje doner.
    - Verilmediyse kullanicinin gorebildigi projeler doner; `None` = hepsi
      (yalnizca oturumla gelen yonetici).

    Tek kural tek yerde: bir liste ucu proje secilmeden cagrildiginda baska
    projelerin kayitlarini dondurmemeli. Uclar bu degeri
    `scope_to_projects` ile sorguya uygular.
    """
    if project_id is not None:
        await get_project_for_user(session, project_id, user)
        return [project_id]
    return await visible_project_ids(session, user)


def scope_to_projects(stmt: _SelectT, column: Any, scope: Sequence[uuid.UUID] | None) -> _SelectT:
    """Sorguyu kapsamdaki projelere daraltir (`None` = daraltma yok)."""
    if scope is None:
        return stmt
    return stmt.where(column.in_(list(scope)))


# --- Capraz proje referanslari ----------------------------------------------


async def assert_same_project(
    session: AsyncSession,
    user: User,
    *,
    project_id: uuid.UUID,
    ref_project_id: uuid.UUID,
    code: str = "cross_project_reference",
    message: str = "Baska bir projenin kaynagi bu projede kullanilamaz.",
) -> None:
    """Istekte verilen kaynak (veri seti versiyonu, kosu, model versiyonu,
    checkpoint...) islem yapilan projeye mi ait?

    Kural:
    1. Ayni proje: izinli.
    2. Kullanici kaynagin projesine ERISEMIYORSA: 403 (`get_project_for_user`
       ile ayni yanit ve `project.access_denied` denetim kaydi). Kaynagin
       icerigi hicbir yolla disari sizmaz.
    3. Iki projeye de erisebiliyor ama projeler farkli: yalnizca yonetici
       icin ACIKCA izinli (oturumla; API token'i ile degil) ve loglanir.
       Digerleri 422 `code`.

    Eskiden yalnizca istegin `project_id`'si denetleniyordu; baska projenin
    kimligi govdeye yazilarak o projenin verisi okunabiliyor, hatta
    (etiket disa aktarimi) o projeye yazilabiliyordu.
    """
    if ref_project_id == project_id:
        return
    # Kaynagin projesinde yalnizca OKUMA erisimi aranir: kullanici orada bir sey
    # degistirmiyor. Eskiden istegin yazma yetkisiyle (or. `rag:run`) denetleniyor,
    # arsivli projenin versiyonuna basvuru "proje arsivlenmis" (409) ile
    # reddediliyordu; dogru yanit "baska projenin kaynagi" (422).
    await get_project_for_user(session, ref_project_id, user, permission="project:read")
    if is_admin(user):
        log.warning(
            "access.cross_project_reference_by_admin",
            project_id=str(project_id),
            ref_project_id=str(ref_project_id),
            code=code,
        )
        return
    raise ValidationError(
        message,
        code=code,
        detail={"project_id": str(project_id), "ref_project_id": str(ref_project_id)},
    )


async def dataset_version_project_id(session: AsyncSession, version_id: uuid.UUID) -> uuid.UUID:
    """Veri seti versiyonunun projesi (yoksa 404)."""
    from app.models.dataset import Dataset, DatasetVersion

    project_id = (
        await session.execute(
            select(Dataset.project_id)
            .join(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
            .where(DatasetVersion.id == version_id)
        )
    ).scalar_one_or_none()
    if project_id is None:
        raise NotFoundError("Veri seti versiyonu bulunamadi.")
    return project_id


async def model_version_project_id(session: AsyncSession, version_id: uuid.UUID) -> uuid.UUID:
    """Model versiyonunun projesi (yoksa 404)."""
    from app.models.model import FineTunedModel, ModelVersion

    project_id = (
        await session.execute(
            select(FineTunedModel.project_id)
            .join(ModelVersion, ModelVersion.fine_tuned_model_id == FineTunedModel.id)
            .where(ModelVersion.id == version_id)
        )
    ).scalar_one_or_none()
    if project_id is None:
        raise NotFoundError("Model versiyonu bulunamadi.")
    return project_id


async def checkpoint_project_id(session: AsyncSession, checkpoint_id: uuid.UUID) -> uuid.UUID:
    """Checkpoint'in (kosusunun) projesi (yoksa 404)."""
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingRun

    project_id = (
        await session.execute(
            select(TrainingRun.project_id)
            .join(Checkpoint, Checkpoint.run_id == TrainingRun.id)
            .where(Checkpoint.id == checkpoint_id)
        )
    ).scalar_one_or_none()
    if project_id is None:
        raise NotFoundError("Checkpoint bulunamadi.")
    return project_id


async def assert_dataset_version_in_project(
    session: AsyncSession, user: User, *, project_id: uuid.UUID, version_id: uuid.UUID
) -> None:
    """Istekte verilen veri seti versiyonu bu projenin mi?"""
    await assert_same_project(
        session,
        user,
        project_id=project_id,
        ref_project_id=await dataset_version_project_id(session, version_id),
        code="dataset_version_project_mismatch",
        message="Veri seti versiyonu bu projeye ait degil.",
    )


# --- Kisitli veri erisiminin denetimi ---------------------------------------


async def audit_restricted_access(
    session: AsyncSession,
    request: Request | None,
    user: User,
    *,
    dataset: Any,
    version_id: uuid.UUID | None,
    via: str,
    detail: dict[str, Any] | None = None,
) -> None:
    """`restricted` siniflandirmali veri setine her ICERIK erisimi denetime yazilir.

    Kilavuz 5.4: "Kisitli secilirse ... her erisim denetime yazilir."
    Indirme baglantisi yaziliyordu; ama onizleme (satirlarin kendisi),
    etiketleme gorevi ve ses yonlendirmesi ayni icerigi kayitsiz veriyordu.
    Diger siniflarda kayit yazilmaz (her onizleme bir satir olurdu).
    """
    from app.services.audit import AuditAction, record_audit

    if str(getattr(dataset, "classification", "")) != str(DataClassification.RESTRICTED):
        return
    # Kisitli icerik `dataset:restricted` ister (sahip, bakimci, katkici); izleyici
    # ve onaylayici projenin kaydini gorur ama icerigi goremez.
    grants = await current_grants(session, user)
    if not grants.has_in_project("dataset:restricted", dataset.project_id):
        await _deny(session, request, user, "dataset:restricted", project_id=dataset.project_id)
    await record_audit(
        session,
        action=AuditAction.DATASET_PREVIEW if via == "preview" else AuditAction.DATASET_ACCESS,
        user_id=user.id,
        actor_email=user.email,
        object_type="dataset_version" if version_id is not None else "dataset",
        object_id=version_id if version_id is not None else dataset.id,
        project_id=dataset.project_id,
        ip=client_ip(request) if request is not None else None,
        user_agent=request.headers.get("user-agent") if request is not None else None,
        detail={
            "via": via,
            "dataset_id": str(dataset.id),
            "classification": str(dataset.classification),
            **(detail or {}),
        },
    )
    # Istek sonradan hata ile bitse de erisim kaydi kalmali.
    await session.commit()


def client_ip(request: Request) -> str | None:
    """Denetim kaydindaki istemci adresi.

    `X-Forwarded-For`'un ilk ogesi istemcinin yazdigi bir basliktir: denetim
    kaydina uydurma bir adres yazilabilirdi. nginx `X-Real-IP`'yi TCP esiyle
    EZER; once o, yoksa TCP esi (hiz siniriyla ayni kaynak, `rate_limit_ip`).
    """
    real = (request.headers.get("x-real-ip") or "").strip()
    if real:
        return real[:64]
    return request.client.host if request.client else None


def rate_limit_ip(request: Request) -> str:
    """Hiz siniri icin istemci adresi.

    `X-Forwarded-For`'un ilk ogesi istemcinin yazdigi bir basliktir (nginx
    `$proxy_add_x_forwarded_for` onu KORUR): her istekte farkli bir deger
    yazarak sinir atlatilabilirdi. nginx `X-Real-IP`'yi `$remote_addr` ile
    EZER; bu yuzden once o, yoksa TCP esi kullanilir. API portuna dogrudan
    gelen biri `X-Real-IP` yazabilir; buna karsi e-posta basina ayri bir
    sinir vardir (`core/rate_limit`).
    """
    real = (request.headers.get("x-real-ip") or "").strip()
    if real:
        return real[:64]
    return request.client.host if request.client else "unknown"
