"""Shared FastAPI dependencies: identity, permissions (RBAC), project access.

The permission model is in `app/core/permissions.py`. Every route declares the
permission it needs with `dependencies=[Allow("resource:action")]`; a route that
declares none is closed (`route_permission_missing`). Project permissions are
checked in `get_project_for_user`, against the effective permissions in that
project. Every denial is written to the audit log.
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
from app.core.routes import matched_route
from app.core.security import decode_token, issued_before
from app.db.session import get_db
from app.models.enums import DataClassification, RoleName
from app.models.identity import Project, User
from app.services.auth_provider import get_auth_provider

# `scope="function"`: the session (including commit) closes BEFORE the response is SENT.
# FastAPI 0.118+ runs the teardown of a yield dependency AFTER the response by
# default: when the client got the 201 and read right away, the record was not
# committed yet (live: a file upload to a new version got 404), and a commit
# error never reached the client either.
DbSession = Annotated[AsyncSession, Depends(get_db, scope="function")]

log = get_logger(__name__)

# Was the request authenticated with an API token? A token is NEVER an admin
# (`services/api_tokens`): even an admin user's token sees only the projects
# they are a member or owner of. `get_current_user` sets it explicitly on every
# request; the default is False (for example the SSE ticket).
_via_api_token: ContextVar[bool] = ContextVar("via_api_token", default=False)
# The permission the route declares (`Allow`); `get_project_for_user` uses it in project checks.
_required_permission: ContextVar[str | None] = ContextVar("required_permission", default=None)
# Whether the route also works in an archived project (cancel, stop, delete).
_archived_ok: ContextVar[bool] = ContextVar("archived_ok", default=False)

# Any SELECT, whatever its columns. SQLAlchemy 2.1 makes `Select` generic over each
# column type (PEP 646), so `Select[Any]` would mean a single column.
_SelectT = TypeVar("_SelectT", bound=Select[*tuple[Any, ...]])


def _bearer_token(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError("Credentials are missing.", code="missing_credentials")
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
        # API token: the scope is checked against this request's route. The route is
        # resolved BEFORE the dependencies; its tags are read from here.
        record = await api_tokens.resolve(session, token)
        route = matched_route(request.scope)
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
        raise AuthenticationError("User not found or inactive.", code="user_inactive")
    user_id_var.set(str(user.id))
    return user


async def assert_session_open(
    session: AsyncSession, user: User | None, payload: dict[str, Any]
) -> str | None:
    """Whether the access token's session is still open; return the open session's id (`rt`).

    - The password changed or a stolen session was caught: an access token issued
      BEFORE that moment is invalid (services/auth.revoke_sessions).
    - This session was closed (logout): the access token tied to it is invalid too.
      It used to keep working after logout until it expired (30 min). Old tokens
      without `rt` are subject only to the first rule.
    """
    revoked = getattr(user, "sessions_revoked_at", None)
    if revoked is not None and issued_before(payload, revoked):
        raise AuthenticationError("The session was ended. Sign in again.", code="session_revoked")
    session_jti = payload.get("rt")
    if not session_jti:
        return None
    from app.services.auth import session_ended

    if await session_ended(session, str(session_jti)):
        raise AuthenticationError("The session was ended. Sign in again.", code="session_revoked")
    return str(session_jti)


CurrentUser = Annotated[User, Depends(get_current_user)]


# --- Permission declaration (RBAC) -----------------------------------------------------


def _route_is_declared(route: Any) -> bool:
    """Does the route's EFFECTIVE dependency list (`matched_route`) hold an `Allow` gate?

    The effective list also has the dependencies added by `include_router`; it is
    the list FastAPI runs, and the one the route check test reads (`api_routes`).
    """
    dependant = getattr(route, "dependant", None)
    calls = [d.call for d in getattr(dependant, "dependencies", [])] if dependant else []
    return any(isinstance(call, _Gate) for call in calls)


def _require_declared_route(request: Request) -> None:
    """A route that declares no permission is closed: a new endpoint cannot stay open silently."""
    route = matched_route(request.scope)
    if route is None or _route_is_declared(route):
        return
    log.error("rbac.route_permission_missing", path=route.path)
    raise ForbiddenError(
        "This endpoint declares no permission; access is closed.",
        code="route_permission_missing",
        detail={"path": route.path},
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

    route = matched_route(request.scope) if request is not None else None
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
            "path": route.path if route is not None else None,
            "via_api_token": _via_api_token.get(),
        },
    )
    await session.commit()
    permission = perms.BY_CODE.get(code)
    raise ForbiddenError(
        "You do not have permission for this"
        + (f": {permission.description}." if permission is not None else "."),
        code="permission_denied",
        detail={"permission": code, **({"project_id": str(project_id)} if project_id else {})},
    )


async def current_grants(session: AsyncSession, user: User) -> perms.Grants:
    from app.services import rbac

    return await rbac.grants_for(session, user, via_api_token=_via_api_token.get())


class _Gate:
    """The route's permission declaration. Used through `Allow(...)`."""

    def __init__(self, code: str, *, archived_ok: bool = False) -> None:
        if code not in perms.ALL_CODES and code != perms.AUTHENTICATED:
            raise ValueError(f"Unknown permission: {code}")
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
            # Project read: list endpoints are narrowed to visible projects, object
            # endpoints are checked in their project. A user with no membership sees
            # an empty list.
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
    """Route that needs no identity (health, login, container event endpoint)."""

    def __init__(self) -> None:
        self.code = perms.PUBLIC
        self.archived_ok = False

    async def __call__(self) -> None:  # type: ignore[override]
        _required_permission.set(perms.PUBLIC)


def Allow(code: str, *, archived_ok: bool = False) -> Any:  # noqa: N802 - route declaration
    """`@router.post(..., dependencies=[Allow("training:run")])`.

    `archived_ok`: also works in an archived project (cancel, stop, delete);
    create and edit return 409 `project_archived` in an archive.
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
    """403 (with an audit record) if the project lacks the `code` permission.

    Used where an endpoint needs an extra permission besides the declared one:
    for example moving a model version to production (`model:promote`).
    """
    grants = await current_grants(session, user)
    if not grants.has_in_project(code, project.id):
        await _deny(session, request, user, code, project_id=project.id)


def is_admin(user: User) -> bool:
    """Is this an admin who can cross project boundaries?

    A request with an API token does NOT COUNT as admin (see `require_roles`):
    a leaked token must not be a key to the data of all projects.
    """
    return RoleName.ADMIN in user.role_names and not _via_api_token.get()


async def visible_project_ids(session: AsyncSession, user: User) -> list[uuid.UUID] | None:
    """Projects the user can see. None = all (admin).

    `get_project_for_user` checks access to a single project; list endpoints
    (without a project chosen), however, returned records of ALL projects until
    now. List endpoints are narrowed with this set.
    """
    grants = await current_grants(session, user)
    if "project:read" in grants.everywhere:
        # Admins and security auditors see all projects (not with a token).
        return None
    return [uuid.UUID(pid) for pid, codes in grants.projects.items() if "project:read" in codes]


async def get_project_for_user(
    session: AsyncSession,
    project_id: uuid.UUID,
    user: User,
    *,
    permission: str | None = None,
) -> Project:
    """Row-level authorization: can the user do this operation in this project?

    A user who cannot read the project (not a member, not an auditor) gets 403
    `project.access_denied`. If the requested permission (the route's declared
    one if not given) is a project permission, it is checked against the effective
    permissions in that project; otherwise 403 `permission.denied`. In an archived
    project only reads and unarchiving are allowed (409 `project_archived`).
    """

    project = (
        await session.execute(select(Project).where(Project.id == project_id))
    ).scalar_one_or_none()
    if project is None:
        raise NotFoundError("Project not found.", detail={"project_id": str(project_id)})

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
        raise ForbiddenError("You do not have access to this project.")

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
                "The project is archived; restore it before making changes.",
                code="project_archived",
                detail={"project_id": str(project.id), "permission": code},
            )
    return project


# Write operations that are also allowed in an archived project.
ARCHIVE_ALLOWED = frozenset({"project:archive", "project:delete", "project:members"})


# --- List scope --------------------------------------------------------------


async def resolve_project_scope(
    session: AsyncSession, user: User, project_id: uuid.UUID | None
) -> list[uuid.UUID] | None:
    """Project scope of list endpoints.

    - If `project_id` is given, access is checked (403) and only that project is returned.
    - If not, the projects the user can see are returned; `None` = all
      (only an admin with a session).

    One rule in one place: a list endpoint called without a project must not
    return records of other projects. Endpoints apply this value to the query
    with `scope_to_projects`.
    """
    if project_id is not None:
        await get_project_for_user(session, project_id, user)
        return [project_id]
    return await visible_project_ids(session, user)


def scope_to_projects(stmt: _SelectT, column: Any, scope: Sequence[uuid.UUID] | None) -> _SelectT:
    """Narrow the query to the projects in scope (`None` = no narrowing)."""
    if scope is None:
        return stmt
    return stmt.where(column.in_(list(scope)))


# --- Cross-project references -----------------------------------------------


async def assert_same_project(
    session: AsyncSession,
    user: User,
    *,
    project_id: uuid.UUID,
    ref_project_id: uuid.UUID,
    code: str = "cross_project_reference",
    message: str = "A resource of another project cannot be used in this project.",
) -> None:
    """Does the resource given in the request (dataset version, run, model version,
    checkpoint...) belong to the project being worked on?

    Rule:
    1. Same project: allowed.
    2. If the user CANNOT ACCESS the resource's project: 403 (the same response as
       `get_project_for_user` and a `project.access_denied` audit record). The
       resource's content leaks out by no path.
    3. The user can access both projects but they differ: EXPLICITLY allowed only
       for an admin (with a session; not with an API token) and logged.
       Others get 422 `code`.

    Only the request's `project_id` used to be checked; by writing another
    project's id into the body, that project's data could be read, and even
    (label export) written to.
    """
    if ref_project_id == project_id:
        return
    # Only READ access is required in the resource's project: the user is not
    # changing anything there. It used to be checked with the request's write
    # permission (e.g. `rag:run`), and a reference to a version in an archived project
    # was rejected with "project archived" (409); the right answer is "another
    # project's resource" (422).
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
    """The dataset version's project (404 if missing)."""
    from app.models.dataset import Dataset, DatasetVersion

    project_id = (
        await session.execute(
            select(Dataset.project_id)
            .join(DatasetVersion, DatasetVersion.dataset_id == Dataset.id)
            .where(DatasetVersion.id == version_id)
        )
    ).scalar_one_or_none()
    if project_id is None:
        raise NotFoundError("Dataset version not found.")
    return project_id


async def model_version_project_id(session: AsyncSession, version_id: uuid.UUID) -> uuid.UUID:
    """The model version's project (404 if missing)."""
    from app.models.model import FineTunedModel, ModelVersion

    project_id = (
        await session.execute(
            select(FineTunedModel.project_id)
            .join(ModelVersion, ModelVersion.fine_tuned_model_id == FineTunedModel.id)
            .where(ModelVersion.id == version_id)
        )
    ).scalar_one_or_none()
    if project_id is None:
        raise NotFoundError("Model version not found.")
    return project_id


async def checkpoint_project_id(session: AsyncSession, checkpoint_id: uuid.UUID) -> uuid.UUID:
    """The project of the checkpoint (of its run) (404 if missing)."""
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
        raise NotFoundError("Checkpoint not found.")
    return project_id


async def assert_dataset_version_in_project(
    session: AsyncSession, user: User, *, project_id: uuid.UUID, version_id: uuid.UUID
) -> None:
    """Does the dataset version given in the request belong to this project?"""
    await assert_same_project(
        session,
        user,
        project_id=project_id,
        ref_project_id=await dataset_version_project_id(session, version_id),
        code="dataset_version_project_mismatch",
        message="The dataset version does not belong to this project.",
    )


# --- Audit of restricted data access ----------------------------------------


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
    """Every CONTENT access to a dataset classified `restricted` is audited.

    Guide 5.4: "If restricted is chosen ... every access is written to the audit log."
    The download link was recorded; but the preview (the rows themselves), the
    labeling task and the audio redirect gave the same content without a record.
    Other classes are not recorded (every preview would be a row).
    """
    from app.services.audit import AuditAction, record_audit

    if str(getattr(dataset, "classification", "")) != str(DataClassification.RESTRICTED):
        return
    # Restricted content needs `dataset:restricted` (owner, maintainer, contributor);
    # viewers and approvers see the project's record but not the content.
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
    # The access record must stay even if the request later ends with an error.
    await session.commit()


def client_ip(request: Request) -> str | None:
    """Client address in the audit record.

    The first item of `X-Forwarded-For` is a header the client writes: a made-up
    address could be written to the audit record. nginx OVERWRITES `X-Real-IP`
    with the TCP peer; that one first, otherwise the TCP peer (the same source as
    the rate limit, `rate_limit_ip`).
    """
    real = (request.headers.get("x-real-ip") or "").strip()
    if real:
        return real[:64]
    return request.client.host if request.client else None


def rate_limit_ip(request: Request) -> str:
    """Client address for the rate limit.

    The first item of `X-Forwarded-For` is a header the client writes (nginx
    `$proxy_add_x_forwarded_for` KEEPS it): the limit could be bypassed by
    writing a different value on every request. nginx OVERWRITES `X-Real-IP`
    with `$remote_addr`; so that one is used first, otherwise the TCP peer.
    Someone coming straight to the API port can write `X-Real-IP`; against that
    there is a separate per-email limit (`core/rate_limit`).
    """
    real = (request.headers.get("x-real-ip") or "").strip()
    if real:
        return real[:64]
    return request.client.host if request.client else "unknown"
