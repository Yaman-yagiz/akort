"""Permission catalog, built-in roles and computation of effective permissions (RBAC).

Why
---
The platform had three global roles (admin, researcher, viewer) and endpoints
were separated only with `RequireAdmin` / `RequireResearcher`. The `role` field
of a project membership was never read for authorization: a member of a project
could do anything in that project; roles such as auditor, operator or approver
could not be defined.

Model
-----
- A **permission** has the form `resource:action` and has a scope: `global`
  (users, roles, audit, secrets, infrastructure) or `project` (data,
  training, evaluation, model, export, session, approval).
- A **global role** is given to a user (`UserRole`). It can have global
  permissions and project permissions that apply in all projects (the admin
  can do everything, the security auditor reads every project).
- A **project role** is given to a membership (`ProjectMember.role`) and applies
  only in that project.
- **Read-only account:** a user whose global roles are all `read_only`
  (viewer, security auditor) gets only read permissions, whatever the project
  role. This keeps the old "a viewer cannot write" rule.
- **Custom role:** an admin defines a global or project role in the UI; built-in
  roles cannot be changed. Roles are stored in the `roles` table (`permissions`).

Effective permissions = permissions of the global roles (project permissions in
every project) + permissions of the membership role (in that project); for a
read-only account, everything except reads is removed. An API token is never an
admin: for a request with a token, global roles grant only read permissions
(services/api_tokens).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Scope(StrEnum):
    GLOBAL = "global"
    PROJECT = "project"


@dataclass(frozen=True, slots=True)
class Permission:
    code: str
    scope: Scope
    description: str
    # Read-only: applies to read-only accounts and to the `read` scope of an API token.
    read: bool = False


def _p(code: str, scope: Scope, description: str, *, read: bool = False) -> Permission:
    return Permission(code=code, scope=scope, description=description, read=read)


G, P = Scope.GLOBAL, Scope.PROJECT

CATALOG: tuple[Permission, ...] = (
    # --- Global -------------------------------------------------------------------------
    _p("users:read", G, "List users and their roles", read=True),
    _p("users:manage", G, "Create, update and delete users, reset MFA"),
    _p("roles:read", G, "View roles and the permission catalog", read=True),
    _p("roles:manage", G, "Create, edit and delete custom roles"),
    _p("audit:read", G, "Read audit logs", read=True),
    _p("audit:export", G, "Export audit logs", read=True),
    _p("credentials:manage", G, "Manage Hugging Face and other secrets"),
    _p("webhooks:manage", G, "Define webhooks and monitor deliveries"),
    _p("catalog:manage", G, "Base model catalog: import, edit, delete"),
    _p("infrastructure:read", G, "View infrastructure, queue and hardware status", read=True),
    _p("infrastructure:operate", G, "Close orphaned jobs, retention and cleanup operations"),
    _p("projects:create", G, "Create projects"),
    _p("projects:read_all", G, "Also read projects one is not a member of", read=True),
    _p("governance:manage", G, "Organization-wide governance settings"),
    _p("api_tokens:use", G, "Create own API tokens"),
    # --- Project ------------------------------------------------------------------------
    _p("project:read", P, "Read the project and its records", read=True),
    _p("project:update", P, "Update project details"),
    _p("project:archive", P, "Archive and unarchive the project"),
    _p("project:delete", P, "Delete the project"),
    _p("project:members", P, "Add and remove members, assign project roles"),
    _p("project:governance", P, "Two-person rule, quota and project governance"),
    _p("dataset:write", P, "Create, upload and validate datasets and versions, datasheet"),
    _p("dataset:delete", P, "Delete datasets and versions"),
    _p("dataset:restricted", P, "View the content of datasets with restricted classification"),
    _p("labeling:annotate", P, "Annotate labeling tasks"),
    _p("labeling:manage", P, "Set up and export labeling projects"),
    _p("training:run", P, "Start, cancel and resume trainings and sweeps"),
    _p("training:delete", P, "Delete training jobs, sweeps and checkpoints"),
    _p("evaluation:run", P, "Evaluation and test set operations"),
    _p("evaluation:delete", P, "Delete evaluations"),
    _p("model:write", P, "Create model versions, declarations, model card"),
    _p("model:promote", P, "Promote model versions (staging, production)"),
    _p("model:approve", P, "Approve or reject approval requests (four eyes)"),
    _p("model:delete", P, "Archive and delete model versions"),
    _p("export:run", P, "Start exports"),
    _p("export:delete", P, "Delete exports"),
    _p("export:publish", P, "Publish to Hugging Face Hub"),
    _p("rag:run", P, "RAG indexing and evaluation"),
    _p("inference:run", P, "Open and close inference sessions"),
    _p("inference:use", P, "Chat with and benchmark an open session"),
)

BY_CODE: dict[str, Permission] = {p.code: p for p in CATALOG}
GLOBAL_CODES = frozenset(p.code for p in CATALOG if p.scope == Scope.GLOBAL)
PROJECT_CODES = frozenset(p.code for p in CATALOG if p.scope == Scope.PROJECT)
READ_CODES = frozenset(p.code for p in CATALOG if p.read)
ALL_CODES = frozenset(BY_CODE)

# Route declarations: endpoints that need no permission (health, login) and
# endpoints that need only a session (my own profile, my own tokens).
PUBLIC = "public"
AUTHENTICATED = "authenticated"
ROUTE_MARKERS = frozenset({PUBLIC, AUTHENTICATED})


@dataclass(frozen=True, slots=True)
class BuiltinRole:
    name: str
    scope: Scope
    title: str
    description: str
    permissions: frozenset[str]
    # Global role: an account whose roles are all read-only gets no writes from a project role.
    read_only: bool = False


_PROJECT_READ = frozenset({"project:read"})
_CONTRIBUTOR = frozenset(
    {
        "project:read",
        "dataset:write",
        "dataset:restricted",
        "labeling:annotate",
        "labeling:manage",
        "training:run",
        "evaluation:run",
        "model:write",
        "export:run",
        "rag:run",
        "inference:run",
        "inference:use",
    }
)
_MAINTAINER = _CONTRIBUTOR | frozenset(
    {
        "project:update",
        "dataset:delete",
        "training:delete",
        "evaluation:delete",
        "model:promote",
        "model:approve",
        "model:delete",
        "export:delete",
        "export:publish",
    }
)
# The two-person rule and quotas (`project:governance`) are NOT given to the project
# owner: if the owner could turn off four-eyes control in their own project, the control
# would be meaningless. An admin (or a custom role) grants them.
_OWNER = _MAINTAINER | frozenset({"project:archive", "project:delete", "project:members"})

GLOBAL_ROLES: tuple[BuiltinRole, ...] = (
    BuiltinRole(
        "admin",
        G,
        "Administrator",
        "Every permission, in every project.",
        ALL_CODES,
    ),
    BuiltinRole(
        "security_auditor",
        G,
        "Security auditor",
        "Audit logs, users and roles; sees every project read-only.",
        frozenset(
            {
                "users:read",
                "roles:read",
                "audit:read",
                "audit:export",
                "infrastructure:read",
                "projects:read_all",
                "project:read",
                "api_tokens:use",
            }
        ),
        read_only=True,
    ),
    BuiltinRole(
        "operator",
        G,
        "Platform operator",
        "Infrastructure, model catalog, secrets and webhooks; reaches project data "
        "through membership.",
        frozenset(
            {
                "users:read",
                "roles:read",
                "infrastructure:read",
                "infrastructure:operate",
                "catalog:manage",
                "credentials:manage",
                "webhooks:manage",
                "api_tokens:use",
            }
        ),
    ),
    BuiltinRole(
        "researcher",
        G,
        "Researcher",
        "Creates projects; in member projects has what the project role grants.",
        frozenset({"projects:create", "infrastructure:read", "api_tokens:use", "roles:read"}),
    ),
    BuiltinRole(
        "viewer",
        G,
        "Viewer",
        "Read-only account: reads member projects and never writes, whatever the project role.",
        frozenset({"infrastructure:read", "api_tokens:use"}),
        read_only=True,
    ),
)

PROJECT_ROLES: tuple[BuiltinRole, ...] = (
    BuiltinRole(
        "owner",
        P,
        "Owner",
        "Everything in the project: members, archive, delete. The two-person rule and "
        "quota stay with administrators.",
        _OWNER,
    ),
    BuiltinRole(
        "maintainer",
        P,
        "Maintainer",
        "Content management: delete, promote, approve, publish; cannot manage members.",
        _MAINTAINER,
    ),
    BuiltinRole(
        "contributor",
        P,
        "Contributor",
        "Data, labeling, training, evaluation, export and sessions; no delete or approval.",
        _CONTRIBUTOR,
    ),
    BuiltinRole(
        "approver",
        P,
        "Approver",
        "Reads the project and decides approval requests (four eyes).",
        frozenset({"project:read", "model:approve"}),
    ),
    BuiltinRole("viewer", P, "Viewer", "Reads the project (read-only).", _PROJECT_READ),
)

BUILTIN_GLOBAL = {r.name: r for r in GLOBAL_ROLES}
BUILTIN_PROJECT = {r.name: r for r in PROJECT_ROLES}
DEFAULT_PROJECT_ROLE = "contributor"
CREATOR_PROJECT_ROLE = "owner"
# Old membership values (before 0037): `researcher`, `member` -> contributor, `admin` -> owner.
LEGACY_PROJECT_ROLES = {"researcher": "contributor", "member": "contributor", "admin": "owner"}


def validate_codes(codes: list[str] | set[str] | frozenset[str], scope: Scope) -> list[str]:
    """Permission list for a role: an unknown code or an out-of-scope code is an error."""
    from app.core.errors import ValidationError

    unknown = sorted(set(codes) - ALL_CODES)
    if unknown:
        raise ValidationError(
            f"Unknown permission: {', '.join(unknown)}.",
            code="unknown_permission",
            detail={"unknown": unknown},
        )
    if scope == Scope.PROJECT:
        outside = sorted(set(codes) - PROJECT_CODES)
        if outside:
            raise ValidationError(
                f"A project role carries only project permissions: {', '.join(outside)}.",
                code="permission_scope_mismatch",
                detail={"outside": outside},
            )
    result = set(codes)
    if scope == Scope.PROJECT:
        # Every project role reads the project: writing to a project you cannot read is pointless.
        result.add("project:read")
    return sorted(result)


@dataclass(slots=True)
class Grants:
    """Effective permissions of a request: global and per project."""

    global_codes: frozenset[str] = field(default_factory=frozenset)
    # Project permissions from global roles that apply in every project.
    everywhere: frozenset[str] = field(default_factory=frozenset)
    projects: dict[str, frozenset[str]] = field(default_factory=dict)
    read_only: bool = False
    via_api_token: bool = False

    def has_global(self, code: str) -> bool:
        return code in self.global_codes

    def in_project(self, project_id: object) -> frozenset[str]:
        return self.everywhere | self.projects.get(str(project_id), frozenset())

    def has_in_project(self, code: str, project_id: object) -> bool:
        return code in self.in_project(project_id)

    def has_anywhere(self, code: str) -> bool:
        if code in self.global_codes or code in self.everywhere:
            return True
        return any(code in codes for codes in self.projects.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "global": sorted(self.global_codes),
            "all_projects": sorted(self.everywhere),
            "projects": {pid: sorted(codes) for pid, codes in self.projects.items()},
            "read_only": self.read_only,
        }


def compute_grants(
    *,
    global_roles: list[tuple[frozenset[str], bool]],
    memberships: dict[str, frozenset[str]],
    via_api_token: bool = False,
) -> Grants:
    """Effective permissions.

    `global_roles`: list of (the role's permissions, is it read-only).
    `memberships`: project id -> permissions of the membership role.
    """
    codes: set[str] = set()
    for permissions, _read_only in global_roles:
        codes |= set(permissions)
    read_only = bool(global_roles) and all(read_only for _codes, read_only in global_roles)
    if via_api_token:
        # A token is never an admin: only reads from the global roles.
        codes &= READ_CODES | {"api_tokens:use"}
        codes.discard("projects:read_all")
    global_codes = frozenset(codes & GLOBAL_CODES)
    everywhere = frozenset(codes & PROJECT_CODES)
    projects: dict[str, frozenset[str]] = {}
    for project_id, permissions in memberships.items():
        allowed = frozenset(permissions) | {"project:read"}
        if read_only:
            allowed = allowed & READ_CODES
        projects[project_id] = frozenset(allowed)
    if read_only:
        everywhere = everywhere & READ_CODES
    if via_api_token:
        # Even an admin's or auditor's token sees only the projects it is a member of.
        everywhere = frozenset()
    return Grants(
        global_codes=global_codes,
        everywhere=everywhere,
        projects=projects,
        read_only=read_only,
        via_api_token=via_api_token,
    )
