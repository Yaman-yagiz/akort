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
    _p("users:read", G, "Kullanicilari ve rollerini listeleme", read=True),
    _p("users:manage", G, "Kullanici olusturma, guncelleme, silme, MFA sifirlama"),
    _p("roles:read", G, "Rolleri ve yetki katalogunu gorme", read=True),
    _p("roles:manage", G, "Ozel rol olusturma, duzenleme, silme"),
    _p("audit:read", G, "Denetim kayitlarini okuma", read=True),
    _p("audit:export", G, "Denetim kayitlarini disa aktarma", read=True),
    _p("credentials:manage", G, "Hugging Face ve diger sirlari yonetme"),
    _p("webhooks:manage", G, "Webhook tanimlama ve gonderimleri izleme"),
    _p("catalog:manage", G, "Taban model katalogu: ice aktarma, duzenleme, silme"),
    _p("infrastructure:read", G, "Altyapi, kuyruk ve donanim durumunu gorme", read=True),
    _p("infrastructure:operate", G, "Kopmus isleri kapatma, saklama ve temizlik islemleri"),
    _p("projects:create", G, "Proje olusturma"),
    _p("projects:read_all", G, "Uyesi olmadigi projeleri de okuma", read=True),
    _p("governance:manage", G, "Kurum geneli yonetisim ayarlari"),
    _p("api_tokens:use", G, "Kendi API token'larini olusturma"),
    # --- Project ------------------------------------------------------------------------
    _p("project:read", P, "Projeyi ve kayitlarini okuma", read=True),
    _p("project:update", P, "Proje bilgilerini guncelleme"),
    _p("project:archive", P, "Projeyi arsivleme ve arsivden cikarma"),
    _p("project:delete", P, "Projeyi silme"),
    _p("project:members", P, "Uye ekleme, cikarma, proje rolu verme"),
    _p("project:governance", P, "Iki kisi kurali, kota ve proje yonetisimi"),
    _p("dataset:write", P, "Veri seti ve versiyon olusturma, yukleme, dogrulama, datasheet"),
    _p("dataset:delete", P, "Veri seti ve versiyon silme"),
    _p("dataset:restricted", P, "Kisitli siniflandirmali veri setinin icerigini gorme"),
    _p("labeling:annotate", P, "Etiketleme gorevi yapma"),
    _p("labeling:manage", P, "Etiketleme projesi kurma ve disa aktarma"),
    _p("training:run", P, "Egitim, tarama baslatma, iptal etme, devam ettirme"),
    _p("training:delete", P, "Egitim isi, tarama ve checkpoint silme"),
    _p("evaluation:run", P, "Degerlendirme ve test seti islemleri"),
    _p("evaluation:delete", P, "Degerlendirme silme"),
    _p("model:write", P, "Model versiyonu olusturma, beyanlar, model karti"),
    _p("model:promote", P, "Model versiyonunu asama yukseltme (staging, production)"),
    _p("model:approve", P, "Onay isteklerini onaylama ya da reddetme (dort goz)"),
    _p("model:delete", P, "Model versiyonu arsivleme ve silme"),
    _p("export:run", P, "Disa aktarim baslatma"),
    _p("export:delete", P, "Disa aktarim silme"),
    _p("export:publish", P, "Hugging Face Hub'a yayin"),
    _p("rag:run", P, "RAG indeksi ve degerlendirmesi"),
    _p("inference:run", P, "Cikarim oturumu acma ve kapatma"),
    _p("inference:use", P, "Acik oturumla sohbet ve olcum"),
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
        "Yonetici",
        "Butun yetkiler, butun projelerde.",
        ALL_CODES,
    ),
    BuiltinRole(
        "security_auditor",
        G,
        "Guvenlik denetcisi",
        "Denetim kayitlari, kullanicilar ve roller; butun projeleri salt okunur gorur.",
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
        "Platform operatoru",
        "Altyapi, model katalogu, sirlar ve webhook'lar; proje verisine uyeligiyle erisir.",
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
        "Arastirmaci",
        "Proje olusturur; uye oldugu projelerde proje rolu kadar yetkilidir.",
        frozenset({"projects:create", "infrastructure:read", "api_tokens:use", "roles:read"}),
    ),
    BuiltinRole(
        "viewer",
        G,
        "Gozlemci",
        "Salt okunur hesap: uye oldugu projeleri okur, proje rolunden bagimsiz yazamaz.",
        frozenset({"infrastructure:read", "api_tokens:use"}),
        read_only=True,
    ),
)

PROJECT_ROLES: tuple[BuiltinRole, ...] = (
    BuiltinRole(
        "owner",
        P,
        "Sahip",
        "Projede her sey: uyeler, arsiv, silme. Iki kisi kurali ve kota yoneticidedir.",
        _OWNER,
    ),
    BuiltinRole(
        "maintainer",
        P,
        "Bakimci",
        "Icerik yonetimi: silme, asama yukseltme, onay, yayin; uyeleri yonetemez.",
        _MAINTAINER,
    ),
    BuiltinRole(
        "contributor",
        P,
        "Katkici",
        "Veri, etiketleme, egitim, degerlendirme, disa aktarim ve oturum; silme ve onay yok.",
        _CONTRIBUTOR,
    ),
    BuiltinRole(
        "approver",
        P,
        "Onaylayici",
        "Projeyi okur ve onay isteklerini karara baglar (dort goz).",
        frozenset({"project:read", "model:approve"}),
    ),
    BuiltinRole("viewer", P, "Izleyici", "Projeyi salt okunur gorur.", _PROJECT_READ),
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
            f"Bilinmeyen yetki: {', '.join(unknown)}.",
            code="unknown_permission",
            detail={"unknown": unknown},
        )
    if scope == Scope.PROJECT:
        outside = sorted(set(codes) - PROJECT_CODES)
        if outside:
            raise ValidationError(
                f"Proje rolu yalnizca proje yetkisi tasir: {', '.join(outside)}.",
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
