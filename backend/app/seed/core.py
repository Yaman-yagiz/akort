"""Seed orchestration."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logging import get_logger
from app.core.security import hash_password
from app.db.session import session_scope
from app.models.enums import ComputeProviderKind, ProjectDomain, RoleName
from app.models.identity import (
    Organization,
    Project,
    ProjectMember,
    Role,
    SecretReference,
    User,
    UserRole,
)
from app.models.infra import ComputeNode, ComputeProviderRecord
from app.services.projects import slugify

log = get_logger(__name__)

DEMO_USERS = [
    ("researcher@example.com", "researcher12345", "Researcher", RoleName.RESEARCHER),
    ("viewer@example.com", "viewer12345", "Viewer", RoleName.VIEWER),
]

_CREATED_SEED_USERS = "seed_created_user_ids"

DEMO_PROJECT_NAME = "Cybersecurity Demo"
# Slug of the demo project's earlier (Turkish) name. Installations seeded before the
# translation keep that project; looking it up by this slug too keeps the seed from
# creating a second demo project there.
LEGACY_DEMO_PROJECT_SLUG = "siber-guvenlik-demo"


async def seed_roles(session: AsyncSession) -> dict[str, Role]:
    """Built-in roles (app/core/permissions.py). Returns: global roles, by name.

    Migration 0037 already creates the built-in roles; this fills the gap on an empty
    database (tests) and when a new built-in role is added.
    """
    from app.core.permissions import GLOBAL_ROLES, PROJECT_ROLES

    rows = list((await session.execute(select(Role))).scalars())
    existing = {(r.scope, r.name): r for r in rows}
    for builtin in (*GLOBAL_ROLES, *PROJECT_ROLES):
        key = (str(builtin.scope), builtin.name)
        role = existing.get(key)
        if role is None:
            role = Role(name=builtin.name, scope=str(builtin.scope))
            session.add(role)
            existing[key] = role
        role.title = builtin.title
        role.description = builtin.description
        role.is_builtin = True
        role.read_only = builtin.read_only
    await session.flush()
    return {name: role for (scope, name), role in existing.items() if scope == "global"}


async def seed_organization(session: AsyncSession) -> Organization:
    org = (await session.execute(select(Organization).limit(1))).scalar_one_or_none()
    if org is None:
        org = Organization(name="Local Lab", slug="local-lab")
        session.add(org)
        await session.flush()
    return org


async def _ensure_user(
    session: AsyncSession,
    roles: dict[str, Role],
    *,
    email: str,
    password: str,
    display_name: str,
    role: RoleName,
) -> User:
    user = (await session.execute(select(User).where(User.email == email))).scalar_one_or_none()
    if user is not None:
        return user
    user = User(
        email=email,
        password_hash=hash_password(password),
        display_name=display_name,
        is_active=True,
    )
    session.add(user)
    await session.flush()
    session.add(UserRole(user_id=user.id, role_id=roles[str(role)].id))
    await session.flush()
    # Seed users created in this run: only these (and the seed accounts when the
    # project is first set up) are made members of the demo project.
    session.info.setdefault(_CREATED_SEED_USERS, set()).add(user.id)
    log.info("seed.user_created", email=email, role=str(role))
    return user


async def seed_users(session: AsyncSession, roles: dict[str, Role]) -> User:
    admin = await _ensure_user(
        session,
        roles,
        email=settings.seed_admin_email.lower(),
        password=settings.seed_admin_password.get_secret_value(),
        display_name="Administrator",
        role=RoleName.ADMIN,
    )
    # The demo accounts' password is written in the repo: only if explicitly requested
    # (local development). They used to be created unconditionally on every start.
    if settings.seed_demo_users:
        for email, password, name, role in DEMO_USERS:
            await _ensure_user(
                session, roles, email=email, password=password, display_name=name, role=role
            )
    return admin


async def seed_project(session: AsyncSession, org: Organization, admin: User) -> Project:
    slug = slugify(DEMO_PROJECT_NAME)
    project = (
        await session.execute(
            select(Project)
            .where(Project.org_id == org.id, Project.slug.in_((slug, LEGACY_DEMO_PROJECT_SLUG)))
            .limit(1)
        )
    ).scalar_one_or_none()
    created = project is None
    if project is None:
        project = Project(
            org_id=org.id,
            name=DEMO_PROJECT_NAME,
            slug=slug,
            description="Sample project: small-scale classification and QLoRA SFT experiments.",
            domain=str(ProjectDomain.CYBERSECURITY),
            created_by_id=admin.id,
        )
        session.add(project)
        await session.flush()

    # Make ONLY the seed accounts members of the demo project. On every start (RUN_SEED)
    # ALL users existing at that moment used to be made members: real accounts created
    # by the admin silently saw the demo project's data, and someone removed from the
    # project was added back. If the project already exists, membership is not
    # touched; only a seed account newly created in this run is added.
    seed_emails = {settings.seed_admin_email.lower(), *(email for email, *_ in DEMO_USERS)}
    if created:
        users = list(
            (await session.execute(select(User).where(User.email.in_(seed_emails)))).scalars()
        )
    else:
        new_ids = session.info.get(_CREATED_SEED_USERS, set())
        users = (
            list((await session.execute(select(User).where(User.id.in_(new_ids)))).scalars())
            if new_ids
            else []
        )
    for user in users:
        existing_member = (
            await session.execute(
                select(ProjectMember).where(
                    ProjectMember.project_id == project.id,
                    ProjectMember.user_id == user.id,
                )
            )
        ).scalar_one_or_none()
        if existing_member is None:
            session.add(
                ProjectMember(
                    project_id=project.id,
                    user_id=user.id,
                    role=await _seed_project_role(session, user, admin),
                )
            )
    await session.flush()
    return project


async def _seed_project_role(session: AsyncSession, user: User, admin: User) -> str:
    """Role in the demo project: admin is owner, read-only account viewer, others contributor."""
    if user.id == admin.id:
        return "owner"
    names = set(
        (
            await session.execute(
                select(Role.name)
                .join(UserRole, UserRole.role_id == Role.id)
                .where(UserRole.user_id == user.id)
            )
        ).scalars()
    )
    if names <= {str(RoleName.VIEWER)}:
        return "viewer"
    return "contributor"


async def seed_compute(session: AsyncSession) -> None:
    for kind, name in (
        (ComputeProviderKind.LOCAL_DOCKER, "Local Docker (NVIDIA runtime)"),
        (ComputeProviderKind.MOCK, "Mock provider (demo without a GPU)"),
    ):
        provider = (
            await session.execute(
                select(ComputeProviderRecord).where(ComputeProviderRecord.kind == str(kind))
            )
        ).scalar_one_or_none()
        if provider is None:
            provider = ComputeProviderRecord(
                kind=str(kind),
                name=name,
                is_active=str(kind) == settings.compute_provider,
                config_json={},
            )
            session.add(provider)
            await session.flush()

        hostname = f"{kind}-node-0"
        node = (
            await session.execute(select(ComputeNode).where(ComputeNode.hostname == hostname))
        ).scalar_one_or_none()
        if node is None:
            session.add(
                ComputeNode(
                    provider_id=provider.id,
                    hostname=hostname,
                    gpu_model=(
                        settings.gpu_name
                        if kind == ComputeProviderKind.LOCAL_DOCKER
                        else "Mock GPU (8 GB)"
                    ),
                    vram_total_mb=settings.gpu_vram_total_mb,
                    status="offline",
                )
            )
    await session.flush()


async def seed_secret_references(session: AsyncSession) -> None:
    """Creates the secret references.

    Operational secrets (`env`) are read only from environment variables; the only
    thing stored here is the variable's name. The Hugging Face token, however, is a
    user secret: it is entered in the UI and stored encrypted (`managed`). The seed
    only creates an EMPTY record; the token itself never enters the repo.
    """
    references = [
        (
            "hf_token",
            "managed",
            "HF_TOKEN",
            "Hugging Face download token. It is entered under Settings > Credentials; "
            "it never ships in the repo or in the .env file.",
        ),
        ("minio_root_password", "env", "MINIO_ROOT_PASSWORD", "MinIO root password"),
        ("postgres_password", "env", "POSTGRES_PASSWORD", "PostgreSQL password"),
        ("app_secret_key", "env", "SECRET_KEY", "JWT signing key"),
    ]
    for name, provider, env_var, description in references:
        existing = (
            await session.execute(select(SecretReference).where(SecretReference.name == name))
        ).scalar_one_or_none()
        if existing is None:
            session.add(
                SecretReference(
                    name=name, provider=provider, env_var=env_var, description=description
                )
            )
        else:
            # The description may be updated; the encrypted value is NOT TOUCHED.
            existing.description = description
    await session.flush()


async def seed_all(*, with_demo_data: bool = True) -> None:
    """Runs all seed steps (idempotent)."""
    async with session_scope() as session:
        roles = await seed_roles(session)
        org = await seed_organization(session)
        admin = await seed_users(session, roles)
        project = await seed_project(session, org, admin)
        await seed_compute(session)
        await seed_secret_references(session)

        from app.seed.models_catalog import seed_base_models
        from app.seed.templates import seed_templates

        await seed_base_models(session)
        await seed_templates(session)

        if with_demo_data:
            from app.seed.demo import seed_demo_data

            await seed_demo_data(session, project=project, admin=admin)

    log.info("seed.completed")
