"""Proje is mantigi."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ConflictError, NotFoundError
from app.db.base import utcnow
from app.models.dataset import Dataset
from app.models.enums import JobStatus
from app.models.identity import Organization, Project
from app.models.model import FineTunedModel
from app.models.training import TrainingJob
from app.schemas.project import ProjectCreate, ProjectStats, ProjectUpdate

_SLUG_CLEAN = re.compile(r"[^a-z0-9]+")
_TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def slugify(value: str) -> str:
    base = _SLUG_CLEAN.sub("-", value.translate(_TR_MAP).lower()).strip("-")
    return base or "proje"


async def get_default_org(session: AsyncSession) -> Organization:
    org = (await session.execute(select(Organization).limit(1))).scalar_one_or_none()
    if org is None:
        raise NotFoundError(
            "Organizasyon bulunamadi. Once seed betigini calistirin.",
            code="org_missing",
        )
    return org


async def create_project(
    session: AsyncSession, payload: ProjectCreate, *, user_id: uuid.UUID
) -> Project:
    org = await get_default_org(session)
    slug = payload.slug or slugify(payload.name)

    existing = (
        await session.execute(select(Project).where(Project.org_id == org.id, Project.slug == slug))
    ).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(
            f"'{slug}' slug'i bu organizasyonda zaten kullaniliyor.",
            code="project_slug_taken",
            detail={"slug": slug},
        )

    project = Project(
        org_id=org.id,
        name=payload.name,
        slug=slug,
        description=payload.description,
        domain=str(payload.domain),
        created_by_id=user_id,
    )
    session.add(project)
    await session.flush()
    # Olusturan projenin sahibidir (RBAC; app/core/permissions.py).
    from app.core.permissions import CREATOR_PROJECT_ROLE
    from app.models.identity import ProjectMember

    session.add(ProjectMember(project_id=project.id, user_id=user_id, role=CREATOR_PROJECT_ROLE))
    await session.flush()
    return project


async def update_project(
    session: AsyncSession, project: Project, payload: ProjectUpdate
) -> Project:
    if payload.name is not None:
        project.name = payload.name
    if payload.description is not None:
        project.description = payload.description
    if payload.domain is not None:
        project.domain = str(payload.domain)
    await session.flush()
    return project


async def archive_project(session: AsyncSession, project: Project) -> Project:
    project.archived_at = utcnow()
    await session.flush()
    return project


async def list_projects(
    session: AsyncSession,
    *,
    limit: int,
    offset: int,
    include_archived: bool = False,
    search: str | None = None,
    project_ids: Sequence[uuid.UUID] | None = None,
) -> tuple[list[Project], int]:
    """`project_ids`: gorulebilir projeler (None = hepsi, yalnizca yonetici)."""
    stmt = select(Project)
    count_stmt = select(func.count(Project.id))
    if project_ids is not None:
        stmt = stmt.where(Project.id.in_(list(project_ids)))
        count_stmt = count_stmt.where(Project.id.in_(list(project_ids)))
    if not include_archived:
        stmt = stmt.where(Project.archived_at.is_(None))
        count_stmt = count_stmt.where(Project.archived_at.is_(None))
    if search:
        pattern = f"%{search.lower()}%"
        stmt = stmt.where(func.lower(Project.name).like(pattern))
        count_stmt = count_stmt.where(func.lower(Project.name).like(pattern))

    total = (await session.execute(count_stmt)).scalar_one()
    rows = (
        await session.execute(stmt.order_by(Project.created_at.desc()).limit(limit).offset(offset))
    ).scalars()
    return list(rows), int(total)


async def project_stats(session: AsyncSession, project_id: uuid.UUID) -> ProjectStats:
    dataset_count = (
        await session.execute(
            select(func.count(Dataset.id)).where(
                Dataset.project_id == project_id, Dataset.archived_at.is_(None)
            )
        )
    ).scalar_one()
    model_count = (
        await session.execute(
            select(func.count(FineTunedModel.id)).where(
                FineTunedModel.project_id == project_id,
                FineTunedModel.archived_at.is_(None),
            )
        )
    ).scalar_one()
    run_count = (
        await session.execute(
            select(func.count(TrainingJob.id)).where(TrainingJob.project_id == project_id)
        )
    ).scalar_one()
    active_count = (
        await session.execute(
            select(func.count(TrainingJob.id)).where(
                TrainingJob.project_id == project_id,
                TrainingJob.status.in_([JobStatus.QUEUED, JobStatus.PREPARING, JobStatus.RUNNING]),
            )
        )
    ).scalar_one()
    return ProjectStats(
        dataset_count=int(dataset_count),
        model_count=int(model_count),
        run_count=int(run_count),
        active_run_count=int(active_count),
    )
