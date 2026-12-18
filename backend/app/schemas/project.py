"""Project schemas."""

from __future__ import annotations

import re
import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.models.enums import ProjectDomain
from app.schemas.common import ORMModel

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    slug: str | None = Field(default=None, max_length=80)
    description: str | None = Field(default=None, max_length=4000)
    domain: ProjectDomain = ProjectDomain.GENERAL

    @field_validator("slug")
    @classmethod
    def _check_slug(cls, v: str | None) -> str | None:
        if v is not None and not _SLUG_RE.match(v):
            raise ValueError("A slug can contain only lowercase letters, digits and hyphens.")
        return v


class ProjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    domain: ProjectDomain | None = None


class ProjectOut(ORMModel):
    id: uuid.UUID
    org_id: uuid.UUID
    name: str
    slug: str
    description: str | None = None
    domain: str
    # Membership is changed by an admin or the project owner; the UI shows the
    # button accordingly.
    created_by_id: uuid.UUID | None = None
    require_two_person: bool = False
    quota_gpu_hours_month: float | None = None
    quota_storage_gb: float | None = None
    # An archived project drops out of the default list; when listed with
    # `include_archived`, the UI marks it as "archived".
    archived_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class ProjectGovernance(BaseModel):
    """Only an admin changes this: the person a rule binds cannot turn it off."""

    require_two_person: bool
    quota_gpu_hours_month: float | None = Field(default=None, ge=0, le=100_000)
    quota_storage_gb: float | None = Field(default=None, ge=0, le=1_000_000)


class ProjectStats(BaseModel):
    dataset_count: int = 0
    model_count: int = 0
    run_count: int = 0
    active_run_count: int = 0


class ProjectDetail(ProjectOut):
    stats: ProjectStats = Field(default_factory=ProjectStats)
