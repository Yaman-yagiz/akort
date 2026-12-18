"""Seed makes only the seed accounts members of the demo project.

Previously on every startup (`RUN_SEED`) ALL users existing at that moment were
added to the demo project as researchers: a real account created by an admin
silently saw the demo project's data, and someone removed from the project came
back on the next startup.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _members(project_id: uuid.UUID) -> set[str]:
    from app.db.session import session_scope
    from app.models.identity import ProjectMember, User
    from sqlalchemy import select

    async with session_scope() as session:
        rows = await session.execute(
            select(User.email)
            .join(ProjectMember, ProjectMember.user_id == User.id)
            .where(ProjectMember.project_id == project_id)
        )
        return set(rows.scalars())


async def _reseed() -> None:
    from app.db.session import session_scope
    from app.seed.core import seed_organization, seed_project, seed_roles, seed_users

    async with session_scope() as session:
        roles = await seed_roles(session)
        org = await seed_organization(session)
        admin = await seed_users(session, roles)
        await seed_project(session, org, admin)


async def test_reseeding_leaves_real_accounts_and_removals_alone(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.identity import ProjectMember, User
    from sqlalchemy import delete, select

    project_id = seeded["project_id"]
    email = f"gercek-{uuid.uuid4().hex[:6]}@example.com"
    created = await client.post(
        "/api/v1/users",
        json={
            "email": email,
            "password": "gercek-parola-123",
            "display_name": "Gercek Kisi",
            "roles": ["researcher"],
        },
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    before = await _members(project_id)
    assert "researcher@example.com" in before

    # The admin removed the seed researcher from the demo project.
    async with session_scope() as session:
        researcher_id = (
            await session.execute(select(User.id).where(User.email == "researcher@example.com"))
        ).scalar_one()
        await session.execute(
            delete(ProjectMember).where(
                ProjectMember.project_id == project_id, ProjectMember.user_id == researcher_id
            )
        )

    await _reseed()

    after = await _members(project_id)
    assert email not in after  # a real account is not added to the demo project
    assert "researcher@example.com" not in after  # a removed member does not come back

    # Restore the membership for the rest of the test.
    async with session_scope() as session:
        session.add(ProjectMember(project_id=project_id, user_id=researcher_id, role="researcher"))
