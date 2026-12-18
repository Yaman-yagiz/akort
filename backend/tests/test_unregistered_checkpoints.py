"""Finding checkpoint objects whose record was never created, and their approved cleanup.

The training process first uploads a checkpoint to the object store, then
registers it with an event. If the event does not arrive the objects have no
row in the database, and the old GC (which only looked at deleted checkpoints
that have a row) never deletes them. On the live stack a single orphaned run
left 2.5 GB behind.

Rules: a dry run (scan) deletes nothing; deletion covers only prefixes that
were approved and are STILL candidates at deletion time; registered (even if
deleted), running-job and freshly written objects are not touched.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _run(project_id: uuid.UUID, status: str) -> uuid.UUID:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    async with session_scope() as session:
        job = TrainingJob(
            project_id=project_id,
            name=f"kayitsiz-{uuid.uuid4().hex[:6]}",
            template_key="text-classification",
            template_version="1",
            config_json={},
            status=status,
            stage="training",
            provider_kind="local-process",
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        return run.id


async def _put(prefix: str, names: tuple[str, ...] = ("model.safetensors", "config.json")) -> None:
    from app.core.config import settings
    from app.services import storage

    for name in names:
        await storage.put_bytes(settings.s3_bucket_artifacts, f"{prefix}/{name}", b"x" * 64)


async def _register(run_id: uuid.UUID, prefix: str, *, deleted: bool) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint

    async with session_scope() as session:
        session.add(
            Checkpoint(
                run_id=run_id,
                step=int(prefix.rsplit("-", 1)[1]),
                s3_prefix=prefix,
                size_bytes=128,
                deleted_at=utcnow() if deleted else None,
            )
        )


async def _scenario(project_id: uuid.UUID) -> dict[str, str]:
    orphaned = await _run(project_id, "orphaned")
    running = await _run(project_id, "running")
    lost = f"runs/{orphaned}/checkpoints/step-8"
    registered = f"runs/{orphaned}/checkpoints/step-24"
    soft_deleted = f"runs/{orphaned}/checkpoints/step-30"
    active = f"runs/{running}/checkpoints/step-4"
    for prefix in (lost, registered, soft_deleted, active):
        await _put(prefix)
    await _register(orphaned, registered, deleted=False)
    await _register(orphaned, soft_deleted, deleted=True)
    return {"lost": lost, "registered": registered, "soft_deleted": soft_deleted, "active": active}


async def _exists(prefix: str) -> bool:
    from app.core.config import settings
    from app.services import storage

    return bool(await storage.list_objects(settings.s3_bucket_artifacts, f"{prefix}/"))


async def test_scan_finds_only_unregistered_objects_of_finished_runs(
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.services import retention

    paths = await _scenario(seeded["project_id"])
    async with session_scope() as session:
        found = {
            item.prefix: item
            for item in await retention.scan_unregistered_checkpoints(session, grace=timedelta(0))
        }
        fresh = await retention.scan_unregistered_checkpoints(session)

    assert paths["lost"] in found
    assert found[paths["lost"]].objects == 2
    assert found[paths["lost"]].size_bytes == 128
    # Registered (even if deleted) and running-job objects are not candidates.
    for key in ("registered", "soft_deleted", "active"):
        assert paths[key] not in found, key
    # Default wait: freshly written objects are not touched (the record may be on its way).
    assert paths["lost"] not in {item.prefix for item in fresh}
    # A dry run deletes nothing.
    assert await _exists(paths["lost"])


async def test_purge_deletes_only_confirmed_and_still_unregistered_prefixes(
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.services import retention

    paths = await _scenario(seeded["project_id"])
    async with session_scope() as session:
        result = await retention.purge_unregistered_checkpoints(
            session, [paths["lost"], paths["registered"], paths["active"]], grace=timedelta(0)
        )

    assert [item["prefix"] for item in result["removed"]] == [paths["lost"]]
    assert set(result["skipped"]) == {paths["registered"], paths["active"]}
    assert result["objects_removed"] == 2
    assert not await _exists(paths["lost"])
    for key in ("registered", "soft_deleted", "active"):
        assert await _exists(paths[key]), key


async def test_admin_endpoints_scan_then_purge_with_audit(
    client: Any,
    seeded: dict[str, Any],
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import retention

    monkeypatch.setattr(retention, "UNREGISTERED_GRACE", timedelta(0))
    paths = await _scenario(seeded["project_id"])
    path = "/api/v1/infrastructure/storage/unregistered-checkpoints"

    assert (await client.get(path, headers=researcher_headers)).status_code == 403
    scan = await client.get(path, headers=admin_headers)
    assert scan.status_code == 200, scan.text
    listed = {item["prefix"] for item in scan.json()["items"]}
    assert paths["lost"] in listed and paths["registered"] not in listed
    assert await _exists(paths["lost"])

    denied = await client.post(
        f"{path}/purge", json={"prefixes": [paths["lost"]]}, headers=researcher_headers
    )
    assert denied.status_code == 403
    purged = await client.post(
        f"{path}/purge",
        json={"prefixes": [paths["lost"], paths["registered"]], "reason": "test"},
        headers=admin_headers,
    )
    assert purged.status_code == 200, purged.text
    body = purged.json()
    assert [item["prefix"] for item in body["removed"]] == [paths["lost"]]
    assert body["skipped"] == [paths["registered"]]
    assert "disk" in body
    assert not await _exists(paths["lost"])
    assert await _exists(paths["registered"])

    audit = await client.get(
        "/api/v1/audit-logs",
        params={"action": "storage.purge_unregistered"},
        headers=admin_headers,
    )
    assert audit.status_code == 200
    assert any(
        paths["lost"] in (entry.get("detail") or {}).get("removed", [])
        for entry in audit.json()["items"]
    )
