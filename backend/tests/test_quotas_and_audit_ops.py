"""Project quota, audit log export and retention cleanup."""

from __future__ import annotations

import csv
import io
import json
import uuid
from datetime import timedelta
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_training import _create_job, _ready_dataset

pytestmark = [pytest.mark.integration, requires_docker]


async def _governance(
    client: Any, admin_headers: dict[str, str], project_id: str, **fields: Any
) -> None:
    response = await client.put(
        f"/api/v1/projects/{project_id}/governance",
        json={"require_two_person": False, **fields},
        headers=admin_headers,
    )
    assert response.status_code == 200, response.text


async def test_an_exhausted_gpu_quota_refuses_new_jobs_and_says_why(
    client: Any,
    researcher_headers: dict[str, str],
    admin_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    await _governance(client, admin_headers, project_id, quota_gpu_hours_month=0)
    try:
        response = await client.post(
            "/api/v1/training/jobs",
            json={
                "project_id": project_id,
                "name": f"kota-{uuid.uuid4().hex[:6]}",
                "template_key": "llm-sft-lora",
                "config": {"max_seq_length": 512, "num_epochs": 1},
                "dataset_version_id": version_id,
                "base_model_id": str(seeded["base_model_id"]),
                "tokenization_preview_fingerprint": "onaylandi",
            },
            headers=researcher_headers,
        )
        assert response.status_code == 409, response.text
        body = response.json()
        assert body["code"] == "quota_exceeded"
        assert body["detail"]["exceeded"] == ["gpu_hours_month"]
        assert "GPU hours" in body["message"]

        report = (
            await client.get(f"/api/v1/projects/{project_id}/quota", headers=researcher_headers)
        ).json()
        assert report["limits"]["gpu_hours_month"] == 0
        assert report["exceeded"] == ["gpu_hours_month"]
    finally:
        await _governance(client, admin_headers, project_id)

    # With the quota removed the same job can be created: the block was the quota, nothing else.
    await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )


async def test_the_quota_report_without_limits_exceeds_nothing(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    report = (
        await client.get(
            f"/api/v1/projects/{seeded['project_id']}/quota", headers=researcher_headers
        )
    ).json()
    assert report["limits"] == {"gpu_hours_month": None, "storage_gb": None}
    assert report["exceeded"] == []
    assert report["gpu_hours"] >= 0


async def test_only_an_admin_changes_governance(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The person bound by the quota cannot remove it."""
    response = await client.put(
        f"/api/v1/projects/{seeded['project_id']}/governance",
        json={"require_two_person": False, "quota_gpu_hours_month": None},
        headers=researcher_headers,
    )
    assert response.status_code == 403


async def test_the_audit_export_streams_every_matching_record_and_is_itself_audited(
    client: Any, admin_headers: dict[str, str]
) -> None:
    response = await client.get(
        "/api/v1/audit-logs/export",
        params={"format": "jsonl", "action": "auth.login"},
        headers=admin_headers,
    )
    assert response.status_code == 200
    rows = [json.loads(line) for line in response.text.splitlines() if line]
    assert rows, "sign-in records were not exported"
    assert {row["action"] for row in rows} == {"auth.login"}
    # Oldest to newest: a tool reading the archive must be able to assume the order.
    stamps = [row["ts"] for row in rows]
    assert stamps == sorted(stamps)

    listed = (
        await client.get(
            "/api/v1/audit-logs", params={"action": "audit.export"}, headers=admin_headers
        )
    ).json()
    assert listed["total"] >= 1


async def test_the_csv_export_has_a_header_and_parses(
    client: Any, admin_headers: dict[str, str]
) -> None:
    response = await client.get(
        "/api/v1/audit-logs/export", params={"format": "csv"}, headers=admin_headers
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    reader = list(csv.DictReader(io.StringIO(response.text)))
    assert reader
    assert {"ts", "action", "actor_email", "result"} <= set(reader[0])


async def test_the_audit_export_is_admin_only(
    client: Any, researcher_headers: dict[str, str]
) -> None:
    response = await client.get("/api/v1/audit-logs/export", headers=researcher_headers)
    assert response.status_code == 403


async def _old_entry(days: int) -> uuid.UUID:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.identity import AuditLog

    async with session_scope() as session:
        entry = AuditLog(
            ts=utcnow() - timedelta(days=days),
            action="auth.login",
            result="success",
            detail_json={"test": "saklama"},
        )
        session.add(entry)
        await session.flush()
        return entry.id


async def _exists(entry_id: uuid.UUID) -> bool:
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from sqlalchemy import select

    async with session_scope() as session:
        return (
            await session.execute(select(AuditLog.id).where(AuditLog.id == entry_id))
        ).scalar_one_or_none() is not None


async def test_retention_is_off_by_default_and_deletes_nothing() -> None:
    """An upgrade must not delete an existing install's evidence on its own."""
    from app.core.config import Settings
    from app.services import audit

    assert Settings.model_fields["audit_retention_days"].default == 0
    old = await _old_entry(4000)
    result = await audit.purge_expired()
    assert result["deleted"] == 0
    assert await _exists(old)


async def test_retention_deletes_only_expired_records_and_records_the_purge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from app.services import audit
    from sqlalchemy import select

    old = await _old_entry(400)
    recent = await _old_entry(10)
    monkeypatch.setattr(settings, "audit_retention_days", 365)

    result = await audit.purge_expired()

    assert result["deleted"] >= 1
    assert not await _exists(old)
    assert await _exists(recent)
    async with session_scope() as session:
        purge = (
            (
                await session.execute(
                    select(AuditLog)
                    .where(AuditLog.action == "audit.retention_purge")
                    .order_by(AuditLog.ts.desc())
                )
            )
            .scalars()
            .first()
        )
    # Missing records must be distinguishable from deleted ones.
    assert purge is not None
    assert purge.detail_json["deleted"] == result["deleted"]
    assert purge.detail_json["retention_days"] == 365


def test_the_purge_runs_on_the_cpu_worker_schedule() -> None:
    from app.workers.cpu_worker import WorkerSettings
    from app.workers.tasks import purge_audit_logs

    # Tasks are wrapped for tracing; arq registers by NAME.
    assert purge_audit_logs.__name__ in {f.__name__ for f in WorkerSettings.functions}
    scheduled = {job.coroutine for job in WorkerSettings.cron_jobs}
    assert purge_audit_logs in scheduled
