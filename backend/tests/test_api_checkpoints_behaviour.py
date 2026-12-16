"""Checkpoint silme ve koruma uclarinin davranisi.

Silme yalnizca o checkpoint'in nesnelerini kaldirmali: kayittaki onek
`runs/<id>/checkpoints/step-10` bicimindedir ve sondaki `/` olmadan nesne
deposunda `step-100/...` nesnelerini de kapsar. Koruma, saklama politikasinin
checkpoint'i silmesini engeller; kaldirilinca politika onu yeniden silebilir.
Silme `training:delete` ister (bakimci, sahip); katkici 403 alir.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import login, requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]

PASSWORD = "checkpoint-parola-12345"


async def _checkpoint(
    run_id: str,
    step: int,
    *,
    metric: float | None = None,
    protected: bool = False,
) -> str:
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint

    async with session_scope() as session:
        checkpoint = Checkpoint(
            run_id=uuid.UUID(run_id),
            step=step,
            s3_prefix=f"runs/{run_id}/checkpoints/step-{step}",
            size_bytes=2048,
            metric_key="eval/f1_macro" if metric is not None else None,
            metric_value=metric,
            is_protected=protected,
        )
        session.add(checkpoint)
        await session.flush()
        return str(checkpoint.id)


async def _put_weights(run_id: str, step: int) -> list[str]:
    """Checkpoint dizinine gercek nesneler yazar (egitim konteynerinin yukledigi gibi)."""
    from app.core.config import settings
    from app.services import storage

    keys = [
        f"runs/{run_id}/checkpoints/step-{step}/adapter_model.safetensors",
        f"runs/{run_id}/checkpoints/step-{step}/adapter_config.json",
    ]
    for key in keys:
        await storage.put_bytes(settings.s3_bucket_artifacts, key, f"agirlik {key}".encode())
    return keys


async def _objects(run_id: str, step: int) -> list[str]:
    from app.core.config import settings
    from app.services import storage

    prefix = f"runs/{run_id}/checkpoints/step-{step}/"
    return sorted(
        item["key"] for item in await storage.list_objects(settings.s3_bucket_artifacts, prefix)
    )


async def _delete(
    client: Any, checkpoint_id: str, confirm: str, headers: dict[str, str], **params: Any
) -> Any:
    return await client.post(
        f"/api/v1/checkpoints/{checkpoint_id}/delete",
        params=params,
        json={"confirm_name": confirm, "reason": "disk alani"},
        headers=headers,
    )


async def _listed(client: Any, run_id: str, headers: dict[str, str], **params: Any) -> list[Any]:
    response = await client.get(
        f"/api/v1/runs/{run_id}/checkpoints", params=params, headers=headers
    )
    assert response.status_code == 200, response.text
    return list(response.json())


# --- POST /checkpoints/{id}/delete ------------------------------------------------


async def test_deleting_a_checkpoint_removes_only_its_own_objects(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """step-10 silinince step-100'un (en iyi, v1'in agirligi) nesneleri yerinde kalir."""
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    run_id = run["run_id"]
    best_keys = await _put_weights(run_id, 100)
    plain = await _checkpoint(run_id, 10)
    plain_keys = await _put_weights(run_id, 10)
    assert await _objects(run_id, 10) == sorted(plain_keys)

    deleted = await _delete(client, plain, "step-10", admin_headers)
    assert deleted.status_code == 200, deleted.text

    assert await _objects(run_id, 10) == []
    assert await _objects(run_id, 100) == sorted(best_keys)
    listed = await _listed(client, run_id, admin_headers)
    assert [item["step"] for item in listed] == [100]
    with_deleted = await _listed(client, run_id, admin_headers, include_deleted=True)
    gone = next(item for item in with_deleted if item["id"] == plain)
    assert gone["deleted_at"] is not None

    from app.db.session import session_scope
    from app.models.outputs import Checkpoint

    async with session_scope() as session:
        row = await session.get(Checkpoint, uuid.UUID(plain))
        assert row is not None
        assert row.deleted_reason == "manual"

    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "checkpoint.delete", "object_id": plain},
            headers=admin_headers,
        )
    ).json()
    assert audit["total"] == 1
    entry = audit["items"][0]
    assert entry["detail"]["step"] == 10
    assert entry["detail"]["reason"] == "disk alani"
    assert entry["detail"]["best"] is False


async def test_refused_deletions_leave_the_objects_in_place(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    run_id = run["run_id"]
    protected = await _checkpoint(run_id, 30, protected=True)
    protected_keys = await _put_weights(run_id, 30)
    plain = await _checkpoint(run_id, 40)
    plain_keys = await _put_weights(run_id, 40)

    mismatch = await _delete(client, plain, "step-4", admin_headers)
    assert mismatch.status_code == 422
    assert mismatch.json()["detail"]["expected"] == "step-40"
    refused = await _delete(client, protected, "step-30", admin_headers)
    assert refused.status_code == 409
    assert refused.json()["code"] == "checkpoint_protected"
    missing = await _delete(client, str(uuid.uuid4()), "step-1", admin_headers)
    assert missing.status_code == 404

    assert await _objects(run_id, 40) == sorted(plain_keys)
    assert await _objects(run_id, 30) == sorted(protected_keys)
    assert {item["step"] for item in await _listed(client, run_id, admin_headers)} == {
        30,
        40,
        100,
    }


async def _user(client: Any, admin: dict[str, str]) -> tuple[str, dict[str, str]]:
    email = f"ckpt-{uuid.uuid4().hex[:8]}@ofis.lab"
    created = await client.post(
        "/api/v1/users",
        json={"email": email, "password": PASSWORD, "display_name": email, "roles": ["researcher"]},
        headers=admin,
    )
    assert created.status_code == 201, created.text
    return email, await login(client, email, PASSWORD)


async def test_a_contributor_may_not_delete_but_a_maintainer_and_the_owner_may(
    client: Any, admin_headers: dict[str, str]
) -> None:
    _, owner = await _user(client, admin_headers)
    contributor_email, contributor = await _user(client, admin_headers)
    maintainer_email, maintainer = await _user(client, admin_headers)
    project = await client.post(
        "/api/v1/projects",
        json={"name": f"ckpt-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=owner,
    )
    assert project.status_code == 201, project.text
    project_id = project.json()["id"]
    for email, role in ((contributor_email, "contributor"), (maintainer_email, "maintainer")):
        added = await client.post(
            f"/api/v1/projects/{project_id}/members",
            json={"email": email, "role": role},
            headers=owner,
        )
        assert added.status_code == 201, added.text

    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.8})
    run_id = run["run_id"]
    first = await _checkpoint(run_id, 20)
    second = await _checkpoint(run_id, 60)
    keys = await _put_weights(run_id, 20)

    denied = await _delete(client, first, "step-20", contributor)
    assert denied.status_code == 403
    assert denied.json()["code"] == "permission_denied"
    assert denied.json()["detail"]["permission"] == "training:delete"
    assert await _objects(run_id, 20) == sorted(keys)
    # Katkici kosuyu ve checkpoint'i gorur; yalnizca silemez.
    assert first in {item["id"] for item in await _listed(client, run_id, contributor)}

    assert (await _delete(client, first, "step-20", maintainer)).status_code == 200
    assert await _objects(run_id, 20) == []
    assert (await _delete(client, second, "step-60", owner)).status_code == 200
    remaining = {item["id"] for item in await _listed(client, run_id, owner)}
    assert remaining == {run["checkpoint_id"]}


# --- POST /checkpoints/{id}/protect ----------------------------------------------


async def _apply_retention(run_id: str) -> dict[str, Any]:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun
    from app.services import retention

    async with session_scope() as session:
        run = await session.get(TrainingRun, uuid.UUID(run_id))
        assert run is not None
        job = await session.get(TrainingJob, run.job_id)
        assert job is not None
        return await retention.apply_retention(session, run, job)


async def test_a_protected_checkpoint_survives_retention_until_protection_is_lifted(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun

    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    run_id = run["run_id"]
    async with session_scope() as session:
        row = await session.get(TrainingRun, uuid.UUID(run_id))
        assert row is not None
        job = await session.get(TrainingJob, row.job_id)
        assert job is not None
        job.config_json = {**job.config_json, "retention": {"keep_best_n": 1, "keep_last_n": 1}}
    # step-100 en iyi (0.8), step-200 en son; 20 ve 40 politika disinda.
    kept = await _checkpoint(run_id, 20, metric=0.5)
    dropped = await _checkpoint(run_id, 40, metric=0.6)
    latest = await _checkpoint(run_id, 200, metric=0.7)
    for step in (20, 40, 100, 200):
        await _put_weights(run_id, step)

    # Koruma `training:run` ister: katkici koruyabilir, izleyici koruyamaz.
    viewer = await client.post(f"/api/v1/checkpoints/{kept}/protect", headers=viewer_headers)
    assert viewer.status_code == 403
    protected = await client.post(f"/api/v1/checkpoints/{kept}/protect", headers=researcher_headers)
    assert protected.status_code == 200, protected.text
    assert protected.json()["id"] == kept
    assert protected.json()["is_protected"] is True

    summary = await _apply_retention(run_id)
    assert summary["deleted"] == 1
    alive = {item["id"] for item in await _listed(client, run_id, researcher_headers)}
    assert alive == {kept, latest, run["checkpoint_id"]}
    assert dropped not in alive
    assert await _objects(run_id, 40) == []
    # step-20 silinmedi; step-200 de (eskiden `step-20` oneki onu da kapsiyordu).
    assert len(await _objects(run_id, 20)) == 2
    assert len(await _objects(run_id, 200)) == 2
    # Korunan checkpoint elle de silinemez (yonetici bile).
    refused = await _delete(client, kept, "step-20", admin_headers)
    assert refused.status_code == 409
    assert refused.json()["code"] == "checkpoint_protected"

    lifted = await client.post(
        f"/api/v1/checkpoints/{kept}/protect",
        params={"protect": "false"},
        headers=researcher_headers,
    )
    assert lifted.status_code == 200, lifted.text
    assert lifted.json()["is_protected"] is False
    summary = await _apply_retention(run_id)
    assert summary["deleted"] == 1
    alive = {item["id"] for item in await _listed(client, run_id, researcher_headers)}
    assert alive == {latest, run["checkpoint_id"]}
    assert await _objects(run_id, 20) == []
    assert len(await _objects(run_id, 200)) == 2
    assert len(await _objects(run_id, 100)) == 2


async def test_protecting_needs_access_to_the_checkpoints_project(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project = await client.post(
        "/api/v1/projects",
        json={"name": f"ckpt-yabanci-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=admin_headers,
    )
    run = await _make_real_run(uuid.UUID(project.json()["id"]), {"eval/f1_macro": 0.8})
    plain = await _checkpoint(run["run_id"], 10)

    outsider = await client.post(f"/api/v1/checkpoints/{plain}/protect", headers=researcher_headers)
    assert outsider.status_code == 403
    missing = await client.post(
        f"/api/v1/checkpoints/{uuid.uuid4()}/protect", headers=researcher_headers
    )
    assert missing.status_code == 404

    from app.db.session import session_scope
    from app.models.outputs import Checkpoint

    async with session_scope() as session:
        row = await session.get(Checkpoint, uuid.UUID(plain))
        assert row is not None
        assert row.is_protected is False


async def test_garbage_collection_of_a_deleted_checkpoint_spares_its_live_sibling(
    seeded: dict[str, Any],
) -> None:
    """Cop toplama silinmis step-1'in kalintisini temizlerken step-10'a dokunmaz."""
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint
    from app.services import retention

    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    run_id = run["run_id"]
    stale = await _checkpoint(run_id, 1)
    await _checkpoint(run_id, 10)
    await _put_weights(run_id, 1)
    live_keys = await _put_weights(run_id, 10)
    async with session_scope() as session:
        row = await session.get(Checkpoint, uuid.UUID(stale))
        assert row is not None
        row.deleted_at = utcnow()
        row.deleted_reason = "manual"

    async with session_scope() as session:
        result = await retention.collect_orphan_artifacts(session)
    assert result["objects_removed"] >= 2
    assert await _objects(run_id, 1) == []
    assert await _objects(run_id, 10) == sorted(live_keys)
