"""Behaviour of the model version endpoints: archiving, declarations and the file browser.

Archiving needs name confirmation and depends on the `model:delete` permission; an
archived version is not deleted from history, it is separated by the status filter.
A version restored from the archive to draft is live again: its weights (checkpoint)
must not be deleted. The file browser lists only the version's OWN objects.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _confirm_name(version_id: str) -> str:
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion

    async with session_scope() as session:
        version = await session.get(ModelVersion, uuid.UUID(version_id))
        assert version is not None
        model = await session.get(FineTunedModel, version.fine_tuned_model_id)
        assert model is not None
        return f"{model.name} v{version.version_no}"


async def _project(client: Any, headers: dict[str, str]) -> str:
    response = await client.post(
        "/api/v1/projects",
        json={"name": f"model-{uuid.uuid4().hex[:6]}", "domain": "general"},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


# --- POST /model-versions/{id}/archive ---------------------------------------------


async def test_archiving_needs_the_exact_name_and_moves_the_version_out_of_live_lists(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    project_id = str(seeded["project_id"])
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = run["version_id"]
    confirm = await _confirm_name(version_id)
    url = f"/api/v1/model-versions/{version_id}/archive"

    mismatch = await client.post(url, json={"confirm_name": "yanlis v1"}, headers=admin_headers)
    assert mismatch.status_code == 422
    assert mismatch.json()["code"] == "confirmation_mismatch"
    assert mismatch.json()["detail"]["expected"] == confirm
    # A contributor cannot archive: `model:delete` belongs to maintainer and owner.
    denied = await client.post(url, json={"confirm_name": confirm}, headers=researcher_headers)
    assert denied.status_code == 403
    assert denied.json()["detail"]["permission"] == "model:delete"
    detail = await client.get(f"/api/v1/model-versions/{version_id}", headers=admin_headers)
    assert detail.json()["status"] == "draft"

    archived = await client.post(
        url, json={"confirm_name": confirm, "reason": "yerini v2 aldi"}, headers=admin_headers
    )
    assert archived.status_code == 200, archived.text
    assert (await client.get(f"/api/v1/model-versions/{version_id}", headers=admin_headers)).json()[
        "status"
    ] == "archived"

    def ids(response: Any) -> set[str]:
        return {item["id"] for item in response.json()["items"]}

    drafts = await client.get(
        "/api/v1/model-versions",
        params={"project_id": project_id, "status": "draft", "limit": 200},
        headers=admin_headers,
    )
    assert version_id not in ids(drafts)
    archived_list = await client.get(
        "/api/v1/model-versions",
        params={"project_id": project_id, "status": "archived", "limit": 200},
        headers=admin_headers,
    )
    assert version_id in ids(archived_list)
    # It stays in the model's history (not deleted).
    history = await client.get(
        f"/api/v1/models/{run['model_id']}/versions", headers=researcher_headers
    )
    assert [(row["id"], row["status"]) for row in history.json()] == [(version_id, "archived")]

    audit = (
        await client.get(
            "/api/v1/audit-logs",
            params={"action": "model_version.archive", "object_id": version_id},
            headers=admin_headers,
        )
    ).json()
    assert audit["total"] == 1
    assert audit["items"][0]["detail"] == {"reason": "yerini v2 aldi"}


async def test_a_version_restored_from_the_archive_protects_its_weights_again(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """The checkpoint of a version restored from the archive to draft cannot be deleted.

    The archive time (`archived_at`) used to not be cleared on the return to draft;
    since the checkpoint delete gate only counted versions with an empty archive time
    as "in use", the live version's weights could be deleted.
    """
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = run["version_id"]
    confirm = await _confirm_name(version_id)
    archived = await client.post(
        f"/api/v1/model-versions/{version_id}/archive",
        json={"confirm_name": confirm},
        headers=admin_headers,
    )
    assert archived.status_code == 200, archived.text
    restored = await client.post(
        f"/api/v1/model-versions/{version_id}/status",
        json={"status": "draft"},
        headers=admin_headers,
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["status"] == "draft"

    attempt = await client.post(
        f"/api/v1/checkpoints/{run['checkpoint_id']}/delete",
        params={"allow_best": "true"},
        json={"confirm_name": "step-100"},
        headers=admin_headers,
    )
    assert attempt.status_code == 409, attempt.text
    assert attempt.json()["code"] == "checkpoint_in_use"
    assert attempt.json()["detail"]["model_versions"] == [confirm]

    from app.db.session import session_scope
    from app.models.model import ModelVersion

    async with session_scope() as session:
        version = await session.get(ModelVersion, uuid.UUID(version_id))
        assert version is not None
        assert version.archived_at is None


# --- GET /model-versions/{id}/declarations -----------------------------------------


async def test_declarations_list_every_question_and_track_completeness(
    client: Any,
    researcher_headers: dict[str, str],
    viewer_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.services.dossier import DECLARATION_QUESTIONS

    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    url = f"/api/v1/model-versions/{run['version_id']}/declarations"

    empty = await client.get(url, headers=viewer_headers)
    assert empty.status_code == 200, empty.text
    body = empty.json()
    assert [item["key"] for item in body["questions"]] == [q.key for q in DECLARATION_QUESTIONS]
    assert all(item["answer"] is None for item in body["questions"])
    required = [q.key for q in DECLARATION_QUESTIONS if q.required]
    assert body["completeness"] == {
        "required": len(required),
        "answered": 0,
        "missing": required,
        "complete": False,
    }

    saved = await client.put(
        url,
        json={"answers": {required[0]: {"answer": "Ic belge siniflandirma asistani."}}},
        headers=researcher_headers,
    )
    assert saved.status_code == 200, saved.text
    after = (await client.get(url, headers=viewer_headers)).json()
    answered = next(item for item in after["questions"] if item["key"] == required[0])
    assert answered["answer"] == "Ic belge siniflandirma asistani."
    assert answered["updated_at"] is not None
    assert after["completeness"]["answered"] == 1
    assert after["completeness"]["missing"] == required[1:]

    # A viewer reads but cannot write; a write attempt does not change the answer.
    refused = await client.put(
        url, json={"answers": {required[0]: {"answer": "degisti"}}}, headers=viewer_headers
    )
    assert refused.status_code == 403
    again = (await client.get(url, headers=researcher_headers)).json()
    assert next(i for i in again["questions"] if i["key"] == required[0])["answer"] == (
        "Ic belge siniflandirma asistani."
    )


async def test_declarations_of_a_foreign_project_are_hidden(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.8})
    denied = await client.get(
        f"/api/v1/model-versions/{run['version_id']}/declarations", headers=researcher_headers
    )
    assert denied.status_code == 403
    missing = await client.get(
        f"/api/v1/model-versions/{uuid.uuid4()}/declarations", headers=researcher_headers
    )
    assert missing.status_code == 404


# --- GET /model-versions/{id}/files ------------------------------------------------


async def _put(bucket: str, key: str, content: bytes) -> None:
    from app.services import storage

    await storage.put_bytes(bucket, key, content)


async def test_the_file_tree_lists_the_versions_artifacts_and_its_own_checkpoint_only(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.core.config import settings
    from app.db.session import session_scope
    from app.models.outputs import Artifact

    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    run_id, version_id = run["run_id"], run["version_id"]
    bucket = settings.s3_bucket_artifacts
    own = {
        f"runs/{run_id}/checkpoints/step-100/adapter_model.safetensors": b"a" * 300,
        f"runs/{run_id}/checkpoints/step-100/adapter_config.json": b"{}",
    }
    for key, content in own.items():
        await _put(bucket, key, content)
    # Another checkpoint sharing the same prefix (step-1000) does not enter the list.
    await _put(bucket, f"runs/{run_id}/checkpoints/step-1000/adapter_model.safetensors", b"b" * 9)
    card_key = f"models/{version_id}/README.md"
    async with session_scope() as session:
        artifact = Artifact(
            run_id=uuid.UUID(run_id),
            model_version_id=uuid.UUID(version_id),
            type="model_card",
            name="README.md",
            s3_key=card_key,
            bucket=bucket,
            size_bytes=42,
            sha256="0" * 64,
        )
        session.add(artifact)
        await session.flush()
        artifact_id = str(artifact.id)

    response = await client.get(
        f"/api/v1/model-versions/{version_id}/files", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    tree = response.json()
    assert tree["model_version_id"] == version_id
    paths = [node["path"] for node in tree["files"]]
    assert paths == sorted([card_key, *own])
    by_path = {node["path"]: node for node in tree["files"]}
    card = by_path[card_key]
    assert (card["artifact_id"], card["artifact_type"], card["name"]) == (
        artifact_id,
        "model_card",
        "README.md",
    )
    assert card["sha256"] == "0" * 64
    weights = by_path[f"runs/{run_id}/checkpoints/step-100/adapter_model.safetensors"]
    assert weights["artifact_type"] == "checkpoint"
    assert weights["size_bytes"] == 300
    assert weights["bucket"] == bucket
    assert tree["total_size_bytes"] == 42 + 300 + 2

    # Once the checkpoint is deleted only the registered artifacts remain.
    from app.db.base import utcnow
    from app.models.outputs import Checkpoint

    async with session_scope() as session:
        checkpoint = await session.get(Checkpoint, uuid.UUID(run["checkpoint_id"]))
        assert checkpoint is not None
        checkpoint.deleted_at = utcnow()
    after = (
        await client.get(f"/api/v1/model-versions/{version_id}/files", headers=researcher_headers)
    ).json()
    assert [node["path"] for node in after["files"]] == [card_key]
    assert after["total_size_bytes"] == 42


async def test_the_file_tree_of_a_foreign_project_is_hidden(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str]
) -> None:
    project_id = await _project(client, admin_headers)
    run = await _make_real_run(uuid.UUID(project_id), {"eval/f1_macro": 0.8})
    denied = await client.get(
        f"/api/v1/model-versions/{run['version_id']}/files", headers=researcher_headers
    )
    assert denied.status_code == 403
    assert run["run_id"] not in denied.text
