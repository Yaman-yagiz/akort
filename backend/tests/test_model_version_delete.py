"""Deleting a model version, and what keeps one.

Deleting a training said "delete the versions first" (`job_has_model_versions`),
but versions could only be archived: the training, its checkpoints and its files
could never go. A version can now be deleted when nothing depends on it.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_model_card_accuracy import _attach_evaluation
from .test_training_job_delete import _job

pytestmark = [pytest.mark.integration, requires_docker]


async def _version(project_id: Any, *, status: str = "draft") -> dict[str, Any]:
    """A finished training with one version of its model."""
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion
    from app.services import registry

    ids = await _job(project_id)
    async with session_scope() as session:
        version = ModelVersion(
            fine_tuned_model_id=ids["model_id"],
            version_no=await registry.next_version_no(session, ids["model_id"]),
            source_run_id=ids["run_id"],
            source_checkpoint_id=ids["checkpoint_id"],
            status=status,
        )
        session.add(version)
        await session.flush()
        model = await session.get(FineTunedModel, ids["model_id"])
        assert model is not None
        ids |= {
            "version_id": version.id,
            "confirm": f"{model.name} v{version.version_no}",
        }
    return ids


def _delete_path(ids: dict[str, Any]) -> str:
    return f"/api/v1/model-versions/{ids['version_id']}/delete"


async def test_a_version_goes_and_then_its_training_can_go(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.model import ModelCard, ModelVersion
    from app.models.outputs import Checkpoint
    from app.services import model_card
    from sqlalchemy import func, select

    ids = await _version(seeded["project_id"])
    async with session_scope() as session:
        version = await session.get(ModelVersion, ids["version_id"])
        assert version is not None
        await model_card.get_or_create_card(session, version)

    # Archiving needs `model:delete`; deleting does too.
    forbidden = await client.post(
        _delete_path(ids), json={"confirm_name": ids["confirm"]}, headers=researcher_headers
    )
    assert forbidden.status_code == 403
    mismatch = await client.post(
        _delete_path(ids), json={"confirm_name": "v1"}, headers=admin_headers
    )
    assert mismatch.status_code == 422 and mismatch.json()["code"] == "confirmation_mismatch"
    assert mismatch.json()["detail"]["expected"] == ids["confirm"]

    # The dead end this closes: the training could not be deleted while it had a version.
    job_path = f"/api/v1/training/jobs/{ids['job_id']}/delete"
    blocked = await client.post(job_path, json={"confirm_name": ids["name"]}, headers=admin_headers)
    assert blocked.status_code == 409 and blocked.json()["code"] == "job_has_model_versions"

    deleted = await client.post(
        _delete_path(ids),
        json={"confirm_name": ids["confirm"], "reason": "weak run"},
        headers=admin_headers,
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["version_no"] == 1
    assert deleted.json()["model_id"] == str(ids["model_id"])

    async with session_scope() as session:
        assert await session.get(ModelVersion, ids["version_id"]) is None
        cards = (
            await session.execute(
                select(func.count(ModelCard.id)).where(
                    ModelCard.model_version_id == ids["version_id"]
                )
            )
        ).scalar_one()
        assert cards == 0
        # The weights belong to the checkpoint; they go with the training, not here.
        assert await session.get(Checkpoint, ids["checkpoint_id"]) is not None

    audit = await client.get(
        "/api/v1/audit-logs", params={"action": "model_version.delete"}, headers=admin_headers
    )
    entry = next(r for r in audit.json()["items"] if r["object_id"] == str(ids["version_id"]))
    assert entry["detail"]["version_no"] == 1 and entry["detail"]["reason"] == "weak run"

    gone = await client.post(job_path, json={"confirm_name": ids["name"]}, headers=admin_headers)
    assert gone.status_code == 200, gone.text
    assert gone.json()["model_deleted"] == 1


async def test_a_deleted_version_number_is_not_given_out_again(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.services import registry

    ids = await _version(seeded["project_id"])
    deleted = await client.post(
        _delete_path(ids), json={"confirm_name": ids["confirm"]}, headers=admin_headers
    )
    assert deleted.status_code == 200, deleted.text

    async with session_scope() as session:
        version = await registry.create_version(
            session,
            fine_tuned_model_id=ids["model_id"],
            source_run_id=ids["run_id"],
            source_checkpoint_id=None,
            notes=None,
        )
        assert version.version_no == 2


async def test_a_promoted_or_exported_version_is_kept(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.outputs import ExportJob

    promoted = await _version(seeded["project_id"], status="promoted")
    refused = await client.post(
        _delete_path(promoted), json={"confirm_name": promoted["confirm"]}, headers=admin_headers
    )
    assert refused.status_code == 409 and refused.json()["code"] == "version_promoted"

    exported = await _version(seeded["project_id"])
    async with session_scope() as session:
        session.add(
            ExportJob(
                project_id=seeded["project_id"],
                model_version_id=exported["version_id"],
                target="adapter-only",
                status="completed",
            )
        )
    refused = await client.post(
        _delete_path(exported), json={"confirm_name": exported["confirm"]}, headers=admin_headers
    )
    assert refused.status_code == 409
    assert refused.json()["code"] == "version_has_exports"
    assert refused.json()["detail"]["exports"] == 1


async def test_an_evaluated_or_used_version_is_kept(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.enterprise import ApprovalRequest
    from app.models.rag import RagCorpus, RagIndex
    from app.models.training import TrainingJob

    async def refused_code(ids: dict[str, Any]) -> str:
        response = await client.post(
            _delete_path(ids), json={"confirm_name": ids["confirm"]}, headers=admin_headers
        )
        assert response.status_code == 409, response.text
        return str(response.json()["code"])

    evaluated = await _version(seeded["project_id"])
    await _attach_evaluation(seeded["project_id"], str(evaluated["version_id"]))
    assert await refused_code(evaluated) == "version_has_evaluations"

    started_from = await _version(seeded["project_id"])
    async with session_scope() as session:
        session.add(
            TrainingJob(
                project_id=seeded["project_id"],
                name=f"from-version-{uuid.uuid4().hex[:6]}",
                template_key="llm-sft-lora",
                config_json={},
                status="completed",
                stage="done",
                provider_kind="local-process",
                init_from_model_version_id=started_from["version_id"],
            )
        )
    assert await refused_code(started_from) == "version_has_derived_trainings"

    embedded = await _version(seeded["project_id"])
    async with session_scope() as session:
        corpus = RagCorpus(project_id=seeded["project_id"], name=f"c-{uuid.uuid4().hex[:6]}")
        session.add(corpus)
        await session.flush()
        session.add(
            RagIndex(
                corpus_id=corpus.id,
                label="fine-tuned",
                model_version_id=embedded["version_id"],
                model_ref=f"model-version:{embedded['version_id']}",
                dimensions=384,
            )
        )
    assert await refused_code(embedded) == "version_used_by_rag"

    awaiting = await _version(seeded["project_id"])
    async with session_scope() as session:
        session.add(
            ApprovalRequest(
                project_id=seeded["project_id"],
                action="model_version.promote",
                object_type="model_version",
                object_id=str(awaiting["version_id"]),
            )
        )
    assert await refused_code(awaiting) == "version_approval_pending"
