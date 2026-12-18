"""Checkpoint deletion: what the server refuses and why.

The UI had no checkpoint delete action (disk budget at the 84-85% limit).
The endpoint existed but only checked protection: a checkpoint holding a
model version's weights could be deleted, and the version then could not be
evaluated or exported ("no weights"). The UI shows the server's refusal
reason as is; so the reason comes back with a machine-readable `code`.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _checkpoint(run_id: str, step: int, *, protected: bool = False) -> str:
    from app.db.session import session_scope
    from app.models.outputs import Checkpoint

    async with session_scope() as session:
        checkpoint = Checkpoint(
            run_id=uuid.UUID(run_id),
            step=step,
            s3_prefix=f"runs/{run_id}/checkpoints/step-{step}",
            size_bytes=2048,
            is_protected=protected,
        )
        session.add(checkpoint)
        await session.flush()
        return str(checkpoint.id)


async def _delete(client: Any, checkpoint_id: str, step: int, headers: dict[str, str]) -> Any:
    return await client.post(
        f"/api/v1/checkpoints/{checkpoint_id}/delete",
        json={"confirm_name": f"step-{step}", "reason": "disk"},
        headers=headers,
    )


async def test_refusals_carry_a_reason_code(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    from app.db.session import session_scope
    from app.models.model import ModelVersion

    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})

    # step-100: best AND v1's weights -> the "in use" reason comes first.
    in_use = await _delete(client, run["checkpoint_id"], 100, admin_headers)
    assert in_use.status_code == 409
    assert in_use.json()["code"] == "checkpoint_in_use"
    assert in_use.json()["detail"]["model_versions"][0].endswith(" v1")

    # Best only (not bound to a version).
    async with session_scope() as session:
        version = await session.get(ModelVersion, uuid.UUID(run["version_id"]))
        assert version is not None
        version.source_checkpoint_id = None
    best = await _delete(client, run["checkpoint_id"], 100, admin_headers)
    assert best.status_code == 409
    assert best.json()["code"] == "checkpoint_best"

    protected = await _checkpoint(run["run_id"], 60, protected=True)
    refused = await _delete(client, protected, 60, admin_headers)
    assert refused.status_code == 409
    assert refused.json()["code"] == "checkpoint_protected"

    # If the name does not match: 422; nothing is deleted.
    plain = await _checkpoint(run["run_id"], 40)
    mismatch = await client.post(
        f"/api/v1/checkpoints/{plain}/delete",
        json={"confirm_name": "step-4"},
        headers=admin_headers,
    )
    assert mismatch.status_code == 422
    assert mismatch.json()["code"] == "confirmation_mismatch"


async def test_archived_version_weights_can_be_reclaimed_with_explicit_best_override(
    client: Any, admin_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    """An archived version is no blocker; the best checkpoint is deleted only with EXPLICIT consent.

    The refusal message used to say "archive it first", but the code also counted
    an archived version as a blocker; since a version's weights are usually the best
    checkpoint, the space could never be reclaimed even after archiving.
    """
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion

    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    async with session_scope() as session:
        version = await session.get(ModelVersion, uuid.UUID(run["version_id"]))
        assert version is not None
        model = await session.get(FineTunedModel, version.fine_tuned_model_id)
        assert model is not None
        confirm = f"{model.name} v{version.version_no}"

    archived = await client.post(
        f"/api/v1/model-versions/{run['version_id']}/archive",
        json={"confirm_name": confirm},
        headers=admin_headers,
    )
    assert archived.status_code == 200, archived.text

    # The version blocker is gone; the best-checkpoint protection stays by default.
    best = await _delete(client, run["checkpoint_id"], 100, admin_headers)
    assert best.status_code == 409
    assert best.json()["code"] == "checkpoint_best"

    forced = await client.post(
        f"/api/v1/checkpoints/{run['checkpoint_id']}/delete",
        params={"allow_best": "true"},
        json={"confirm_name": "step-100", "reason": "arsivli versiyonun alani"},
        headers=admin_headers,
    )
    assert forced.status_code == 200, forced.text

    # The live version's weights are not deleted even with consent.
    live = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.7})
    still = await client.post(
        f"/api/v1/checkpoints/{live['checkpoint_id']}/delete",
        params={"allow_best": "true"},
        json={"confirm_name": "step-100"},
        headers=admin_headers,
    )
    assert still.status_code == 409
    assert still.json()["code"] == "checkpoint_in_use"


async def test_plain_checkpoint_is_deleted_once_and_leaves_the_list(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
) -> None:
    run = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    plain = await _checkpoint(run["run_id"], 20)

    # Deletion is open to admins; a researcher gets 403.
    denied = await _delete(client, plain, 20, researcher_headers)
    assert denied.status_code == 403

    deleted = await _delete(client, plain, 20, admin_headers)
    assert deleted.status_code == 200, deleted.text

    listed = await client.get(f"/api/v1/runs/{run['run_id']}/checkpoints", headers=admin_headers)
    assert plain not in {item["id"] for item in listed.json()}

    again = await _delete(client, plain, 20, admin_headers)
    assert again.status_code == 409
    assert again.json()["code"] == "checkpoint_deleted"
