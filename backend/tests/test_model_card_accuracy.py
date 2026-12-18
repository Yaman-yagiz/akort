"""ACCURACY of the model card and freedom from side effects.

BUG-evalexp-3: the baseline table wrote `available | +1.0000` and a raw dict.
BUG-evalexp-18: hyperparameters had no `max_steps` (a 20-step run showed "3 epoch").
BUG-evalexp-26: `GET .../card` regenerated and WROTE the card on every read.
BUG-evalexp-27: the version created automatically at the end of training had no card/audit.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from .conftest import requires_docker
from .test_api_registry import _make_real_run

pytestmark = [pytest.mark.integration, requires_docker]


async def _card_rows(version_id: uuid.UUID) -> int:
    from app.db.session import session_scope
    from app.models.model import ModelCard
    from sqlalchemy import func, select

    async with session_scope() as session:
        return int(
            (
                await session.execute(
                    select(func.count(ModelCard.id)).where(ModelCard.model_version_id == version_id)
                )
            ).scalar_one()
        )


async def _attach_evaluation(project_id: Any, version_id: str) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.dataset import Dataset, DatasetVersion
    from app.models.evaluation import EvaluationRun, EvaluationSuite

    async with session_scope() as session:
        dataset = Dataset(
            project_id=project_id,
            name=f"card-ds-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_format="text-classification",
            classification="internal",
        )
        session.add(dataset)
        await session.flush()
        version = DatasetVersion(dataset_id=dataset.id, version_no=1, status="ready", row_count=75)
        session.add(version)
        await session.flush()
        suite = EvaluationSuite(
            project_id=project_id,
            name=f"card-suite-{uuid.uuid4().hex[:6]}",
            modality="text",
            task_type="text-classification",
            dataset_version_id=version.id,
            metric_config_json={},
        )
        session.add(suite)
        await session.flush()
        session.add(
            EvaluationRun(
                suite_id=suite.id,
                project_id=project_id,
                model_version_id=uuid.UUID(version_id),
                status="completed",
                results_json={"accuracy": 0.76, "f1_macro": 0.75},
                baseline_kind="majority",
                baseline_comparison_json={
                    "kind": "majority",
                    "available": True,
                    "metrics": {"accuracy": 0.56, "f1_macro": 0.358974},
                    "deltas": {"accuracy": 0.2, "f1_macro": 0.391026},
                },
                finished_at=utcnow(),
            )
        )


async def _set_job_config(run_id: str, config: dict[str, Any]) -> None:
    from app.db.session import session_scope
    from app.models.training import TrainingJob, TrainingRun
    from sqlalchemy import select

    async with session_scope() as session:
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == uuid.UUID(run_id)))
        ).scalar_one()
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
        ).scalar_one()
        job.config_json = config
        run.current_step = 20
        run.current_epoch = 0.91


async def test_card_baseline_table_and_max_steps_are_readable(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    await _set_job_config(created["run_id"], {"seed": 42, "max_steps": 20, "num_epochs": 3.0})
    await _attach_evaluation(seeded["project_id"], created["version_id"])

    response = await client.get(
        f"/api/v1/model-versions/{created['version_id']}/card", headers=researcher_headers
    )
    assert response.status_code == 200, response.text
    text = response.json()["generated_markdown"]

    section = text.split("Compared against baseline", 1)[1].split("\n\n", 2)[1]
    assert "| accuracy | 0.5600 | +0.2000 |" in section
    assert "available" not in section and "{'" not in section
    assert "| max_steps | `20` |" in text
    assert "20 steps, 0.91 epochs" in text


async def test_reading_the_card_does_not_write_it(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    version_id = uuid.UUID(created["version_id"])
    assert await _card_rows(version_id) == 0
    for _ in range(2):
        response = await client.get(
            f"/api/v1/model-versions/{version_id}/card", headers=researcher_headers
        )
        assert response.status_code == 200
        assert response.json()["generated_markdown"]
    # Reading does NOT CREATE a card row.
    assert await _card_rows(version_id) == 0

    # Editing does save, and the active text is the edited one.
    edited = await client.put(
        f"/api/v1/model-versions/{version_id}/card",
        json={"edited_markdown": "elle duzenlendi"},
        headers=researcher_headers,
    )
    assert edited.status_code == 200, edited.text
    assert edited.json()["effective_markdown"] == "elle duzenlendi"
    assert await _card_rows(version_id) == 1
    again = await client.get(
        f"/api/v1/model-versions/{version_id}/card", headers=researcher_headers
    )
    assert again.json()["effective_markdown"] == "elle duzenlendi"


async def test_auto_created_version_gets_a_card_and_an_audit_entry(
    seeded: dict[str, Any],
) -> None:
    from app.db.session import session_scope
    from app.models.identity import AuditLog
    from app.models.model import ModelVersion
    from app.models.training import TrainingJob, TrainingRun
    from app.workers import runner
    from sqlalchemy import select

    created = await _make_real_run(seeded["project_id"], {"eval/f1_macro": 0.8})
    async with session_scope() as session:
        run = (
            await session.execute(
                select(TrainingRun).where(TrainingRun.id == uuid.UUID(created["run_id"]))
            )
        ).scalar_one()
        job = (
            await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
        ).scalar_one()
        await runner._create_draft_model_version(session, job, run)

    async with session_scope() as session:
        version = (
            await session.execute(
                select(ModelVersion)
                .where(ModelVersion.source_run_id == uuid.UUID(created["run_id"]))
                .order_by(ModelVersion.version_no.desc())
                .limit(1)
            )
        ).scalar_one()
        entries = list(
            (
                await session.execute(
                    select(AuditLog).where(
                        AuditLog.object_type == "model_version",
                        AuditLog.object_id == str(version.id),
                    )
                )
            ).scalars()
        )
    assert version.version_no == 2
    assert [entry.action for entry in entries] == ["model_version.create"]
    assert entries[0].detail_json["source"] == "auto_after_training"
    assert await _card_rows(version.id) == 1


def test_card_names_the_positive_class_of_threshold_metrics() -> None:
    from app.services.model_card import _binary_task_lines

    lines = _binary_task_lines(
        {
            "binary_task": {
                "applicable": True,
                "positive_labels": ["attack"],
                "negative_labels": ["benign"],
                "source": "label_semantics",
            }
        }
    )
    assert "**attack** as the positive class" in lines[0]
    missing = _binary_task_lines({"binary_task": {"applicable": False, "reason": "tek sinif"}})
    assert "not computed: tek sinif" in missing[0]
