"""Using a fine-tuned model version in RAG (BUG-rag-8).

When an index was created with `model_version_id`, a `model-version:<uuid>`
reference was produced; no code resolved it and the embedding script took it
for an HF ID and failed. Now:
  - the API checks that the version's weights (source checkpoint) exist and that
    the template is suitable BEFORE enqueueing (422);
  - the worker downloads the weights to the workspace and gives the script a
    relative directory; the e5 prefix policy is derived from the base model's name.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]


async def _version(
    project_id: uuid.UUID,
    *,
    template_key: str,
    files: dict[str, bytes] | None = None,
    deleted: bool = False,
    base_model_hf_id: str | None = None,
) -> dict[str, Any]:
    from app.core.config import settings
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
    from app.models.outputs import Checkpoint
    from app.models.training import TrainingJob, TrainingRun
    from app.services import storage
    from sqlalchemy import select

    async with session_scope() as session:
        base_model_id = None
        if base_model_hf_id is not None:
            base_model_id = (
                await session.execute(
                    select(BaseModelCatalog.id).where(BaseModelCatalog.hf_id == base_model_hf_id)
                )
            ).scalar_one_or_none()
        job = TrainingJob(
            project_id=project_id,
            name=f"rag-surum-{uuid.uuid4().hex[:6]}",
            template_key=template_key,
            template_version="1",
            config_json={},
            status="completed",
            stage="done",
            provider_kind="local-process",
            base_model_id=base_model_id,
        )
        session.add(job)
        await session.flush()
        run = TrainingRun(job_id=job.id, project_id=project_id, seed=42)
        session.add(run)
        await session.flush()
        prefix = f"runs/{run.id}/checkpoints/step-3"
        checkpoint = Checkpoint(
            run_id=run.id,
            step=3,
            s3_prefix=prefix,
            size_bytes=0,
            deleted_at=utcnow() if deleted else None,
        )
        session.add(checkpoint)
        await session.flush()
        model = FineTunedModel(
            project_id=project_id,
            name=f"gomme-{uuid.uuid4().hex[:6]}",
            task_type="sentence-embedding",
            base_model_id=base_model_id,
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(
            fine_tuned_model_id=model.id,
            version_no=1,
            source_run_id=run.id,
            source_checkpoint_id=checkpoint.id,
        )
        session.add(version)
        await session.flush()
        version_id = version.id

    for name, content in (files or {}).items():
        await storage.put_bytes(settings.s3_bucket_artifacts, f"{prefix}/{name}", content)
    return {"version_id": version_id, "prefix": prefix}


async def _corpus(client: Any, headers: dict[str, str], project_id: str) -> str:
    from app.services.dataset_pipeline import process_version

    created = await client.post(
        "/api/v1/datasets",
        json={
            "project_id": project_id,
            "name": f"rag-surum-{uuid.uuid4().hex[:6]}",
            "modality": "text",
            "task_type": "llm-pretrain",
            "dataset_format": "raw-text",
        },
        headers=headers,
    )
    assert created.status_code == 201, created.text
    version_id = created.json()["latest_version"]["id"]
    rows = [{"text": f"Belge {i}. Siber guvenlik olay kaydi ornegi."} for i in range(4)]
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    upload = await client.post(
        f"/api/v1/dataset-versions/{version_id}/files",
        files={"file": ("veri.jsonl", content.encode(), "application/x-ndjson")},
        data={"role": "raw"},
        headers=headers,
    )
    assert upload.status_code == 201, upload.text
    await client.post(f"/api/v1/dataset-versions/{version_id}/validate", json={}, headers=headers)
    assert (await process_version(uuid.UUID(version_id)))["status"] == "ready"
    corpus = await client.post(
        "/api/v1/rag/corpora",
        json={
            "project_id": project_id,
            "name": f"korpus-{uuid.uuid4().hex[:6]}",
            "dataset_version_id": version_id,
            "text_field": "text",
            "chunk_size": 256,
            "chunk_overlap": 0,
        },
        headers=headers,
    )
    assert corpus.status_code == 201, corpus.text
    return str(corpus.json()["id"])


async def test_index_from_version_checks_template_and_weights_before_queueing(
    client: Any, seeded: dict[str, Any], admin_headers: dict[str, str]
) -> None:
    project_id = seeded["project_id"]
    corpus_id = await _corpus(client, admin_headers, str(project_id))
    path = f"/api/v1/rag/corpora/{corpus_id}/indexes"

    classifier = await _version(project_id, template_key="text-classification")
    wrong = await client.post(
        path,
        json={"label": "siniflandirici", "model_version_id": str(classifier["version_id"])},
        headers=admin_headers,
    )
    assert wrong.status_code == 422, wrong.text
    assert wrong.json()["code"] == "model_version_template_mismatch"

    gone = await _version(project_id, template_key="embedding-finetune", deleted=True)
    missing = await client.post(
        path,
        json={"label": "silinmis", "model_version_id": str(gone["version_id"])},
        headers=admin_headers,
    )
    assert missing.status_code == 422, missing.text
    assert missing.json()["code"] == "model_version_weights_missing"

    good = await _version(project_id, template_key="embedding-finetune")
    created = await client.post(
        path,
        json={"label": "ince-ayarli", "model_version_id": str(good["version_id"])},
        headers=admin_headers,
    )
    assert created.status_code in (201, 202), created.text
    assert created.json()["model_ref"] == f"model-version:{good['version_id']}"


async def test_worker_downloads_version_weights_into_the_workspace(
    seeded: dict[str, Any], tmp_path: Path
) -> None:
    from app.db.session import session_scope
    from app.services import rag as service
    from app.workers.rag_runner import download_model_version

    files = {
        "config.json": b'{"model_type": "bert"}',
        "modules.json": b"[]",
        "1_Pooling/config.json": b'{"pooling_mode_mean_tokens": true}',
    }
    version = await _version(
        seeded["project_id"],
        template_key="embedding-finetune",
        files=files,
        base_model_hf_id="intfloat/multilingual-e5-small",
    )

    async with session_scope() as session:
        weights = await service.model_version_weights(
            session, version["version_id"], purpose="embed"
        )
    assert weights.checkpoint_prefix == version["prefix"]
    assert weights.template_key == "embedding-finetune"

    target = tmp_path / "model"
    count = await download_model_version(weights.checkpoint_prefix, target)
    assert count == len(files)
    for name, content in files.items():
        assert (target / name).read_bytes() == content

    # The same version is not suitable for reranking.
    from app.core.errors import ValidationError

    async with session_scope() as session:
        with pytest.raises(ValidationError):
            await service.model_version_weights(session, version["version_id"], purpose="rerank")


async def test_empty_weights_prefix_fails_with_a_clear_message(
    seeded: dict[str, Any], tmp_path: Path
) -> None:
    from app.workers.rag_runner import download_model_version

    version = await _version(seeded["project_id"], template_key="embedding-finetune")
    with pytest.raises(RuntimeError, match="agirliklari bulunamadi"):
        await download_model_version(version["prefix"], tmp_path / "model")


def test_model_version_ref_parsing() -> None:
    from app.services import rag as service

    version_id = uuid.uuid4()
    assert service.model_version_id_from_ref(f"model-version:{version_id}") == version_id
    assert service.model_version_id_from_ref("intfloat/multilingual-e5-small") is None
    assert service.model_version_id_from_ref("model-version:gecersiz") is None
