"""Remote dataset import job (cpu queue).

Why in the worker: downloading and converting are heavy jobs and do not run in the
API process. When the job finishes, the rows are written as JSONL to the object
store and the EXISTING validation pipeline is triggered - data from outside takes no
privileged path.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select

from app.core.errors import AppError
from app.core.logging import get_logger, job_id_var
from app.db.session import session_scope
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import DatasetFileRole, DatasetFormat, DatasetVersionStatus
from app.schemas.dataset import SplitConfigIn
from app.services import dataset_import
from app.services import datasets as dataset_service
from app.services.credentials import get_hf_token, get_kaggle_token
from app.services.queue import QUEUE_CPU, enqueue

log = get_logger(__name__)


def _failure_message(exc: BaseException) -> str:
    """Reason to show the user. Application errors are already in Turkish and clear."""
    if isinstance(exc, AppError):
        return exc.message
    return str(exc) or type(exc).__name__


async def import_remote_dataset(ctx: dict[str, Any], version_id: str) -> dict[str, Any]:
    """Fetches rows from the remote source, maps them, writes JSONL and starts validation."""
    version_uuid = uuid.UUID(version_id)
    job_id_var.set(version_id)

    async with session_scope() as session:
        version = (
            await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_uuid))
        ).scalar_one_or_none()
        if version is None:
            return {"status": "missing"}
        dataset = (
            await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
        ).scalar_one()
        plan = dict(version.lineage_json or {}).get("import") or {}
        source_type = dataset.source_type
        source_ref = dataset.source_ref or ""
        target = DatasetFormat(dataset.dataset_format)
        project_id = dataset.project_id

    try:
        rows, resolved = await _fetch(source_type, source_ref, plan)
        mapped, skipped = dataset_import.map_rows(
            rows,
            mapping=plan.get("mapping") or {},
            target=target,
            keep_columns=list(plan.get("keep_columns") or []),
        )
        duplicates = 0
        if plan.get("drop_duplicates"):
            mapped, duplicates = dataset_import.drop_duplicate_rows(mapped)
        if not mapped:
            raise ValueError("Esleme sonucunda hic satir kalmadi; alan eslemesini gozden gecirin.")
    except Exception as exc:
        log.exception("import.failed", version_id=version_id, error=str(exc))
        async with session_scope() as session:
            version = (
                await session.execute(
                    select(DatasetVersion).where(DatasetVersion.id == version_uuid)
                )
            ).scalar_one()
            version.status = str(DatasetVersionStatus.INVALID)
            # The SAME format as the validation pipeline: a list. The UI shows this
            # list as is.
            version.validation_errors_json = [
                {"line": 0, "code": "import_failed", "message": _failure_message(exc)[:500]}
            ]
        return {"status": "failed", "error": str(exc)[:200]}

    async with session_scope() as session:
        version = (
            await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_uuid))
        ).scalar_one()
        dataset = (
            await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
        ).scalar_one()
        await dataset_service.upload_single_file(
            session,
            dataset,
            version,
            filename="imported.jsonl",
            role=DatasetFileRole.RAW,
            content=dataset_import.to_jsonl(mapped),
        )
        # Refresh the provenance: the config/split/file REALLY read and how many rows
        # were taken/skipped. The card and the API show this.
        dataset.source_meta_json = {
            **(dataset.source_meta_json or {}),
            **resolved,
            "imported_rows": len(mapped),
            "skipped_rows": skipped,
            "duplicate_rows": duplicates,
        }
        version.lineage_json = {
            **(version.lineage_json or {}),
            "import_result": {
                **resolved,
                "imported_rows": len(mapped),
                "skipped_rows": skipped,
                "duplicate_rows": duplicates,
            },
        }
        # Make the validation stage visible (`uploading` -> `validating`).
        version.status = str(DatasetVersionStatus.VALIDATING)
        if not version.split_config_json:
            version.split_config_json = {**SplitConfigIn().model_dump(), "leakage_threshold": 0.8}

    # Validation, split and leakage scan go through the EXISTING pipeline.
    await enqueue("validate_dataset_version", str(version_uuid), queue=QUEUE_CPU)
    log.info(
        "import.completed",
        version_id=version_id,
        rows=len(mapped),
        skipped=skipped,
        duplicates=duplicates,
        project_id=str(project_id),
    )
    return {
        "status": "imported",
        "rows": len(mapped),
        "skipped": skipped,
        "duplicates": duplicates,
    }


async def _fetch(
    source_type: str, ref: str, plan: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    limit = int(plan.get("limit") or dataset_import.MAX_IMPORT_ROWS)
    if source_type == "huggingface":
        # An unspecified config/split is chosen by the same rule as inspect; a missing
        # split does not silently fall back to `train`, it gives a clear error.
        rows, chosen = await dataset_import.fetch_huggingface_rows(
            ref,
            config=plan.get("config") or None,
            split=plan.get("split") or None,
            limit=limit,
            token=await get_hf_token(),
        )
        return rows, dict(chosen)
    if source_type == "kaggle":
        rows, filename = await dataset_import.fetch_kaggle_rows(
            ref,
            filename=plan.get("file") or None,
            limit=limit,
            token=await get_kaggle_token(),
        )
        return rows, {"file": filename}
    raise ValueError(f"Desteklenmeyen kaynak turu: {source_type}")
