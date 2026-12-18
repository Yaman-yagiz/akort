"""Dataset business logic: versioning, upload, validation orchestration."""

from __future__ import annotations

import codecs
import contextlib
import json
import mimetypes
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, Sequence
from datetime import timedelta
from typing import Any

from sqlalchemy import Row, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import (
    ConflictError,
    NotFoundError,
    ResourceExhaustedError,
    ValidationError,
)
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.dataset import (
    Dataset,
    DatasetCard,
    DatasetFile,
    DatasetUpload,
    DatasetVersion,
)
from app.models.enums import DataClassification, DatasetFileRole, DatasetVersionStatus
from app.schemas.dataset import DatasetCreate, DatasetUpdate, SplitConfigIn, UploadInit
from app.services import storage
from app.services.dataset_validation import parse_rows, split_jsonl_lines

log = get_logger(__name__)

# In a MinIO multipart upload every part except the last must be >= 5 MiB.
MIN_PART_SIZE = 5 * 1024 * 1024
MAX_SINGLE_UPLOAD_BYTES = 200 * 1024 * 1024
# Upper limit for a single (multipart) file. The part count (10,000) and part
# size (64 MiB) on their own allowed ~640 GiB; a single upload could fill the
# machine's disk.
MAX_TOTAL_UPLOAD_BYTES = 20 * 1024**3

# Files the platform writes itself. If a user file is uploaded with this name it
# shares the same object key and the pipeline OVERWRITES the user's data when
# writing the manifest (it is also written under the same name in the training workspace).
MANIFEST_FILENAME = "_splits.jsonl"
RESERVED_FILENAMES = frozenset({MANIFEST_FILENAME})

# A version sitting in `validating` for this long is considered stuck and can be
# revalidated (worker died, task lost...).
STALE_VALIDATION_AFTER = timedelta(minutes=10)

# File roles that contain no rows: the pipeline, preview and row readers do NOT
# OPEN them as JSONL (media assets and the platform's manifest).
NON_DATA_ROLES = frozenset({str(DatasetFileRole.MANIFEST), str(DatasetFileRole.ASSET)})

GB = 1024**3


def version_prefix(project_id: uuid.UUID, dataset_id: uuid.UUID, version_no: int) -> str:
    return f"projects/{project_id}/datasets/{dataset_id}/v{version_no}"


def version_object_prefix(dataset: Dataset, version: DatasetVersion) -> str:
    """Prefix covering ALL objects of the version (the trailing `/` is required).

    The `.../v1` prefix also covers `.../v10` and `.../v11`; it ends with a slash
    so that another version's files are not removed during deletion.
    """
    return f"{version_prefix(dataset.project_id, dataset.id, version.version_no)}/"


def dataset_object_prefix(dataset: Dataset) -> str:
    return f"projects/{dataset.project_id}/datasets/{dataset.id}/"


def is_data_file(file_row: DatasetFile) -> bool:
    return file_row.role not in NON_DATA_ROLES


async def _name_conflict(
    session: AsyncSession, project_id: uuid.UUID, name: str, *, exclude: uuid.UUID | None = None
) -> None:
    stmt = select(Dataset).where(Dataset.project_id == project_id, Dataset.name == name)
    if exclude is not None:
        stmt = stmt.where(Dataset.id != exclude)
    existing = (await session.execute(stmt)).scalars().first()
    if existing is None:
        return
    if existing.archived_at is not None:
        # An archived record is not shown in the list; the user used to see only
        # "name taken" and could not understand why.
        raise ConflictError(
            f"The name '{name}' is used by an ARCHIVED dataset in this project. "
            "Archived datasets keep their names: choose a different name or have "
            "an administrator permanently delete the archived dataset.",
            code="dataset_name_taken",
            detail={
                "archived": True,
                "dataset_id": str(existing.id),
                "archived_at": existing.archived_at.isoformat(),
            },
        )
    raise ConflictError(
        "A dataset with the same name already exists in this project.",
        code="dataset_name_taken",
        detail={"archived": False, "dataset_id": str(existing.id)},
    )


async def create_dataset(
    session: AsyncSession, payload: DatasetCreate, *, user_id: uuid.UUID
) -> tuple[Dataset, DatasetVersion]:
    await _name_conflict(session, payload.project_id, payload.name)

    dataset = Dataset(
        project_id=payload.project_id,
        name=payload.name,
        description=payload.description,
        modality=str(payload.modality),
        task_type=str(payload.task_type),
        dataset_format=str(payload.dataset_format),
        license=payload.license,
        tags=list(payload.tags),
        classification=str(payload.classification),
        retention_note=payload.retention_note,
        deidentified=payload.deidentified,
        created_by_id=user_id,
    )
    session.add(dataset)
    await session.flush()

    version = DatasetVersion(
        dataset_id=dataset.id,
        version_no=1,
        status=str(DatasetVersionStatus.UPLOADING),
        created_by_id=user_id,
    )
    session.add(version)
    await session.flush()
    return dataset, version


async def get_dataset(session: AsyncSession, dataset_id: uuid.UUID) -> Dataset:
    dataset = (
        await session.execute(select(Dataset).where(Dataset.id == dataset_id))
    ).scalar_one_or_none()
    if dataset is None:
        raise NotFoundError("Dataset not found.")
    return dataset


async def get_version(session: AsyncSession, version_id: uuid.UUID) -> DatasetVersion:
    version = (
        await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Dataset version not found.")
    return version


def assert_dataset_writable(dataset: Dataset) -> None:
    """An archived dataset is read-only.

    Files could still be uploaded after archiving: "archive" only meant hiding
    it, and an archived dataset could change silently.
    """
    if dataset.archived_at is not None:
        raise ConflictError(
            "The dataset is archived and read-only. Files cannot be uploaded or validated "
            "and no new version can be opened.",
            code="dataset_archived",
            detail={"archived_at": dataset.archived_at.isoformat()},
        )


async def update_dataset(
    session: AsyncSession, dataset: Dataset, payload: DatasetUpdate
) -> tuple[Dataset, bool]:
    """Returns (dataset, classification_changed)."""
    classification_changed = False
    if payload.name is not None and payload.name != dataset.name:
        # A uniqueness violation used to go all the way to the database and return
        # 500 `internal_error`.
        await _name_conflict(session, dataset.project_id, payload.name, exclude=dataset.id)
        dataset.name = payload.name
    if payload.description is not None:
        dataset.description = payload.description
    if payload.license is not None:
        dataset.license = payload.license
    if payload.tags is not None:
        dataset.tags = list(payload.tags)
    if payload.classification is not None and str(payload.classification) != dataset.classification:
        dataset.classification = str(payload.classification)
        classification_changed = True
    if payload.retention_note is not None:
        dataset.retention_note = payload.retention_note
    if payload.deidentified is not None:
        dataset.deidentified = payload.deidentified
    await session.flush()
    return dataset, classification_changed


async def create_version(
    session: AsyncSession,
    dataset: Dataset,
    *,
    user_id: uuid.UUID,
    notes: str | None = None,
    derived_from: DatasetVersion | None = None,
    lineage: dict[str, Any] | None = None,
) -> DatasetVersion:
    assert_dataset_writable(dataset)
    last_no = (
        await session.execute(
            select(func.max(DatasetVersion.version_no)).where(
                DatasetVersion.dataset_id == dataset.id
            )
        )
    ).scalar_one() or 0
    version = DatasetVersion(
        dataset_id=dataset.id,
        version_no=int(last_no) + 1,
        status=str(DatasetVersionStatus.UPLOADING),
        notes=notes,
        created_by_id=user_id,
        derived_from_version_id=derived_from.id if derived_from else None,
        lineage_json=lineage or {},
    )
    session.add(version)
    await session.flush()
    return version


async def inherited_split_config(
    session: AsyncSession, dataset_id: uuid.UUID, *, before_version_no: int
) -> dict[str, Any]:
    """Split settings of a version opened without split settings: the previous version's.

    The latest READY version is used (the split in use); otherwise the latest
    version. Every new version opened from the UI used to fall back to the default
    (seed 42, 0.8/0.1/0.1, no stratification): adding a file to the same data
    silently changed the split and the test set.
    """
    rows: Sequence[Row[str, dict[str, Any]]] = (
        await session.execute(
            select(DatasetVersion.status, DatasetVersion.split_config_json)
            .where(
                DatasetVersion.dataset_id == dataset_id,
                DatasetVersion.version_no < before_version_no,
            )
            .order_by(DatasetVersion.version_no.desc())
        )
    ).all()
    stored = [(str(status), dict(config)) for status, config in rows if config]
    chosen = next(
        (config for status, config in stored if status == str(DatasetVersionStatus.READY)),
        stored[0][1] if stored else {},
    )
    known = {k: v for k, v in chosen.items() if k in SplitConfigIn.model_fields}
    try:
        config = SplitConfigIn(**known).model_dump()
    except ValueError:
        # A broken or old record must not prevent opening a new version.
        return SplitConfigIn().model_dump()
    threshold = chosen.get("leakage_threshold")
    if isinstance(threshold, int | float) and not isinstance(threshold, bool):
        config["leakage_threshold"] = float(threshold)
    return config


def _assert_mutable(version: DatasetVersion) -> None:
    if version.is_immutable:
        raise ConflictError(
            "This version cannot be changed (immutable). Create a new version.",
            code="version_immutable",
        )
    if version.status not in {
        str(DatasetVersionStatus.UPLOADING),
        str(DatasetVersionStatus.INVALID),
    }:
        raise ConflictError(
            f"Files cannot be added while the version status is '{version.status}'.",
            code="version_not_uploading",
        )


assert_version_mutable = _assert_mutable


def safe_filename(filename: str) -> str:
    """Strips path separators; rejects reserved and hidden names."""
    safe = filename.replace("/", "_").replace("\\", "_").strip()
    if not safe or safe.startswith("."):
        raise ValidationError("Invalid file name.", code="invalid_filename")
    if safe.lower() in RESERVED_FILENAMES:
        raise ValidationError(
            f"'{safe}' is a reserved name: the platform writes the split manifest under "
            "this name. Upload the file under a different name.",
            code="reserved_filename",
            detail={"reserved": sorted(RESERVED_FILENAMES)},
        )
    return safe


def _content_type_for(filename: str, role: str) -> str:
    if role == str(DatasetFileRole.ASSET):
        guessed, _ = mimetypes.guess_type(filename)
        return guessed or "application/octet-stream"
    return "application/x-ndjson"


async def _register_file(
    session: AsyncSession,
    version: DatasetVersion,
    *,
    filename: str,
    s3_key: str,
    size_bytes: int,
    sha256: str,
    role: str,
) -> DatasetFile:
    """Adds the file record; if a file with the same name exists, REPLACES it.

    Fixing an invalid file and uploading it under the same name is the natural
    way to correct it. The second upload used to add a new row; two rows pointed
    to the SAME object, rows were counted twice and training read the file
    twice.
    """
    same_name = list(
        (
            await session.execute(
                select(DatasetFile)
                .where(
                    DatasetFile.dataset_version_id == version.id,
                    DatasetFile.filename == filename,
                    DatasetFile.role != str(DatasetFileRole.MANIFEST),
                )
                .order_by(DatasetFile.created_at, DatasetFile.id)
            )
        ).scalars()
    )
    previous_bytes = sum(int(f.size_bytes or 0) for f in same_name)
    version.size_bytes = max(0, int(version.size_bytes or 0) - previous_bytes) + size_bytes
    if same_name:
        file_row = same_name[0]
        # Extra copies left by the old bug: they point to the same object,
        # only the record is deleted.
        for duplicate in same_name[1:]:
            await session.delete(duplicate)
        file_row.s3_key = s3_key
        file_row.size_bytes = size_bytes
        file_row.sha256 = sha256
        file_row.role = role
        file_row.row_count = None
        file_row.content_type = _content_type_for(filename, role)
        await session.flush()
        log.info("dataset.file_replaced", key=s3_key, size=size_bytes)
        return file_row

    file_row = DatasetFile(
        dataset_version_id=version.id,
        s3_key=s3_key,
        filename=filename,
        size_bytes=size_bytes,
        sha256=sha256,
        role=role,
        content_type=_content_type_for(filename, role),
    )
    session.add(file_row)
    await session.flush()
    return file_row


# --- Capacity (quota + disk) -------------------------------------------------


# Disk measurement (including the host agent) may take hundreds of milliseconds; it
# is not measured again for each file while hundreds of media files are uploaded in a row.
DISK_CHECK_TTL_SECONDS = 10.0
_disk_cache: dict[str, Any] = {}


async def _recent_disk_status(session: AsyncSession) -> Any:
    import time

    from app.services.disk import disk_status

    cached = _disk_cache.get("status")
    if cached is not None and time.monotonic() - float(_disk_cache["at"]) < DISK_CHECK_TTL_SECONDS:
        return cached
    status = await disk_status(session)
    _disk_cache.update(status=status, at=time.monotonic())
    return status


async def assert_upload_capacity(
    session: AsyncSession, project_id: uuid.UUID, incoming_bytes: int = 0
) -> None:
    """The upload COUNTS against the project quota and the disk threshold.

    Only checkpoints and artifacts used to be counted: dataset uploads could fill
    the disk, then training was rejected with "disk full" and nobody was told who
    had filled it.
    """
    from app.models.identity import Project
    from app.services import quotas

    disk = await _recent_disk_status(session)
    if disk.over_threshold:
        raise ResourceExhaustedError(
            f"Disk usage is {disk.used_percent:.1f}% and the threshold is "
            f"{disk.threshold_percent}%. No new data is accepted; free up space by "
            "deleting old checkpoints, exports or dataset versions." + disk.release_hint(),
            code="disk_threshold_exceeded",
            detail={"disk": disk.to_dict()},
        )
    project = (
        await session.execute(select(Project).where(Project.id == project_id))
    ).scalar_one_or_none()
    if project is None or project.quota_storage_gb is None:
        return
    used = await quotas.usage(session, project_id)
    projected = int(used["storage_bytes"]) + max(0, int(incoming_bytes))
    limit = float(project.quota_storage_gb) * GB
    if projected >= limit:
        raise ConflictError(
            f"The project storage quota would be exceeded: {used['storage_gb']:.2f} GB used + "
            f"{incoming_bytes / GB:.2f} GB to upload, quota {project.quota_storage_gb:g} GB. "
            "Delete unused dataset versions, exports or checkpoints.",
            code="quota_exceeded",
            detail={"exceeded": ["storage_gb"], "usage": used, "incoming_bytes": incoming_bytes},
        )


# --- Upload ----------------------------------------------------------------


async def init_upload(
    session: AsyncSession,
    dataset: Dataset,
    version: DatasetVersion,
    payload: UploadInit,
) -> DatasetUpload:
    assert_dataset_writable(dataset)
    _assert_mutable(version)
    safe_name = safe_filename(payload.filename)
    if payload.total_size_bytes is not None and payload.total_size_bytes > MAX_TOTAL_UPLOAD_BYTES:
        raise ValidationError(
            "The file is too large for a single upload.",
            code="file_too_large",
            detail={"max_bytes": MAX_TOTAL_UPLOAD_BYTES},
        )

    key = f"{version_prefix(dataset.project_id, dataset.id, version.version_no)}/{safe_name}"
    upload_id: str | None = None
    if payload.total_chunks > 1:
        upload_id = await storage.create_multipart(
            settings.s3_bucket_datasets, key, payload.content_type
        )

    record = DatasetUpload(
        dataset_version_id=version.id,
        filename=safe_name,
        role=str(payload.role),
        s3_key=key,
        upload_id=upload_id,
        total_chunks=payload.total_chunks,
        received_chunks=[],
        parts_json=[],
    )
    session.add(record)
    await session.flush()
    log.info("dataset.upload_init", key=key, chunks=payload.total_chunks)
    return record


def single_chunk_staging_key(upload: DatasetUpload) -> str:
    """Temporary key where a single-part upload sits until it completes.

    A multipart upload makes the object visible only once it completes; a
    single-part upload used to write the bytes straight to the final key. The
    object of a stored file with the same name was overwritten before completion
    (the old sha and size stayed in the database), cancelling left this
    inconsistency, and the bytes of a cancelled upload stayed in storage. The
    temporary key is under the version prefix: it goes away when the version is deleted.
    """
    head, _, name = upload.s3_key.rpartition("/")
    return f"{head}/.uploads/{upload.id}/{name}"


def _check_upload_open(upload: DatasetUpload) -> None:
    if upload.completed_at is not None:
        raise ConflictError("This upload is already complete.", code="upload_completed")
    if upload.aborted_at is not None:
        raise ConflictError("This upload was cancelled.", code="upload_aborted")


async def _lock_upload(session: AsyncSession, upload: DatasetUpload) -> DatasetUpload:
    """Locks the upload row and refreshes it with its CURRENT state in the database."""
    locked = (
        await session.execute(
            select(DatasetUpload)
            .where(DatasetUpload.id == upload.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    ).scalar_one()
    return locked


async def upload_chunk(
    session: AsyncSession, upload: DatasetUpload, *, chunk_index: int, data: bytes
) -> DatasetUpload:
    """Uploads a part and adds its record ATOMICALLY.

    When parts arrived in parallel, `received_chunks` / `parts_json` used to be
    updated with read-modify-write: all three requests returned 200 but the last
    one overwrote the others and completion failed with `chunks_missing`. Now the
    upload to the object store is done without a lock (parallelism is kept),
    while the record is added under a row lock.
    """
    _check_upload_open(upload)
    total = upload.total_chunks or 1
    if not 1 <= chunk_index <= total:
        raise ValidationError(
            f"chunk_index must be between 1 and {total}.", code="invalid_chunk_index"
        )
    if chunk_index in (upload.received_chunks or []):
        raise ConflictError("This part was already uploaded.", code="chunk_already_received")
    if total > 1 and chunk_index < total and len(data) < MIN_PART_SIZE:
        raise ValidationError(
            "Every part except the last one must be at least 5 MiB.",
            code="chunk_too_small",
            detail={"min_bytes": MIN_PART_SIZE, "received_bytes": len(data)},
        )
    if int(upload.size_bytes or 0) + len(data) > MAX_TOTAL_UPLOAD_BYTES:
        raise ValidationError(
            "The file is too large for a single upload.",
            code="file_too_large",
            detail={"max_bytes": MAX_TOTAL_UPLOAD_BYTES},
        )

    etag: str | None = None
    if total == 1:
        await storage.put_bytes(settings.s3_bucket_datasets, single_chunk_staging_key(upload), data)
    else:
        assert upload.upload_id is not None
        etag = await storage.upload_part(
            settings.s3_bucket_datasets,
            upload.s3_key,
            upload.upload_id,
            chunk_index,
            data,
        )

    locked = await _lock_upload(session, upload)
    _check_upload_open(locked)
    received = list(locked.received_chunks or [])
    if chunk_index in received:
        # The same part arrived in two requests at once. If the content is the same
        # the ETag is too (the part's MD5); the record stays single.
        raise ConflictError("This part was already uploaded.", code="chunk_already_received")
    if etag is not None:
        locked.parts_json = [
            *(locked.parts_json or []),
            {"PartNumber": chunk_index, "ETag": etag},
        ]
    locked.received_chunks = sorted([*received, chunk_index])
    locked.size_bytes = int(locked.size_bytes or 0) + len(data)
    await session.flush()
    return locked


async def complete_upload(
    session: AsyncSession, version: DatasetVersion, upload: DatasetUpload
) -> DatasetFile:
    locked = await _lock_upload(session, upload)
    _check_upload_open(locked)
    total = locked.total_chunks or 1
    if len(locked.received_chunks or []) != total:
        missing = sorted(set(range(1, total + 1)) - set(locked.received_chunks or []))
        raise ConflictError(
            "The upload cannot be completed before all parts are uploaded.",
            code="chunks_missing",
            detail={"missing": missing[:20]},
        )
    _assert_mutable(version)
    if total > 1:
        assert locked.upload_id is not None
        await storage.complete_multipart(
            settings.s3_bucket_datasets,
            locked.s3_key,
            locked.upload_id,
            list(locked.parts_json or []),
        )
    else:
        staged = single_chunk_staging_key(locked)
        # If there is no temporary key the part was uploaded before this change (at the final key).
        if await storage.object_exists(settings.s3_bucket_datasets, staged):
            await storage.copy_object(settings.s3_bucket_datasets, staged, locked.s3_key)
            await storage.delete_object(settings.s3_bucket_datasets, staged)

    # The merged object is NOT LOADED into API memory: the hash is computed by streaming.
    digest, size = await storage.stream_sha256(settings.s3_bucket_datasets, locked.s3_key)

    locked.completed_at = utcnow()
    file_row = await _register_file(
        session,
        version,
        filename=locked.filename,
        s3_key=locked.s3_key,
        size_bytes=size,
        sha256=digest,
        role=locked.role,
    )
    log.info("dataset.upload_complete", key=locked.s3_key, size=size)
    return file_row


async def abort_upload(session: AsyncSession, upload: DatasetUpload) -> None:
    # A completed upload is not cancelled: the file record already exists. The
    # endpoint used to say "cancelled and cleaned up" but left the file in place and
    # wrote both completed and cancelled marks to the record. A second cancel is harmless.
    if upload.completed_at is not None:
        raise ConflictError("This upload is already complete.", code="upload_completed")
    if upload.aborted_at is not None:
        return
    if upload.upload_id:
        await storage.abort_multipart(settings.s3_bucket_datasets, upload.s3_key, upload.upload_id)
    elif upload.received_chunks:
        # Single-part upload: only the temporary object is deleted; the file at the
        # final key (a stored file with the same name, if any) is not touched.
        await storage.delete_object(settings.s3_bucket_datasets, single_chunk_staging_key(upload))
    upload.aborted_at = utcnow()
    await session.flush()


async def upload_single_file(
    session: AsyncSession,
    dataset: Dataset,
    version: DatasetVersion,
    *,
    filename: str,
    role: DatasetFileRole,
    content: bytes,
) -> DatasetFile:
    """Single-step upload for small files."""
    assert_dataset_writable(dataset)
    _assert_mutable(version)
    if len(content) > MAX_SINGLE_UPLOAD_BYTES:
        raise ValidationError(
            "Use a multipart upload for this size.",
            code="file_too_large",
            detail={"max_bytes": MAX_SINGLE_UPLOAD_BYTES},
        )
    safe_name = safe_filename(filename)
    key = f"{version_prefix(dataset.project_id, dataset.id, version.version_no)}/{safe_name}"
    digest = await storage.put_bytes(settings.s3_bucket_datasets, key, content)
    return await _register_file(
        session,
        version,
        filename=safe_name,
        s3_key=key,
        size_bytes=len(content),
        sha256=digest,
        role=str(role),
    )


async def delete_file(
    session: AsyncSession, dataset: Dataset, version: DatasetVersion, file_row: DatasetFile
) -> None:
    """Deletes a file (with its object) from a version that is not ready yet.

    A user who uploaded a wrong file used to have to open a new version.
    Ready (immutable) versions do not change; the manifest belongs to the platform.
    """
    assert_dataset_writable(dataset)
    _assert_mutable(version)
    if file_row.role == str(DatasetFileRole.MANIFEST):
        raise ConflictError(
            "The split manifest belongs to the platform; it cannot be deleted.",
            code="manifest_file",
        )
    others = int(
        (
            await session.execute(
                select(func.count(DatasetFile.id)).where(
                    DatasetFile.dataset_version_id == version.id,
                    DatasetFile.s3_key == file_row.s3_key,
                    DatasetFile.id != file_row.id,
                )
            )
        ).scalar_one()
    )
    if others == 0:
        with contextlib.suppress(Exception):
            await storage.delete_object(settings.s3_bucket_datasets, file_row.s3_key)
    version.size_bytes = max(0, int(version.size_bytes or 0) - int(file_row.size_bytes or 0))
    await session.delete(file_row)
    await session.flush()


# --- Validation trigger ----------------------------------------------------


async def request_validation(
    session: AsyncSession,
    version: DatasetVersion,
    *,
    split_config: SplitConfigIn | None,
    leakage_threshold: float | None,
    dataset: Dataset | None = None,
) -> DatasetVersion:
    if dataset is not None:
        assert_dataset_writable(dataset)
    _assert_mutable(version)
    files = (
        await session.execute(
            select(DatasetFile).where(DatasetFile.dataset_version_id == version.id)
        )
    ).scalars()
    if not list(files):
        raise ValidationError("Upload at least one file first.", code="no_files")

    # The split settings given when the version was created are KEPT if the client
    # does not send them again. `validate {}` used to silently overwrite them with
    # the default (seed 42, 0.8/0.1/0.1).
    stored = dict(version.split_config_json or {})
    stored_threshold = stored.pop("leakage_threshold", None)
    if split_config is not None:
        config = split_config.model_dump()
    else:
        known = {k: v for k, v in stored.items() if k in SplitConfigIn.model_fields}
        try:
            config = SplitConfigIn(**known).model_dump()
        except ValueError:
            # A broken/old record must not fail validation with a 500.
            config = SplitConfigIn().model_dump()
    threshold = (
        leakage_threshold
        if leakage_threshold is not None
        else float(stored_threshold if stored_threshold is not None else 0.8)
    )

    version.status = str(DatasetVersionStatus.VALIDATING)
    version.split_config_json = {**config, "leakage_threshold": threshold}
    await session.flush()
    return version


def validation_is_stale(version: DatasetVersion) -> bool:
    """Is it stuck in the `validating` state (task lost / worker died)?"""
    if version.status != str(DatasetVersionStatus.VALIDATING):
        return False
    changed = version.updated_at or version.created_at
    return changed is None or utcnow() - changed > STALE_VALIDATION_AFTER


async def list_datasets(
    session: AsyncSession,
    *,
    project_id: uuid.UUID | None,
    limit: int,
    offset: int,
    search: str | None = None,
    modality: str | None = None,
    task_type: str | None = None,
    project_ids: list[uuid.UUID] | None = None,
) -> tuple[list[Dataset], int]:
    """`project_ids`: access scope (None = no narrowing, admin only)."""
    stmt = select(Dataset).where(Dataset.archived_at.is_(None))
    count_stmt = select(func.count(Dataset.id)).where(Dataset.archived_at.is_(None))
    if project_id is not None:
        stmt = stmt.where(Dataset.project_id == project_id)
        count_stmt = count_stmt.where(Dataset.project_id == project_id)
    if project_ids is not None:
        stmt = stmt.where(Dataset.project_id.in_(project_ids))
        count_stmt = count_stmt.where(Dataset.project_id.in_(project_ids))
    if modality:
        stmt = stmt.where(Dataset.modality == modality)
        count_stmt = count_stmt.where(Dataset.modality == modality)
    if task_type:
        stmt = stmt.where(Dataset.task_type == task_type)
        count_stmt = count_stmt.where(Dataset.task_type == task_type)
    if search:
        pattern = f"%{search.lower()}%"
        stmt = stmt.where(func.lower(Dataset.name).like(pattern))
        count_stmt = count_stmt.where(func.lower(Dataset.name).like(pattern))

    total = (await session.execute(count_stmt)).scalar_one()
    rows = (
        await session.execute(stmt.order_by(Dataset.created_at.desc()).limit(limit).offset(offset))
    ).scalars()
    return list(rows), int(total)


async def latest_version(session: AsyncSession, dataset_id: uuid.UUID) -> DatasetVersion | None:
    return (
        await session.execute(
            select(DatasetVersion)
            .where(DatasetVersion.dataset_id == dataset_id)
            .order_by(DatasetVersion.version_no.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def version_files(session: AsyncSession, version_id: uuid.UUID) -> list[DatasetFile]:
    # The order is stable: the pipeline, training and preview must read files in the
    # SAME order; `index` in the manifest is written in this order.
    rows = (
        await session.execute(
            select(DatasetFile)
            .where(DatasetFile.dataset_version_id == version_id)
            .order_by(DatasetFile.created_at, DatasetFile.id)
        )
    ).scalars()
    return list(rows)


def presigned_ttl_for(dataset: Dataset) -> int:
    """For `restricted` datasets the download URL lifetime is shorter (Section 13.1)."""
    if dataset.classification == str(DataClassification.RESTRICTED):
        return settings.presigned_url_ttl_restricted_seconds
    return settings.presigned_url_ttl_seconds


async def read_split_manifest(
    session: AsyncSession, version: DatasetVersion
) -> list[dict[str, Any]]:
    """Reads the split manifest written by validation."""
    manifest_file = (
        (
            await session.execute(
                select(DatasetFile).where(
                    DatasetFile.dataset_version_id == version.id,
                    DatasetFile.role == str(DatasetFileRole.MANIFEST),
                )
            )
        )
        .scalars()
        .first()
    )
    if manifest_file is None:
        return []
    content = await storage.get_bytes(settings.s3_bucket_datasets, manifest_file.s3_key)
    return [json.loads(line) for line in split_jsonl_lines(content.decode("utf-8")) if line.strip()]


async def get_or_create_card(session: AsyncSession, dataset: Dataset) -> DatasetCard:
    card = (
        await session.execute(select(DatasetCard).where(DatasetCard.dataset_id == dataset.id))
    ).scalar_one_or_none()
    if card is None:
        card = DatasetCard(dataset_id=dataset.id, generated_markdown="")
        session.add(card)
        await session.flush()
    return card


# --- Row reading (streaming) ---------------------------------------------------


def _parse_line(text: str) -> dict[str, Any] | None:
    line = text.strip()
    if not line:
        return None
    try:
        value = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


async def iter_file_rows(file_row: DatasetFile) -> AsyncGenerator[dict[str, Any], None]:
    """Reads the rows of a data file by STREAMING (with `__line__`).

    For 20 rows the preview used to download and decode the WHOLE file (and every
    media file). This reader can stop early: for the first N rows only as many
    bytes as needed are read. Line numbers are the same as
    `dataset_validation.parse_rows` (splits only on `\\n`).
    Files in JSON array form (not yet normalised) are read in one
    go.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
    buffer = ""
    line_no = 0
    started = False
    chunks = storage.iter_chunks(
        settings.s3_bucket_datasets, file_row.s3_key, chunk_size=1024 * 1024
    )
    async with contextlib.aclosing(chunks):
        async for chunk in chunks:
            buffer += decoder.decode(chunk)
            if not started:
                head = buffer.lstrip()
                if not head:
                    continue
                started = True
                if head.startswith("["):
                    parts = [buffer]
                    async for more in chunks:
                        parts.append(decoder.decode(more))
                    parts.append(decoder.decode(b"", final=True))
                    for array_row in parse_rows("".join(parts).encode("utf-8")).rows:
                        yield array_row
                    return
            buffer = buffer.replace("\r\n", "\n")
            carry = ""
            if buffer.endswith("\r"):
                # A trailing `\r` and the `\n` in the next chunk make a single line break.
                buffer, carry = buffer[:-1], "\r"
            pieces = buffer.replace("\r", "\n").split("\n")
            buffer = pieces.pop() + carry
            for text in pieces:
                line_no += 1
                row = _parse_line(text)
                if row is not None:
                    row["__line__"] = line_no
                    yield row
        buffer += decoder.decode(b"", final=True)
        for text in buffer.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            line_no += 1
            row = _parse_line(text)
            if row is not None:
                row["__line__"] = line_no
                yield row


async def read_version_rows(
    session: AsyncSession, version: DatasetVersion, *, limit: int | None = None
) -> list[dict[str, Any]]:
    """The version's data rows; media assets and the manifest are SKIPPED.

    Creating a labeling project and the tokenisation preview used to download
    every PNG/WAV file and try to decode it as JSONL.
    """
    rows: list[dict[str, Any]] = []
    for file_row in await version_files(session, version.id):
        if not is_data_file(file_row):
            continue
        rows_iter = iter_file_rows(file_row)
        async with contextlib.aclosing(rows_iter):
            async for row in rows_iter:
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    return rows
    return rows


MAX_PREVIEW_CHARS = 10_000


def _truncate(value: Any, depth: int = 0) -> tuple[Any, bool]:
    """Shortens very long texts in the preview (a 2 MB field must not mean a 2 MB response)."""
    if isinstance(value, str):
        if len(value) <= MAX_PREVIEW_CHARS:
            return value, False
        return f"{value[:MAX_PREVIEW_CHARS]}... [+{len(value) - MAX_PREVIEW_CHARS} karakter]", True
    if depth >= 4:
        return value, False
    if isinstance(value, list):
        items = [_truncate(item, depth + 1) for item in value]
        return [item for item, _ in items], any(flag for _, flag in items)
    if isinstance(value, dict):
        pairs = {key: _truncate(item, depth + 1) for key, item in value.items()}
        return (
            {key: item for key, (item, _) in pairs.items()},
            any(flag for _, flag in pairs.values()),
        )
    return value, False


async def preview_rows(
    session: AsyncSession,
    version: DatasetVersion,
    *,
    limit: int,
    split: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """First N rows (a single split if requested) and the total row count.

    - Media assets and the manifest are NOT OPENED: every PNG/WAV used to be
      downloaded and decoded as JSONL (19 s for 240 images).
    - In a ready version files are read by streaming and reading stops once
      enough rows are collected; the total is the row count from validation.
    - The split label is matched by the (file, line) pair in the manifest.
      Matching by line number alone gave the rows of the second file in a
      multi-file version the split of the first file.
    """
    ready = version.status == str(DatasetVersionStatus.READY) and version.row_count is not None
    rows: list[dict[str, Any]] = []
    counted = 0
    stream = iter_rows_with_split(session, version)
    async with contextlib.aclosing(stream):
        async for filename, line, item, row_split in stream:
            counted += 1
            if split and row_split != split:
                continue
            if len(rows) < limit:
                data, truncated = _truncate(item)
                rows.append(
                    {
                        "line": line,
                        "split": row_split,
                        "data": data,
                        "file": filename,
                        "truncated": truncated,
                    }
                )
            if ready and len(rows) >= limit:
                return rows, int(version.row_count or 0)
    return rows, (int(version.row_count or 0) if ready else counted)


async def iter_rows_with_split(
    session: AsyncSession, version: DatasetVersion
) -> AsyncGenerator[tuple[str, int, dict[str, Any], str | None], None]:
    """(file, line, row data, split) - values NOT TRUNCATED, streamed.

    The preview and the query set builder use the same matching. The split label
    is matched by the (file, line) pair in the manifest; matching by line number
    alone gave the rows of the second file in a multi-file version the split of
    the first file.
    """
    by_file_line: dict[tuple[str, int], str] = {}
    by_index: dict[int, str] = {}
    for entry in await read_split_manifest(session, version):
        name = entry.get("split")
        if not isinstance(name, str):
            continue
        if entry.get("file") is not None and entry.get("line") is not None:
            by_file_line[(str(entry["file"]), int(entry["line"]))] = name
        if entry.get("index") is not None:
            by_index[int(entry["index"])] = name

    counted = 0
    for file_row in await version_files(session, version.id):
        if not is_data_file(file_row):
            continue
        rows_iter = iter_file_rows(file_row)
        async with contextlib.aclosing(rows_iter):
            async for item in rows_iter:
                line = int(item.pop("__line__", 0))
                if by_file_line:
                    row_split = by_file_line.get((file_row.filename, line))
                else:
                    # Old manifests have no file; in a ready version every row
                    # is valid, so order = manifest index.
                    row_split = by_index.get(counted)
                counted += 1
                yield file_row.filename, line, item, row_split


# --- Deletion ----------------------------------------------------------------


async def version_references(
    session: AsyncSession, version_ids: list[uuid.UUID]
) -> dict[str, list[dict[str, Any]]]:
    """Records that use this version(s): training, scan, evaluation...

    If data is deleted while one of these exists, the model lineage (what data
    it was trained on, what data it was measured on) breaks permanently.
    """
    from app.models.evaluation import EvaluationSuite
    from app.models.labeling import LabelProject
    from app.models.rag import RagCorpus
    from app.models.sweep import HyperparameterSweep
    from app.models.training import TrainingJob

    if not version_ids:
        return {}
    found: dict[str, list[dict[str, Any]]] = {}
    queries: list[tuple[str, Any, Any]] = [
        ("training_jobs", TrainingJob, TrainingJob.dataset_version_id),
        ("sweeps", HyperparameterSweep, HyperparameterSweep.dataset_version_id),
        ("evaluation_suites", EvaluationSuite, EvaluationSuite.dataset_version_id),
        ("label_projects", LabelProject, LabelProject.source_dataset_version_id),
        ("rag_corpora", RagCorpus, RagCorpus.source_dataset_version_id),
    ]
    for label, model, column in queries:
        # `model` is one of several mapped classes, so the rows are typed loosely.
        rows: list[Any] = list(
            (await session.execute(select(model).where(column.in_(version_ids)).limit(20)))
            .scalars()
            .all()
        )
        if rows:
            found[label] = [{"id": str(row.id), "name": getattr(row, "name", None)} for row in rows]
    # Training runs that use it as an instruction-preservation mix were also trained on this data.
    from app.services.instruction_mix import jobs_using

    mixed = [
        {"id": str(row.id), "name": row.name}
        for row in await jobs_using(session, version_ids)
        if all(item["id"] != str(row.id) for item in found.get("training_jobs", []))
    ]
    if mixed:
        found["training_jobs"] = [*found.get("training_jobs", []), *mixed]
    return found


def _in_use_error(references: dict[str, list[dict[str, Any]]], what: str) -> ConflictError:
    labels = {
        "training_jobs": "training job(s)",
        "sweeps": "hyperparameter sweep(s)",
        "evaluation_suites": "evaluation suite(s)",
        "label_projects": "labeling project(s)",
        "rag_corpora": "RAG corpus(es)",
    }
    summary = ", ".join(f"{len(items)} {labels.get(key, key)}" for key, items in references.items())
    return ConflictError(
        f"{what} in use ({summary}). It cannot be deleted so that the model lineage "
        "(which data it was trained / measured on) stays intact; you can archive the "
        "dataset instead.",
        code="version_in_use",
        detail={"references": references},
    )


async def delete_version(
    session: AsyncSession, dataset: Dataset, version: DatasetVersion
) -> dict[str, Any]:
    """Permanently deletes the version and ALL its objects in MinIO."""
    references = await version_references(session, [version.id])
    if references:
        raise _in_use_error(references, f"Version v{version.version_no} is")
    count = int(
        (
            await session.execute(
                select(func.count(DatasetVersion.id)).where(DatasetVersion.dataset_id == dataset.id)
            )
        ).scalar_one()
    )
    if count <= 1:
        raise ConflictError(
            "The only version of a dataset cannot be deleted; delete the whole dataset.",
            code="last_version",
        )
    uploads = list(
        (
            await session.execute(
                select(DatasetUpload).where(
                    DatasetUpload.dataset_version_id == version.id,
                    DatasetUpload.completed_at.is_(None),
                    DatasetUpload.aborted_at.is_(None),
                )
            )
        ).scalars()
    )
    for upload in uploads:
        if upload.upload_id:
            await storage.abort_multipart(
                settings.s3_bucket_datasets, upload.s3_key, upload.upload_id
            )
    freed = int(version.size_bytes or 0)
    version_id = version.id
    prefix = version_object_prefix(dataset, version)
    # Records first: a constraint violation is caught before objects are deleted. If
    # the record is deleted and the object stays, that is a leak; the reverse (record
    # exists, file missing) means a version that looks "ready" but blows up in training.
    await session.execute(delete(DatasetFile).where(DatasetFile.dataset_version_id == version_id))
    await session.execute(
        delete(DatasetUpload).where(DatasetUpload.dataset_version_id == version_id)
    )
    await session.execute(delete(DatasetVersion).where(DatasetVersion.id == version_id))
    session.expunge(version)
    await session.flush()
    removed = await _delete_objects(prefix)
    log.info("dataset.version_deleted", version_id=str(version_id), objects=removed)
    return {"objects_removed": removed, "freed_bytes": freed}


async def _delete_objects(prefix: str) -> int:
    try:
        return await storage.delete_prefix(settings.s3_bucket_datasets, prefix)
    except Exception as exc:
        log.warning("dataset.object_cleanup_failed", prefix=prefix, error=str(exc)[:200])
        return 0


async def delete_dataset(session: AsyncSession, dataset: Dataset) -> dict[str, Any]:
    """Permanently deletes the dataset with ALL its versions and objects.

    Archiving does not delete data (does not give storage back). Permanent deletion
    is possible if no version was used in a training run/evaluation.
    """
    version_ids = list(
        (
            await session.execute(
                select(DatasetVersion.id).where(DatasetVersion.dataset_id == dataset.id)
            )
        ).scalars()
    )
    references = await version_references(session, version_ids)
    if references:
        raise _in_use_error(references, f"The versions of the '{dataset.name}' dataset are")
    for upload in (
        await session.execute(
            select(DatasetUpload).where(
                DatasetUpload.dataset_version_id.in_(version_ids or [uuid.uuid4()]),
                DatasetUpload.completed_at.is_(None),
                DatasetUpload.aborted_at.is_(None),
            )
        )
    ).scalars():
        if upload.upload_id:
            await storage.abort_multipart(
                settings.s3_bucket_datasets, upload.s3_key, upload.upload_id
            )
    freed = int(
        (
            await session.execute(
                select(func.coalesce(func.sum(DatasetVersion.size_bytes), 0)).where(
                    DatasetVersion.dataset_id == dataset.id
                )
            )
        ).scalar_one()
    )
    dataset_id = dataset.id
    prefix = dataset_object_prefix(dataset)
    if version_ids:
        await session.execute(
            delete(DatasetFile).where(DatasetFile.dataset_version_id.in_(version_ids))
        )
        await session.execute(
            delete(DatasetUpload).where(DatasetUpload.dataset_version_id.in_(version_ids))
        )
        await session.execute(delete(DatasetVersion).where(DatasetVersion.dataset_id == dataset_id))
    await session.execute(delete(DatasetCard).where(DatasetCard.dataset_id == dataset_id))
    await session.execute(delete(Dataset).where(Dataset.id == dataset_id))
    session.expunge(dataset)
    await session.flush()
    removed = await _delete_objects(prefix)
    log.info("dataset.deleted", dataset_id=str(dataset_id), objects=removed)
    return {
        "objects_removed": removed,
        "freed_bytes": freed,
        "versions_removed": len(version_ids),
    }


# --- Version diff --------------------------------------------------------------


MAX_DIFF_EXAMPLES = 5


def _manifest_index(
    manifest: list[dict[str, Any]],
) -> tuple[Counter[str], dict[str, str], dict[str, dict[str, Any]]]:
    keys: Counter[str] = Counter()
    split_by_key: dict[str, str] = {}
    entry_by_key: dict[str, dict[str, Any]] = {}
    for entry in manifest:
        key = str(entry.get("key"))
        keys[key] += 1
        split_by_key.setdefault(key, str(entry.get("split")))
        entry_by_key.setdefault(key, entry)
    return keys, split_by_key, entry_by_key


async def _rows_for_entries(
    session: AsyncSession, version: DatasetVersion, entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Reads the rows (file + line no) that the manifest entries point to."""
    wanted_by_file: dict[str, set[int]] = {}
    wanted_by_index: set[int] = set()
    for entry in entries:
        if entry.get("file"):
            wanted_by_file.setdefault(str(entry["file"]), set()).add(int(entry.get("line") or 0))
        else:
            wanted_by_index.add(int(entry.get("index") or 0))
    found: list[dict[str, Any]] = []
    index = 0
    for file_row in await version_files(session, version.id):
        if not is_data_file(file_row):
            continue
        lines = wanted_by_file.get(file_row.filename, set())
        if not lines and not wanted_by_index:
            continue
        rows_iter = iter_file_rows(file_row)
        async with contextlib.aclosing(rows_iter):
            async for row in rows_iter:
                line = int(row.pop("__line__", 0))
                if line in lines or index in wanted_by_index:
                    found.append({"file": file_row.filename, "line": line, "data": row})
                index += 1
                if len(found) >= len(entries):
                    return found
    return found


async def diff_versions(
    session: AsyncSession, base: DatasetVersion, target: DatasetVersion
) -> dict[str, Any]:
    """Diff between two ready versions: added/removed/common rows, split shift.

    Rows are matched by content key (`row_key`); a difference in row order does
    not count as a "change". If a field of a row changed, the old form shows
    as "removed" and the new form as "added".
    """
    for version in (base, target):
        if version.status != str(DatasetVersionStatus.READY):
            raise ConflictError(
                f"v{version.version_no} is not ready; the diff is only computed between "
                "validated versions.",
                code="version_not_ready",
            )
    base_keys, base_split, base_entries = _manifest_index(await read_split_manifest(session, base))
    target_keys, target_split, target_entries = _manifest_index(
        await read_split_manifest(session, target)
    )
    added = target_keys - base_keys
    removed = base_keys - target_keys
    common = target_keys & base_keys

    transitions: Counter[str] = Counter()
    for key in common:
        before, after = base_split.get(key), target_split.get(key)
        if before != after:
            transitions[f"{before}->{after}"] += common[key]

    def _split_counts(version: DatasetVersion) -> dict[str, int]:
        split = (version.stats_json or {}).get("split") or {}
        return {str(k): int(v) for k, v in (split.get("counts") or {}).items()}

    def _labels(version: DatasetVersion) -> dict[str, int]:
        aggregate = (version.stats_json or {}).get("aggregate") or {}
        distribution = aggregate.get("label_distribution") or {}
        return {str(k): int(v) for k, v in distribution.items()}

    base_labels, target_labels = _labels(base), _labels(target)
    label_delta = {
        label: target_labels.get(label, 0) - base_labels.get(label, 0)
        for label in sorted(set(base_labels) | set(target_labels))
        if target_labels.get(label, 0) != base_labels.get(label, 0)
    }

    added_examples = await _rows_for_entries(
        session, target, [target_entries[k] for k in list(added)[:MAX_DIFF_EXAMPLES]]
    )
    removed_examples = await _rows_for_entries(
        session, base, [base_entries[k] for k in list(removed)[:MAX_DIFF_EXAMPLES]]
    )
    return {
        "base": {
            "id": str(base.id),
            "version_no": base.version_no,
            "row_count": base.row_count,
            "content_hash": base.content_hash,
            "split_counts": _split_counts(base),
        },
        "target": {
            "id": str(target.id),
            "version_no": target.version_no,
            "row_count": target.row_count,
            "content_hash": target.content_hash,
            "split_counts": _split_counts(target),
        },
        "identical_content": bool(base.content_hash) and base.content_hash == target.content_hash,
        "added_rows": sum(added.values()),
        "removed_rows": sum(removed.values()),
        "unchanged_rows": sum(common.values()),
        "split_changes": {
            "moved_rows": sum(transitions.values()),
            "transitions": dict(transitions.most_common()),
        },
        "label_distribution_delta": label_delta,
        "examples": {"added": added_examples, "removed": removed_examples},
    }
