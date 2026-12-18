"""Export jobs (Section 9)."""

from __future__ import annotations

import re
import uuid
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import (
    Allow,
    CurrentUser,
    DbSession,
    client_ip,
    get_project_for_user,
    require_project_permission,
    resolve_project_scope,
)
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.base import utcnow
from app.models.enums import ExportStatus, ExportTarget
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Artifact, ExportJob
from app.schemas.common import DeleteConfirmation, MessageResponse, Page
from app.schemas.model import ExportCreate, ExportJobDetail, ExportJobOut, FileNode
from app.services import exports as service
from app.services import hub_publish, retention
from app.services.audit import AuditAction, record_audit
from app.services.queue import enqueue
from app.services.retention import EXTERNAL_BUCKET

router = APIRouter(prefix="/exports", tags=["exports"])

# Directory outputs (adapter, merged model) are represented in the object store
# by a `_manifest.json`; they cannot be downloaded as a single file.
_MANIFEST_SUFFIX = "/_manifest.json"

# --- Host paths in log text -----------------------------------------------
#
# With the `local-process` provider the export runs on the host and the log
# lines carry absolute host paths: the user's home directory, the repo location,
# where llama.cpp and the virtual environment are (`/Users/<name>/Desktop/.../volumes/
# workspaces/export-<id>/output/merged`). These must not leak into the UI or out of
# the audit; they also tell the reader nothing. When the server responds:
#   - the job's workspace (host or container `/workspace`) -> `<workspace>`
#   - a path under `site-packages` -> `<site-packages>/package/file.py`
#   - remaining absolute paths -> only the file name
# The cleanup is done ON READ so that old records are covered too.
_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
# If the path is not the continuation of a word, a URL (`http://`) or another path.
_PATH_START = r"(?<![\w/.:~<>@-])"
_SEGMENT = r"[^\s/'\"(),:;<>`]+"
_WORKSPACE_RE = re.compile(
    rf"{_PATH_START}/(?:{_SEGMENT}/)*(?:export|eval|rag)-{_UUID}(?:-\w+)?(?=/|\b|$)"
)
_CONTAINER_WORKSPACE_RE = re.compile(rf"{_PATH_START}/workspace(?=/|\s|$|['\"),:;])")
_SITE_PACKAGES_RE = re.compile(rf"{_PATH_START}/(?:{_SEGMENT}/)*site-packages(?=/)")
_ABSOLUTE_PATH_RE = re.compile(rf"{_PATH_START}/(?:{_SEGMENT}/)+({_SEGMENT})")


def scrub_host_paths(text: str | None) -> str | None:
    """Make absolute host paths in log/error text relative and labeled."""
    if not text:
        return text
    cleaned = _WORKSPACE_RE.sub("<workspace>", text)
    cleaned = _CONTAINER_WORKSPACE_RE.sub("<workspace>", cleaned)
    cleaned = _SITE_PACKAGES_RE.sub("<site-packages>", cleaned)
    return _ABSOLUTE_PATH_RE.sub(r"\1", cleaned)


class ExportDownload(BaseModel):
    """The main file that can be downloaded directly from the list."""

    name: str
    path: str
    bucket: str
    size_bytes: int
    artifact_type: str | None = None


class ExportListItem(ExportJobOut):
    """List row: "model name vN" instead of a hash, and download info.

    The list used to give only the version id; the user tried to work out from a
    UUID which model the export belonged to.
    """

    model_name: str | None = None
    version_no: int | None = None
    base_model_ref: str | None = None
    artifact_count: int = 0
    total_size_bytes: int = 0
    download: ExportDownload | None = None
    directory_artifacts: int = 0


async def _enrich(session: DbSession, jobs: list[ExportJob]) -> list[ExportListItem]:
    """Read model names and outputs for the jobs on the page in ONE go (no N+1)."""
    items = [ExportListItem.model_validate(job) for job in jobs]
    if not jobs:
        return items
    version_ids = {job.model_version_id for job in jobs if job.model_version_id is not None}
    names: dict[uuid.UUID, tuple[str, int, str | None]] = {}
    for version_id, model_name, version_no, hf_id, key in (
        await session.execute(
            select(
                ModelVersion.id,
                FineTunedModel.name,
                ModelVersion.version_no,
                BaseModelCatalog.hf_id,
                BaseModelCatalog.key,
            )
            .join(FineTunedModel, FineTunedModel.id == ModelVersion.fine_tuned_model_id)
            .outerjoin(BaseModelCatalog, BaseModelCatalog.id == FineTunedModel.base_model_id)
            .where(ModelVersion.id.in_(version_ids))
        )
    ).all():
        names[version_id] = (model_name, version_no, hf_id or key)
    # Export from a base model (untrained): name from the catalog entry, no version.
    base_names: dict[uuid.UUID, tuple[str, str | None]] = {}
    base_ids = {job.base_model_id for job in jobs if job.base_model_id is not None}
    if base_ids:
        for base_id, display_name, hf_id, key in (
            await session.execute(
                select(
                    BaseModelCatalog.id,
                    BaseModelCatalog.display_name,
                    BaseModelCatalog.hf_id,
                    BaseModelCatalog.key,
                ).where(BaseModelCatalog.id.in_(base_ids))
            )
        ).all():
            base_names[base_id] = (display_name, hf_id or key)
    artifacts: dict[uuid.UUID, list[Artifact]] = {}
    for artifact in (
        await session.execute(
            select(Artifact)
            .where(Artifact.export_job_id.in_([job.id for job in jobs]))
            .order_by(Artifact.created_at)
        )
    ).scalars():
        if artifact.export_job_id is not None:
            artifacts.setdefault(artifact.export_job_id, []).append(artifact)
    for item in items:
        item.error_message = scrub_host_paths(item.error_message)
        name = names.get(item.model_version_id) if item.model_version_id else None
        if name is not None:
            item.model_name, item.version_no, item.base_model_ref = name
        base_name = base_names.get(item.base_model_id) if item.base_model_id else None
        if base_name is not None:
            item.model_name, item.base_model_ref = base_name
        produced = artifacts.get(item.id, [])
        item.artifact_count = len(produced)
        # The record of an outside publish (Hub) takes no disk space and cannot be downloaded.
        stored = [a for a in produced if a.bucket != EXTERNAL_BUCKET]
        item.total_size_bytes = sum(a.size_bytes for a in stored)
        files = [a for a in stored if not a.s3_key.endswith(_MANIFEST_SUFFIX)]
        item.directory_artifacts = len(stored) - len(files)
        if files:
            # The largest file is the main output (GGUF, zip); side files such as the
            # Modelfile are listed in the details.
            main = max(files, key=lambda a: a.size_bytes)
            item.download = ExportDownload(
                name=main.name,
                path=main.s3_key,
                bucket=main.bucket,
                size_bytes=main.size_bytes,
                artifact_type=main.type,
            )
    return items


@router.get("/targets", summary="Supported export targets", dependencies=[Allow("authenticated")])
async def list_targets(_user: CurrentUser) -> list[dict[str, object]]:
    """Also return whether each target can run on this install.

    An `available: false` target is rejected at creation time (e.g. vLLM validation
    cannot run on a host without CUDA); the UI can show this up front.
    """
    items = _target_catalog()
    for item in items:
        supported, reason = service.host_support(ExportTarget(str(item["target"])))
        item["available"] = supported
        item["unavailable_reason"] = reason
    return items


def _target_catalog() -> list[dict[str, object]]:
    return [
        {
            "target": str(ExportTarget.ADAPTER_ONLY),
            "name": "Adapter only",
            "description": "LoRA weights + adapter_config.json + README.",
            "requires_gpu": False,
            "options": {},
        },
        {
            "target": str(ExportTarget.MERGED_SAFETENSORS),
            "name": "Merged safetensors",
            "description": (
                "Model merged with merge_and_unload(); tokenizer, "
                "config.json and generation_config.json included in full."
            ),
            "requires_gpu": True,
            "options": {"dtype": ["bfloat16", "float16"]},
        },
        {
            "target": str(ExportTarget.GGUF),
            "name": "GGUF (llama.cpp)",
            "description": (
                "convert_hf_to_gguf.py + quantize. Each quantization is a separate artifact."
            ),
            "requires_gpu": False,
            "options": {
                "quantizations": service.GGUF_QUANTIZATIONS,
                "all_quantizations": service.GGUF_EXPORT_KEYS,
                "imatrix_required": sorted(service.GGUF_IMATRIX_REQUIRED),
                "outtypes": list(service.GGUF_OUTTYPES),
                "from_base_model": True,
            },
        },
        {
            "target": str(ExportTarget.VLLM_READY),
            "name": "vLLM-ready",
            "description": "Merged HF format + a check that vLLM can load it.",
            "requires_gpu": True,
            "options": {"max_model_len": "int"},
        },
        {
            "target": str(ExportTarget.OLLAMA_MODELFILE),
            "name": "Ollama Modelfile",
            "description": "Modelfile produced together with GGUF (depends on the gguf target).",
            "requires_gpu": False,
            "options": {"quantizations": service.GGUF_QUANTIZATIONS},
        },
        {
            "target": str(ExportTarget.BUNDLE_ZIP),
            "name": "Bundled archive (zip)",
            "description": (
                "Weights, model card, metrics and a sha256 list in a single "
                "zip. Needs no adapter, causal LM or GPU: works for the "
                "output of EVERY template."
            ),
            "requires_gpu": False,
            "options": {},
        },
        {
            "target": str(ExportTarget.HF_HUB),
            "name": "Publish to Hugging Face Hub",
            "description": (
                "Uploads the weights and the model card to Hugging Face Hub. "
                "The only target that leaves the network; the repository is PRIVATE by default."
            ),
            "requires_gpu": False,
            "options": {
                "repo_id": "string",
                "source": list(hub_publish.PUBLISH_SOURCES),
                "private": "bool",
                "create_pr": "bool",
            },
        },
    ]


@router.get(
    "/publish-readiness/{version_id}",
    summary="Can this version be published to Hugging Face Hub?",
    dependencies=[Allow("project:read")],
)
async def publish_readiness(
    version_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> dict[str, object]:
    """Show the publishing gate IN ADVANCE.

    The user sees what is missing as soon as the form opens, not after typing the
    repo name and submitting.
    """
    from app.services.registry import project_id_for_version

    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model version not found.")
    # The license, compliance file gaps and export history are the project's
    # information (BUG-evalexp-6: there was no access check).
    await get_project_for_user(session, await project_id_for_version(session, version), user)
    readiness = await service.publish_readiness(session, version)
    return readiness.to_dict()


@router.post(
    "",
    response_model=ExportJobOut,
    status_code=201,
    summary="Start an export",
    dependencies=[Allow("export:run")],
)
async def create_export(
    payload: ExportCreate, request: Request, session: DbSession, user: CurrentUser
) -> ExportJobOut:
    from app.services.registry import get_version, project_id_for_version

    if payload.base_model_id is not None:
        return await _create_base_model_export(payload, request, session, user)
    assert payload.model_version_id is not None  # ExportCreate: exactly one source
    version = await get_version(session, payload.model_version_id)
    project_id = await project_id_for_version(session, version)
    await get_project_for_user(session, project_id, user)

    if payload.target == ExportTarget.HF_HUB:
        await _assert_may_publish(session, project_id, user, request)

    job = await service.create_export_job(
        session,
        model_version_id=payload.model_version_id,
        target=payload.target,
        config=payload.config,
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.EXPORT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=job.id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"target": job.target, "config": job.config_json},
    )
    await session.commit()
    await enqueue("run_export_job", str(job.id), queue=service.queue_for_target(payload.target))
    return ExportJobOut.model_validate(job)


async def _assert_may_publish(
    session: DbSession, project_id: uuid.UUID, user: CurrentUser, request: Request
) -> None:
    """Hub publish: going outside cannot be undone (same rule for versions and base models)."""
    from app.models.identity import Project
    from app.services import approvals

    # If the rule is on, it needs four eyes (a request is opened).
    if await approvals.project_requires_approval(session, project_id):
        raise approvals.two_person_error(approvals.PUBLISH)
    # Publishing to the Hub needs `export:publish` (maintainer, owner, admin).
    project = await session.get(Project, project_id)
    assert project is not None
    await require_project_permission(session, user, project, "export:publish", request=request)


async def _create_base_model_export(
    payload: ExportCreate, request: Request, session: DbSession, user: CurrentUser
) -> ExportJobOut:
    """Converts a catalog base model to GGUF without training; job saved in the given project."""
    assert payload.base_model_id is not None and payload.project_id is not None
    await get_project_for_user(session, payload.project_id, user)
    if payload.target == ExportTarget.HF_HUB:
        await _assert_may_publish(session, payload.project_id, user, request)
    job = await service.create_base_model_export_job(
        session,
        base_model_id=payload.base_model_id,
        project_id=payload.project_id,
        target=payload.target,
        config=payload.config,
        user_id=user.id,
    )
    await record_audit(
        session,
        action=AuditAction.EXPORT_CREATE,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=job.id,
        project_id=payload.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "target": job.target,
            "base_model_id": str(payload.base_model_id),
            "config": job.config_json,
        },
    )
    await session.commit()
    await enqueue("run_export_job", str(job.id), queue=service.queue_for_target(payload.target))
    return ExportJobOut.model_validate(job)


@router.get(
    "",
    response_model=Page[ExportListItem],
    summary="List exports",
    dependencies=[Allow("project:read")],
)
async def list_exports(
    session: DbSession,
    user: CurrentUser,
    project_id: uuid.UUID | None = Query(default=None),
    model_version_id: uuid.UUID | None = Query(default=None),
    status: list[str] | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Page[ExportListItem]:
    scope = await resolve_project_scope(session, user, project_id)
    rows, total = await service.list_exports(
        session,
        project_id=project_id,
        model_version_id=model_version_id,
        status=status,
        limit=limit,
        offset=offset,
        project_ids=scope,
    )
    return Page(
        items=await _enrich(session, list(rows)),
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/{export_id}",
    response_model=ExportJobDetail,
    summary="Export detail",
    dependencies=[Allow("project:read")],
)
async def get_export(
    export_id: uuid.UUID, session: DbSession, user: CurrentUser
) -> ExportJobDetail:
    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    detail = ExportJobDetail.model_validate(job)
    detail.log_tail = scrub_host_paths(detail.log_tail)
    detail.error_message = scrub_host_paths(detail.error_message)
    artifacts = (
        await session.execute(select(Artifact).where(Artifact.export_job_id == export_id))
    ).scalars()
    detail.artifacts = [
        FileNode(
            name=a.name,
            path=a.s3_key,
            size_bytes=a.size_bytes,
            sha256=a.sha256,
            created_at=a.created_at,
            artifact_id=a.id,
            artifact_type=a.type,
            bucket=a.bucket,
        )
        for a in artifacts
    ]
    return detail


@router.get(
    "/{export_id}/hub-card-draft",
    summary="Model card draft for a finished GGUF series (publish dialog)",
    dependencies=[Allow("project:read")],
)
async def hub_card_draft(
    export_id: uuid.UUID,
    session: DbSession,
    user: CurrentUser,
    repo_id: str = Query(default="", max_length=200),
    append: bool = Query(
        default=False,
        description="A series published in parts: also list the files already in the repository.",
    ),
) -> dict[str, str]:
    """Source, file table, quality measurement, imatrix and usage; the license section
    is completed by the publisher according to the base model's terms."""
    from app.services import hub_publish, hub_series
    from app.services.gguf_card import draft_card

    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    repo = repo_id.strip() or None
    existing = None
    if append and repo is not None:
        try:
            repo = hub_publish.validate_repo_id(repo)
        except hub_publish.PublishConfigError as exc:
            raise ValidationError(str(exc), code=exc.code, detail=exc.detail) from exc
        existing = await hub_series.existing_series(repo)
    return {"markdown": await draft_card(session, job, repo_id=repo, existing=existing)}


@router.get(
    "/{export_id}/download-url",
    summary="Time-limited download URL and download command for an export output",
    dependencies=[Allow("project:read")],
)
async def export_download_url(
    export_id: uuid.UUID,
    request: Request,
    session: DbSession,
    user: CurrentUser,
    path: str = Query(max_length=600),
) -> dict[str, Any]:
    """Files of an export from a base model (untrained): it has no version, so
    `model-versions/{id}/download-url` cannot be used. The path can ONLY be an
    artifact this export recorded (no URL is made for another job's object)."""
    from app.core.config import settings
    from app.services import storage

    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    artifact = (
        await session.execute(
            select(Artifact).where(
                Artifact.export_job_id == job.id,
                Artifact.s3_key == path,
                Artifact.bucket == settings.s3_bucket_exports,
            )
        )
    ).scalar_one_or_none()
    if artifact is None:
        raise NotFoundError("The file does not belong to this export.", code="file_not_in_export")
    head = await storage.head_object(artifact.bucket, path)
    if head is None:
        raise NotFoundError("File not found.")
    size = int(head.get("ContentLength", 0))
    filename = path.rsplit("/", 1)[-1]
    url = await storage.presigned_get_url(artifact.bucket, path, filename=filename)
    await record_audit(
        session,
        action=AuditAction.DOWNLOAD_URL,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_file",
        object_id=job.id,
        project_id=job.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"path": path, "size_bytes": size},
    )
    return {
        "url": url,
        "expires_in": settings.presigned_url_ttl_seconds,
        "filename": filename,
        "size_bytes": size,
        "large_file_warning": size > 2 * 1024**3,
        "curl": f'curl -L -o "{filename}" "{url}"',
        "wget": f'wget -O "{filename}" "{url}"',
    }


@router.post(
    "/{export_id}/cancel",
    response_model=MessageResponse,
    summary="Cancel an export",
    dependencies=[Allow("export:run", archived_ok=True)],
)
async def cancel_export(
    export_id: uuid.UUID, request: Request, session: DbSession, user: CurrentUser
) -> MessageResponse:
    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    if job.status in {
        str(ExportStatus.COMPLETED),
        str(ExportStatus.FAILED),
        str(ExportStatus.CANCELLED),
    }:
        raise ConflictError("The export has already finished.", code="export_terminal")
    job.cancel_requested_at = utcnow()
    running = job.status != str(ExportStatus.QUEUED)
    if not running:
        job.status = str(ExportStatus.CANCELLED)
        job.stage = "cancelled"
        job.finished_at = utcnow()
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.EXPORT_CANCEL,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=export_id,
        project_id=job.project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={"was_running": running},
    )
    return MessageResponse(
        message=(
            "Cancel request received; the running container is being stopped and "
            "partial outputs will be deleted."
            if running
            else "The queued export was cancelled."
        )
    )


class ExportDeletion(BaseModel):
    message: str
    objects_removed: int
    freed_bytes: int
    artifacts_removed: int


def export_confirmation_name(job: ExportJob) -> str:
    """Confirmation text: target + the first 8 characters of the id (e.g. `gguf-1a2b3c4d`)."""
    return f"{job.target}-{str(job.id)[:8]}"


@router.post(
    "/{export_id}/delete",
    response_model=ExportDeletion,
    summary="Permanently delete an export and its outputs (requires name confirmation)",
    dependencies=[Allow("export:delete", archived_ok=True)],
)
async def delete_export(
    export_id: uuid.UUID,
    payload: DeleteConfirmation,
    request: Request,
    session: DbSession,
    user: CurrentUser,
) -> ExportDeletion:
    """Outputs in MinIO and artifact records are deleted; this is audited.

    A running (queued/preparing/running) export cannot be deleted: cancel it
    first. An export that is the source of another active publish cannot be
    deleted either. The record of a publish to the Hugging Face Hub is not
    deleted: the trace of weights that went outside must not be lost (the repo
    is deleted from the Hub separately).
    """
    job = await service.get_export(session, export_id)
    await get_project_for_user(session, job.project_id, user)
    expected = export_confirmation_name(job)
    if payload.confirm_name != expected:
        raise ValidationError(
            f"To confirm, you must type '{expected}'.",
            code="confirmation_mismatch",
            detail={"expected": expected},
        )
    if job.status in {
        str(ExportStatus.QUEUED),
        str(ExportStatus.PREPARING),
        str(ExportStatus.RUNNING),
    }:
        raise ConflictError(
            "A running export cannot be deleted; cancel it first.", code="export_running"
        )
    if job.target == str(ExportTarget.HF_HUB) and job.status == str(ExportStatus.COMPLETED):
        raise ConflictError(
            "The record of a publish to Hugging Face Hub cannot be deleted: the weights left "
            "the network and this record is their only trace. You can delete the "
            "repository on the Hub.",
            code="publication_record_protected",
        )
    await service.assert_export_not_in_use(session, job)
    target, version_id, project_id = job.target, job.model_version_id, job.project_id
    base_model_id = job.base_model_id
    result = await retention.purge_export_outputs(session, job)
    await session.delete(job)
    await session.flush()
    await record_audit(
        session,
        action=AuditAction.EXPORT_DELETE,
        user_id=user.id,
        actor_email=user.email,
        object_type="export_job",
        object_id=export_id,
        project_id=project_id,
        ip=client_ip(request),
        user_agent=request.headers.get("user-agent"),
        detail={
            "target": target,
            "model_version_id": str(version_id) if version_id else None,
            "base_model_id": str(base_model_id) if base_model_id else None,
            "reason": payload.reason,
            **result,
        },
    )
    return ExportDeletion(
        message=(
            "Export and its outputs deleted. The object store may free the disk with a "
            "delay; free space may not grow right away."
        ),
        objects_removed=int(result["objects_removed"]),
        freed_bytes=int(result["freed_bytes"]),
        artifacts_removed=int(result["artifacts_removed"]),
    )
