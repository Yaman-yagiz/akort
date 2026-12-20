"""Export jobs (Section 9).

There is NO serving; the model is exported and downloaded. Export is a separate
job type, goes into the queue and does not block the API.

Queue choice: CPU-heavy steps run on the `cpu` queue; the `merge` step, which
needs VRAM, runs on the `gpu` queue (Section 2.3).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.models.dataset import Dataset, DatasetVersion
from app.models.enums import DatasetVersionStatus, ExportStatus, ExportTarget
from app.models.model import BaseModelCatalog, FineTunedModel, ModelVersion
from app.models.outputs import Artifact, Checkpoint, ExportJob
from app.models.training import TrainingJob, TrainingRun
from app.services import hf_import, hub_publish
from app.services.credentials import hf_publish_token_configured
from app.services.quantization import GGUF_KEYS
from app.services.queue import QUEUE_CPU, QUEUE_GPU, container_queue
from app.services.retention import export_output_prefix

log = get_logger(__name__)

# These targets need VRAM (merge_and_unload, vLLM dry-run load).
GPU_TARGETS = {ExportTarget.MERGED_SAFETENSORS, ExportTarget.VLLM_READY}

# Types offered by default in the export window of a trained model.
GGUF_QUANTIZATIONS = ["F16", "Q8_0", "Q5_K_M", "Q4_K_M"]
# All selectable types: the llama.cpp types in the capacity list. F32 is only an
# intermediate format; the ternary TQ types only make sense for ternary-trained models.
GGUF_EXPORT_KEYS = [key for key in GGUF_KEYS if key not in {"F32", "TQ1_0", "TQ2_0"}]
# llama-quantize refuses to produce these without an importance matrix (imatrix).
GGUF_IMATRIX_REQUIRED = frozenset({"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"})
# Intermediate file of the conversion. Base models are published in BF16 (F16 can
# overflow); a model with an adapter merged on the CPU is already float16.
GGUF_OUTTYPES = ("bf16", "f16")
# Name of the produced files: `<prefix>-Q4_K_M.gguf`.
GGUF_FILE_PREFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
# imatrix and evaluation text: number and size of the chunks read from the dataset.
TEXT_SOURCE_DEFAULTS = {
    "imatrix": {"chunks": 200, "context": 512},
    "evaluation": {"chunks": 40, "context": 512},
}
CAUSAL_LM_TASKS = frozenset({"llm-sft", "llm-preference", "llm-pretrain"})
# Catalog rows that are served and converted but not trained (services/hf_import).
INFERENCE_ONLY_TASK = "inference"

EXPORT_IMAGES = {
    ExportTarget.ADAPTER_ONLY: "akort/export-merge:1",
    ExportTarget.MERGED_SAFETENSORS: "akort/export-merge:1",
    ExportTarget.GGUF: "akort/export-gguf:1",
    ExportTarget.VLLM_READY: "akort/export-vllm-check:1",
    ExportTarget.OLLAMA_MODELFILE: "akort/export-gguf:1",
    ExportTarget.HF_HUB: "akort/export-hf-hub:1",
    # The merge image is enough: packaging only copies files, hashes and
    # zips. A new image means a new Dockerfile to maintain.
    ExportTarget.BUNDLE_ZIP: "akort/export-merge:1",
}


def export_environment(target: ExportTarget) -> dict[str, str]:
    """Target-specific environment variables; they go to the container and the host process.

    Hub publish: the number of Xet upload connections is pinned (HUB_UPLOAD_CONCURRENCY,
    0 = hf_xet sets it itself). The variable name is the same in hf_xet 1.6 and 1.8.
    """
    if target == ExportTarget.HF_HUB and settings.hub_upload_concurrency > 0:
        return {"HF_XET_FIXED_UPLOAD_CONCURRENCY": str(settings.hub_upload_concurrency)}
    return {}


def queue_for_target(target: ExportTarget) -> str:
    return QUEUE_GPU if target in GPU_TARGETS else container_queue(QUEUE_CPU)


# Export targets that REQUIRE the adapter. `adapter-only` packages the adapter
# itself; `merged-safetensors` (and the ones that depend on it) merges the adapter
# into the base model. Neither can be done on the output of a template that
# produces a full model.
# Targets that depend on llama.cpp. On the container path llama.cpp comes with the
# image; on the `local-process` path its location on the host must be configured.
LLAMA_CPP_TARGETS = frozenset(
    {
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
    }
)


def assert_llama_cpp_available(target: ExportTarget) -> None:
    """Make sure we know where llama.cpp is before GGUF is queued.

    Previously these targets could not run on the host path at all. Now they
    can, but WHERE llama.cpp lives depends on the machine and cannot be
    guessed. If it is not configured the job is not queued; the user learns
    what to do here, not in the container log.
    """
    if target not in LLAMA_CPP_TARGETS:
        return
    if settings.compute_provider != "local-process":
        # On the container path llama.cpp is inside the image.
        return
    directory = (settings.llama_cpp_dir or "").strip()
    binary = (settings.llama_quantize or "").strip()
    missing = [
        name
        for name, value in (("LLAMA_CPP_DIR", directory), ("LLAMA_QUANTIZE", binary))
        if not value
    ]
    if missing:
        raise ValidationError(
            f"The '{target}' target needs llama.cpp. When running on the host these "
            f"settings must be defined: {', '.join(missing)}. "
            "Setup: brew install llama.cpp and clone the llama.cpp repository.",
            code="llama_cpp_not_configured",
            detail={"target": str(target), "missing": missing},
        )
    # Whether the path REALLY exists CANNOT BE VERIFIED here: this code runs in
    # the API container, while the paths belong to the host. The existence check
    # is done in the `local_process` provider, i.e. on the host.


# Why targets cannot run on the host path (local-process). A target without a
# mapping used to be queued with 201 and then fail at launch with
# `launch_failed`; GGUF had a gate at creation time, vLLM did not.
HOST_UNSUPPORTED_REASONS: dict[ExportTarget, str] = {
    ExportTarget.VLLM_READY: (
        "The vLLM loadability check needs CUDA; this installation runs exports on "
        "the host (local-process). Use the 'merged-safetensors' target for a merged "
        "model and run the vLLM check on a machine with CUDA."
    ),
}


def export_template_key(target: ExportTarget) -> str:
    return f"export-{target}"


def host_support(target: ExportTarget) -> tuple[bool, str | None]:
    """Can the target run in this installation (provider)? (yes/no, reason)."""
    if settings.compute_provider != "local-process":
        return True, None
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    if export_template_key(target) in _TEMPLATE_DIRECTORIES:
        return True, None
    return False, HOST_UNSUPPORTED_REASONS.get(
        target,
        f"The '{target}' target cannot run on the host (local-process).",
    )


def assert_target_runs_here(target: ExportTarget) -> None:
    supported, reason = host_support(target)
    if not supported:
        raise ValidationError(
            str(reason),
            code="target_not_supported_on_host",
            detail={"target": str(target), "compute_provider": settings.compute_provider},
        )


# Targets that REQUIRE the adapter: they either package the adapter itself or
# merge it into the base model.
ADAPTER_DEPENDENT_TARGETS = frozenset(
    {
        ExportTarget.ADAPTER_ONLY,
        ExportTarget.MERGED_SAFETENSORS,
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
        # vllm-ready also merges the adapter with the base model (vllm_export ->
        # export_merged); while it was missing from the list, a version without an
        # adapter could be queued and fail in the container.
        ExportTarget.VLLM_READY,
    }
)

# Targets that require a CAUSAL LM. The scripts load the output with
# `AutoModelForCausalLM`; a BERT classifier or Whisper does not go this way.
#
# `produces_adapter` alone is NOT ENOUGH: the ASR template produces an adapter but
# is not a causal LM; the GGUF target was NOT in the adapter list AT ALL, so it
# was queued for a text-classification model and failed in the container with
# "no adapter_config.json".
CAUSAL_LM_TARGETS = frozenset(
    {
        ExportTarget.MERGED_SAFETENSORS,
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
        ExportTarget.VLLM_READY,
    }
)


async def source_template(session: AsyncSession, version: ModelVersion) -> Any | None:
    """The training template that produced the version (None if unknown)."""
    if version.source_run_id is None:
        return None

    from app.templates import get_template

    template_key = (
        await session.execute(
            select(TrainingJob.template_key)
            .join(TrainingRun, TrainingRun.job_id == TrainingJob.id)
            .where(TrainingRun.id == version.source_run_id)
        )
    ).scalar_one_or_none()
    if template_key is None:
        return None
    try:
        return get_template(str(template_key))
    except Exception:
        return None


async def assert_target_matches_source(
    session: AsyncSession, version: ModelVersion, target: ExportTarget
) -> None:
    """Does the target fit the output of the template that produced this version?

    Previously a target that did not fit was queued, the container failed with
    "no adapter_config.json" and the user saw only a generic message in the
    `error_message` field. The check EXISTED in the runner but NOT in the
    creation path.
    """
    if target not in ADAPTER_DEPENDENT_TARGETS and target not in CAUSAL_LM_TARGETS:
        return
    spec = await source_template(session, version)
    if spec is None:
        return
    if target in ADAPTER_DEPENDENT_TARGETS and not spec.produces_adapter:
        raise ValidationError(
            f"The '{target}' target needs a LoRA adapter; the '{spec.key}' template "
            "produces a full model. You can download the model files directly from the "
            "Files tab.",
            code="target_requires_adapter",
            detail={"target": str(target), "template_key": spec.key},
        )
    if target in CAUSAL_LM_TARGETS and not spec.produces_causal_lm:
        raise ValidationError(
            f"The '{target}' target needs a causal LM (text generation) model; "
            f"the '{spec.key}' template produces a '{spec.task_type}' model. The GGUF and "
            "merge paths load the model with `AutoModelForCausalLM`.",
            code="target_requires_causal_lm",
            detail={"target": str(target), "template_key": spec.key},
        )


# Targets that load the base model (training/export: merge_export, gguf_export, vllm_export).
BASE_MODEL_TARGETS = frozenset(
    {
        ExportTarget.MERGED_SAFETENSORS,
        ExportTarget.GGUF,
        ExportTarget.OLLAMA_MODELFILE,
        ExportTarget.VLLM_READY,
    }
)


async def create_export_job(
    session: AsyncSession,
    *,
    model_version_id: uuid.UUID,
    target: ExportTarget,
    config: dict[str, Any],
    user_id: uuid.UUID,
) -> ExportJob:
    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == model_version_id))
    ).scalar_one_or_none()
    if version is None:
        raise NotFoundError("Model version not found.")

    readiness = None
    if target == ExportTarget.HF_HUB:
        # Publishing cannot be undone; the module that gathers the gates in one
        # place decides, and BEFORE ANYTHING ELSE: the generic checks below (mock,
        # checkpoint) are also in the readiness list. When they ran first, the
        # user saw the blockers one by one and the gate report was never
        # produced.
        readiness = await publish_readiness(session, version)
        errors = [b for b in readiness.blockers if b.severity == "error"]
        if errors:
            from app.services.registry import _emit_gate_blocked

            await _emit_gate_blocked(session, version, gate="publish", reason=errors[0].message)
            raise ConflictError(
                errors[0].message,
                code=errors[0].code,
                detail={"blockers": [b.to_dict() for b in readiness.blockers]},
            )
    if version.is_mock:
        raise ValidationError(
            "Mock (DEMO) versions cannot be exported.", code="mock_version_not_allowed"
        )

    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()

    base_model: BaseModelCatalog | None = None
    if model.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == model.base_model_id)
            )
        ).scalar_one_or_none()

    # Errors in the request itself come first: target, settings, checkpoint.
    # Setup errors of this machine (llama.cpp, CUDA, offline models) come after,
    # so nobody installs llama.cpp only to learn the request was invalid anyway.
    await assert_target_matches_source(session, version, target)

    if version.source_checkpoint_id is None:
        raise ConflictError(
            "This version has no source checkpoint; it cannot be exported.",
            code="no_source_checkpoint",
        )
    checkpoint = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
        )
    ).scalar_one_or_none()
    if checkpoint is None or checkpoint.deleted_at is not None:
        raise ConflictError(
            "The source checkpoint was deleted; it cannot be exported.",
            code="checkpoint_deleted",
        )

    if target == ExportTarget.HF_HUB and readiness is not None:
        try:
            resolved = hub_publish.resolve_config(
                config, available_sources=readiness.available_sources
            )
        except hub_publish.PublishConfigError as exc:
            raise ValidationError(str(exc), code=exc.code, detail=exc.detail) from exc
        except ValueError as exc:
            raise ValidationError(str(exc), code="invalid_publish_config") from exc
    else:
        resolved = _resolve_config(target, config)
    await assert_text_sources(session, model.project_id, resolved)

    assert_target_runs_here(target)
    assert_llama_cpp_available(target)
    # Merging targets load the base model; with network egress off, the job is not queued
    # if the model is not cached (adapter-only and the bundle do not load it).
    if target in BASE_MODEL_TARGETS and base_model is not None:
        from app.services import egress_gate

        await egress_gate.assert_models_available_offline(
            [(base_model.hf_id, base_model.local_path)], purpose="export"
        )

    duplicate = (
        await session.execute(
            select(ExportJob).where(
                ExportJob.model_version_id == model_version_id,
                ExportJob.target == str(target),
                ExportJob.status.in_(
                    [ExportStatus.QUEUED, ExportStatus.PREPARING, ExportStatus.RUNNING]
                ),
            )
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError(
            "An export to the same target is already running for this version.",
            code="export_already_running",
            detail={"export_job_id": str(duplicate.id)},
        )

    job = ExportJob(
        project_id=model.project_id,
        model_version_id=model_version_id,
        target=str(target),
        config_json=resolved,
        status=str(ExportStatus.QUEUED),
        queued_at=utcnow(),
        requires_gpu=target in GPU_TARGETS,
        base_model_license=base_model.license if base_model else None,
        created_by_id=user_id,
    )
    session.add(job)
    await session.flush()

    if base_model is not None and not base_model.license:
        log.warning("export.missing_base_license", base_model=base_model.key)
    return job


async def assert_text_sources(
    session: AsyncSession, project_id: uuid.UUID, config: dict[str, Any]
) -> None:
    """Are the imatrix / evaluation datasets in this project and ready?

    The text is read on the worker side (export_runner) before the container starts;
    here a wrong project or a version that is not ready is rejected before queueing.
    """
    for section in ("imatrix", "evaluation"):
        source = config.get(section)
        if not source:
            continue
        row = (
            await session.execute(
                select(DatasetVersion, Dataset.project_id)
                .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
                .where(DatasetVersion.id == uuid.UUID(source["dataset_version_id"]))
            )
        ).one_or_none()
        if row is None or row[1] != project_id:
            raise NotFoundError(
                f"The '{section}' dataset version was not found in this project.",
                code="gguf_text_source_not_found",
                detail={"section": section},
            )
        if row[0].status != str(DatasetVersionStatus.READY):
            raise ConflictError(
                f"The '{section}' dataset version is not ready ({row[0].status}).",
                code="gguf_text_source_not_ready",
                detail={"section": section, "status": row[0].status},
            )


def assert_base_model_exportable(base_model: BaseModelCatalog | None) -> BaseModelCatalog:
    """Is the base model suitable for an untrained GGUF conversion?"""
    if base_model is None or not base_model.is_enabled:
        raise NotFoundError("Base model not found.")
    if base_model.weights_format != "hf" or not (base_model.hf_id or base_model.local_path):
        raise ValidationError(
            "Only models with Hugging Face (safetensors) weights are converted to GGUF; "
            "this model is already GGUF.",
            code="base_export_not_convertible",
        )
    # Inference-only (a vision-language model kept for its language model): llama.cpp
    # converts the language model. A local GGUF model is refused above (weights_format).
    if base_model.modality != "text" or not set(base_model.task_types or []) & (
        CAUSAL_LM_TASKS | {INFERENCE_ONLY_TASK}
    ):
        raise ValidationError(
            "Untrained GGUF conversion is only for text-generating language models.",
            code="base_export_not_causal_lm",
            detail={"task_types": list(base_model.task_types or [])},
        )
    return base_model


# From a base model (untrained): GGUF is built and a completed GGUF series goes to the Hub.
BASE_MODEL_TARGETS_ALLOWED = (ExportTarget.GGUF, ExportTarget.HF_HUB)
# Upper limit for the model card (README.md) edited in the publish window.
MAX_MODEL_CARD_CHARS = 200_000


async def _resolve_base_publish(
    session: AsyncSession,
    base_model: BaseModelCatalog,
    project_id: uuid.UUID,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Publishing a completed GGUF series (same model, same project) to the Hub."""
    if not await hf_publish_token_configured():
        raise ConflictError(
            "Publishing needs a Hugging Face token with write access "
            "(Settings > Credentials > publish token).",
            code="hf_publish_token_missing",
        )
    try:
        resolved = hub_publish.resolve_config(
            {**config, "source": "gguf"}, available_sources=["gguf"]
        )
    except hub_publish.PublishConfigError as exc:
        raise ValidationError(str(exc), code=exc.code, detail=exc.detail) from exc
    try:
        source_id = uuid.UUID(str(config.get("source_export_id") or ""))
    except ValueError as exc:
        raise ValidationError(
            "Select the GGUF export to publish.", code="hub_source_export_not_found"
        ) from exc
    source = await session.get(ExportJob, source_id)
    if (
        source is None
        or source.project_id != project_id
        or source.base_model_id != base_model.id
        or source.target != str(ExportTarget.GGUF)
    ):
        raise NotFoundError(
            "This model has no such GGUF export in this project.",
            code="hub_source_export_not_found",
        )
    if source.status != str(ExportStatus.COMPLETED):
        raise ConflictError(
            "The source GGUF export has not finished yet.",
            code="hub_source_not_ready",
            detail={"status": source.status},
        )
    card = str(config.get("model_card") or "").strip()
    if not card or len(card) > MAX_MODEL_CARD_CHARS:
        raise ValidationError(
            "A model card (README.md) is required; the license and restrictions travel "
            "with the weights.",
            code="hub_model_card_required",
            detail={"max_chars": MAX_MODEL_CARD_CHARS},
        )
    resolved["source_export_id"] = str(source.id)
    resolved["model_card"] = card
    # A gate (gated) only makes sense on a public repo: the downloader accepts the terms.
    resolved["gated"] = bool(config.get("gated", False)) and not resolved["private"]
    # A series built in parts: this part's files are added to the repository; the
    # checksum list and the quality report are merged with what is already there.
    append = config.get("append", False)
    if not isinstance(append, bool):
        raise ValidationError(
            "'append' must be true or false.",
            code="invalid_publish_config",
            detail={"field": "append"},
        )
    resolved["append"] = append
    return resolved


async def create_base_model_export_job(
    session: AsyncSession,
    *,
    base_model_id: uuid.UUID,
    project_id: uuid.UUID,
    target: ExportTarget,
    config: dict[str, Any],
    user_id: uuid.UUID,
) -> ExportJob:
    """Converts a catalog base model to a GGUF series without training, or
    publishes a completed GGUF series to the Hugging Face Hub."""
    if target not in BASE_MODEL_TARGETS_ALLOWED:
        raise ValidationError(
            "From a base model (untrained) only GGUF is built and published.",
            code="base_export_target_unsupported",
            detail={"supported": [str(t) for t in BASE_MODEL_TARGETS_ALLOWED]},
        )
    base_model = assert_base_model_exportable(await session.get(BaseModelCatalog, base_model_id))
    if target == ExportTarget.HF_HUB:
        resolved = await _resolve_base_publish(session, base_model, project_id, config)
    else:
        resolved = _resolve_config(target, config, from_base=True)
        resolved.setdefault("file_prefix", _default_file_prefix(base_model))
        await assert_text_sources(session, project_id, resolved)
        await assert_comparison_files(resolved)
        if resolved.get("keep_series"):
            assert_series_cache_available()

        assert_target_runs_here(target)
        assert_llama_cpp_available(target)
        from app.services import egress_gate

        await egress_gate.assert_models_available_offline(
            [(base_model.hf_id, base_model.local_path)], purpose="export"
        )

    duplicate = (
        await session.execute(
            select(ExportJob).where(
                ExportJob.base_model_id == base_model.id,
                ExportJob.project_id == project_id,
                ExportJob.target == str(target),
                ExportJob.status.in_(
                    [ExportStatus.QUEUED, ExportStatus.PREPARING, ExportStatus.RUNNING]
                ),
            )
        )
    ).scalar_one_or_none()
    if duplicate is not None:
        raise ConflictError(
            "An export to the same target is already running for this base model in this project.",
            code="export_already_running",
            detail={"export_job_id": str(duplicate.id)},
        )

    job = ExportJob(
        project_id=project_id,
        base_model_id=base_model.id,
        target=str(target),
        config_json=resolved,
        status=str(ExportStatus.QUEUED),
        queued_at=utcnow(),
        requires_gpu=False,
        base_model_license=base_model.license,
        created_by_id=user_id,
    )
    session.add(job)
    await session.flush()
    if not base_model.license:
        log.warning("export.missing_base_license", base_model=base_model.key)
    return job


def _default_file_prefix(base_model: BaseModelCatalog) -> str:
    """`BILGEM-AI/Bilge-9B-base` -> `Bilge-9B-base` (safe for a file name)."""
    name = (base_model.hf_id or base_model.display_name or "model").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "model"
    return cleaned[:100]


async def publish_readiness(
    session: AsyncSession, version: ModelVersion
) -> hub_publish.PublishReadiness:
    """Computes whether a version is ready to be published to the Hub."""
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    base_model: BaseModelCatalog | None = None
    if model.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == model.base_model_id)
            )
        ).scalar_one_or_none()

    has_checkpoint = False
    if version.source_checkpoint_id is not None:
        checkpoint = (
            await session.execute(
                select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
            )
        ).scalar_one_or_none()
        has_checkpoint = checkpoint is not None and checkpoint.deleted_at is None

    completed = {
        str(row)
        for row in (
            await session.execute(
                select(ExportJob.target).where(
                    ExportJob.model_version_id == version.id,
                    ExportJob.status == str(ExportStatus.COMPLETED),
                )
            )
        ).scalars()
    }

    from app.services import dossier as dossier_service

    # Publishing is a SEPARATE path from promotion: a `validated` version could be
    # published without ever going through the promotion gate. The evidence gate
    # is applied on this path too - a protection on one path missing from its
    # sibling is the recurring bug class in this repository.
    dossier_gate = dossier_service.gate(await dossier_service.build(session, version))

    # The checkpoint of a template that produces a full model (classifier, Whisper
    # full fine-tune...) has NO adapter; if the 'adapter' source is shown as ready,
    # publishing fails in the container with "no adapter_config.json".
    spec = await source_template(session, version)
    return hub_publish.evaluate_readiness(
        is_mock=version.is_mock,
        status=version.status,
        base_license=base_model.license if base_model else None,
        has_checkpoint=has_checkpoint,
        # P8: publishing uses a SEPARATE write token; the download token is not used.
        token_configured=await hf_publish_token_configured(),
        completed_export_targets=completed,
        dossier_gaps=dossier_gate["missing_items"],
        produces_adapter=None if spec is None else bool(spec.produces_adapter),
    )


def _text_source(section: str, value: Any) -> dict[str, Any]:
    """Source of the imatrix / evaluation text: dataset version + text field."""
    if not isinstance(value, dict) or not value.get("dataset_version_id"):
        raise ValidationError(
            f"Select a dataset version for '{section}'.",
            code="gguf_text_source_invalid",
            detail={"section": section},
        )
    try:
        version_id = str(uuid.UUID(str(value["dataset_version_id"])))
    except ValueError as exc:
        raise ValidationError(
            f"The '{section}' dataset version is invalid.",
            code="gguf_text_source_invalid",
            detail={"section": section},
        ) from exc
    defaults = TEXT_SOURCE_DEFAULTS[section]
    resolved: dict[str, Any] = {
        "dataset_version_id": version_id,
        "text_field": str(value.get("text_field") or "text").strip() or "text",
        # Calibration and evaluation from the same dataset: separate splits are chosen.
        "split": None,
    }
    split = value.get("split")
    if split is not None:
        if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", split):
            raise ValidationError(
                f"'{section}.split' is invalid.",
                code="gguf_text_source_invalid",
                detail={"section": section, "field": "split"},
            )
        resolved["split"] = split
    for key, low, high in (("chunks", 1, 2000), ("context", 128, 8192)):
        raw = value.get(key, defaults[key])
        if not isinstance(raw, int) or isinstance(raw, bool) or not low <= raw <= high:
            raise ValidationError(
                f"'{section}.{key}' must be an integer between {low} and {high}.",
                code="gguf_text_source_invalid",
                detail={"section": section, "field": key, "min": low, "max": high},
            )
        resolved[key] = raw
    return resolved


def _resolve_gguf(resolved: dict[str, Any], *, from_base: bool) -> None:
    requested = list(dict.fromkeys(resolved.get("quantizations") or ["Q4_K_M"]))
    invalid = [q for q in requested if q not in GGUF_EXPORT_KEYS]
    if invalid:
        raise ValidationError(
            f"Unsupported GGUF quantization: {', '.join(invalid)}",
            code="invalid_gguf_quantization",
            detail={"supported": GGUF_EXPORT_KEYS},
        )
    resolved["quantizations"] = requested
    outtype = str(resolved.get("outtype") or ("bf16" if from_base else "f16")).lower()
    if outtype not in GGUF_OUTTYPES:
        raise ValidationError(
            f"The GGUF intermediate file type must be bf16 or f16: {outtype}",
            code="invalid_gguf_outtype",
            detail={"supported": list(GGUF_OUTTYPES)},
        )
    resolved["outtype"] = outtype
    prefix = resolved.get("file_prefix")
    if prefix is not None and not GGUF_FILE_PREFIX.match(str(prefix)):
        raise ValidationError(
            "The file name prefix must start with a letter or digit and may contain only "
            "letters, digits, dots, hyphens and underscores (at most 100 characters).",
            code="invalid_gguf_file_prefix",
        )
    for section in ("imatrix", "evaluation"):
        if resolved.get(section) is not None:
            resolved[section] = _text_source(section, resolved[section])
    _resolve_comparisons(resolved, from_base=from_base)
    _resolve_series_options(resolved, from_base=from_base)
    needs = sorted(set(requested) & GGUF_IMATRIX_REQUIRED)
    if needs and not resolved.get("imatrix"):
        raise ValidationError(
            f"{', '.join(needs)} cannot be built without an importance matrix (imatrix); "
            "select a calibration dataset or remove these types.",
            code="gguf_imatrix_required",
            detail={"quantizations": needs},
        )


# Other GGUF files measured against this export's reference on the same evaluation text
# (training/export/gguf_export, `_measure_comparisons`): another release of the same
# model, to see how it does on your own text. They are measured and deleted, never
# uploaded or published.
MAX_GGUF_COMPARISONS = 4
GGUF_COMPARE_FILE = re.compile(
    r"(?:[A-Za-z0-9][A-Za-z0-9._-]*/){0,3}[A-Za-z0-9][A-Za-z0-9._-]*\.gguf"
)


def _resolve_comparisons(resolved: dict[str, Any], *, from_base: bool) -> None:
    raw = resolved.pop("compare", None)
    if raw is None or raw == []:
        return
    if not from_base:
        raise ValidationError(
            "Other GGUF files can only be compared with a GGUF series built from a base model.",
            code="gguf_compare_needs_base_model",
        )
    if not isinstance(raw, list) or len(raw) > MAX_GGUF_COMPARISONS:
        raise ValidationError(
            f"Compare at most {MAX_GGUF_COMPARISONS} GGUF files.",
            code="gguf_compare_invalid",
            detail={"max": MAX_GGUF_COMPARISONS},
        )
    if not resolved.get("evaluation"):
        raise ValidationError(
            "Comparing other GGUF files needs the evaluation text: they are measured "
            "against the same reference on the same text.",
            code="gguf_compare_needs_evaluation",
        )
    items: list[dict[str, Any]] = []
    for entry in raw:
        path = str(entry.get("file") or "").strip() if isinstance(entry, dict) else ""
        if not GGUF_COMPARE_FILE.fullmatch(path) or ".." in path.split("/"):
            raise ValidationError(
                "Give each file as its path in the repository, ending in .gguf "
                "(for example Q4_K_M/model-Q4_K_M.gguf).",
                code="gguf_compare_invalid",
                detail={"file": path[:200]},
            )
        assert isinstance(entry, dict)
        item = {
            "repo_id": hf_import.validate_repo_id(str(entry.get("repo_id") or "")),
            "file": path,
        }
        if item not in items:
            items.append(item)
    resolved["compare"] = items


def _hub_file_size(repo_id: str, path: str, token: str | None) -> int | None:
    """Size of a file in a Hub repository; None if the repository has no such file."""
    from huggingface_hub import HfApi

    found = hf_import._hub_call(
        repo_id, lambda: HfApi(token=token).get_paths_info(repo_id, [path], expand=False)
    )
    sizes = [getattr(item, "size", None) for item in found if getattr(item, "path", "") == path]
    return int(sizes[0] or 0) if sizes else None


async def assert_comparison_files(resolved: dict[str, Any]) -> None:
    """Every file to compare exists on the Hub and this installation can download it.

    Said before the job starts, with the file's size; a typo used to surface only after
    the series was built.
    """
    items = resolved.get("compare") or []
    if not items:
        return
    if not settings.allow_training_egress:
        raise ValidationError(
            "Comparing other GGUF files downloads them from Hugging Face, and network "
            "access for jobs is turned off on this installation.",
            code="gguf_compare_needs_egress",
        )
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    from app.services.credentials import get_hf_token

    token = await get_hf_token()
    for item in items:
        try:
            size = await asyncio.to_thread(_hub_file_size, item["repo_id"], item["file"], token)
        except GatedRepoError as exc:
            raise hf_import._gated_error(item["repo_id"], token) from exc
        except RepositoryNotFoundError:
            size = None
        if size is None:
            raise ValidationError(
                f"'{item['file']}' was not found in {item['repo_id']} on Hugging Face.",
                code="gguf_compare_file_not_found",
                detail={"repo_id": item["repo_id"], "file": item["file"]},
            )
        item["size_bytes"] = size


def _resolve_series_options(resolved: dict[str, Any], *, from_base: bool) -> None:
    """A large base model built in parts (training/export/gguf_series).

    `keep_series` keeps the converted reference, the importance matrix and the reference
    probabilities for the next export of the same model and reuses them if they exist;
    `release_series` deletes them at the end (the last part).
    """
    keep = resolved.get("keep_series", False)
    release = resolved.get("release_series", False)
    for key, value in (("keep_series", keep), ("release_series", release)):
        if not isinstance(value, bool):
            raise ValidationError(
                f"'{key}' must be true or false.",
                code="invalid_gguf_series_option",
                detail={"field": key},
            )
    resolved.pop("keep_series", None)
    resolved.pop("release_series", None)
    if not (keep or release):
        return
    if not from_base:
        raise ValidationError(
            "Keeping files between exports is only for a GGUF series built from a base model.",
            code="gguf_series_needs_base_model",
        )
    if release and not keep:
        raise ValidationError(
            "The last part deletes the files kept from the earlier parts; it has to use them "
            "too. Turn on keeping files between exports.",
            code="gguf_series_release_needs_keep",
        )
    resolved["keep_series"] = True
    resolved["release_series"] = release


def assert_series_cache_available() -> None:
    """The kept files live in the shared model cache; a job-local cache keeps nothing."""
    if (
        settings.compute_provider == "local-docker"
        and not settings.training_hf_cache_volume.strip()
    ):
        raise ValidationError(
            "Keeping files between exports needs the shared model cache "
            "(TRAINING_HF_CACHE_VOLUME); in this installation each job has its own cache.",
            code="gguf_series_needs_shared_cache",
        )


def _resolve_config(
    target: ExportTarget, config: dict[str, Any], *, from_base: bool = False
) -> dict[str, Any]:
    resolved = dict(config)
    if target in {ExportTarget.GGUF, ExportTarget.OLLAMA_MODELFILE}:
        _resolve_gguf(resolved, from_base=from_base)
    if target == ExportTarget.VLLM_READY:
        resolved.setdefault("verify_load", True)
        resolved.setdefault("max_model_len", 2048)
    if target == ExportTarget.OLLAMA_MODELFILE:
        resolved.setdefault("system_prompt", None)
        resolved.setdefault("temperature", 0.7)
    resolved.setdefault("dtype", "bfloat16")
    return resolved


async def assert_export_not_in_use(session: AsyncSession, job: ExportJob) -> None:
    """Does an active Hub publish use this export's output as its source?

    The `huggingface-hub` target downloads the merged/GGUF source from the output
    of a completed export; if the source is deleted meanwhile, the publish fails
    halfway. The same rule applies to an inference session that loads the merged
    model.
    """
    if job.target in {str(ExportTarget.MERGED_SAFETENSORS), str(ExportTarget.VLLM_READY)}:
        from app.services.inference import assert_export_not_loading

        await assert_export_not_loading(session, job.id)
    source = {"merged-safetensors": "merged", "gguf": "gguf"}.get(job.target)
    if source is None:
        return
    active = list(
        (
            await session.execute(
                select(ExportJob).where(
                    ExportJob.model_version_id == job.model_version_id,
                    ExportJob.target == str(ExportTarget.HF_HUB),
                    ExportJob.status.in_(
                        [ExportStatus.QUEUED, ExportStatus.PREPARING, ExportStatus.RUNNING]
                    ),
                )
            )
        ).scalars()
    )
    if any(str((a.config_json or {}).get("source")) == source for a in active):
        raise ConflictError(
            "This export's output is the source of a running Hugging Face publish; it "
            "cannot be deleted before the publish finishes.",
            code="export_in_use",
        )


async def get_export(session: AsyncSession, export_id: uuid.UUID) -> ExportJob:
    job = (
        await session.execute(select(ExportJob).where(ExportJob.id == export_id))
    ).scalar_one_or_none()
    if job is None:
        raise NotFoundError("Export job not found.")
    return job


async def list_exports(
    session: AsyncSession,
    *,
    project_id: uuid.UUID | None,
    model_version_id: uuid.UUID | None,
    status: list[str] | None,
    limit: int,
    offset: int,
    project_ids: list[uuid.UUID] | None = None,
) -> tuple[list[ExportJob], int]:
    """`project_ids`: access scope (None = no narrowing, admin only)."""
    stmt = select(ExportJob)
    count_stmt = select(func.count(ExportJob.id))
    if project_id is not None:
        stmt = stmt.where(ExportJob.project_id == project_id)
        count_stmt = count_stmt.where(ExportJob.project_id == project_id)
    if project_ids is not None:
        stmt = stmt.where(ExportJob.project_id.in_(project_ids))
        count_stmt = count_stmt.where(ExportJob.project_id.in_(project_ids))
    if model_version_id is not None:
        stmt = stmt.where(ExportJob.model_version_id == model_version_id)
        count_stmt = count_stmt.where(ExportJob.model_version_id == model_version_id)
    if status:
        stmt = stmt.where(ExportJob.status.in_(status))
        count_stmt = count_stmt.where(ExportJob.status.in_(status))
    total = int((await session.execute(count_stmt)).scalar_one())
    rows = (
        await session.execute(
            stmt.order_by(ExportJob.created_at.desc()).limit(limit).offset(offset)
        )
    ).scalars()
    return list(rows), total


async def _base_model_spec(session: AsyncSession, job: ExportJob) -> dict[str, Any]:
    """Untrained GGUF conversion: no checkpoint and no merge, the source is the base model."""
    base_model = (
        await session.execute(
            select(BaseModelCatalog).where(BaseModelCatalog.id == job.base_model_id)
        )
    ).scalar_one()
    return {
        "export_job_id": str(job.id),
        "target": job.target,
        "config": job.config_json,
        "source": "base_model",
        "base_model": {
            "id": str(base_model.id),
            "key": base_model.key,
            "display_name": base_model.display_name,
            "hf_id": base_model.hf_id,
            "local_path": base_model.local_path,
            "license": base_model.license,
            "license_url": base_model.license_url,
            "family": base_model.family,
            "param_count": base_model.param_count,
        },
        "output_prefix": export_output_prefix(job).rstrip("/"),
        **(await _base_publish_spec(session, job)),
    }


async def _base_publish_spec(session: AsyncSession, job: ExportJob) -> dict[str, Any]:
    """Hub publish: files of the source GGUF export (streamed one by one) and the model card."""
    if job.target != str(ExportTarget.HF_HUB):
        return {}
    source = (
        await session.execute(
            select(ExportJob).where(ExportJob.id == uuid.UUID(job.config_json["source_export_id"]))
        )
    ).scalar_one()
    artifacts = (
        (
            await session.execute(
                select(Artifact)
                .where(
                    Artifact.export_job_id == source.id,
                    Artifact.bucket == settings.s3_bucket_exports,
                )
                .order_by(Artifact.created_at)
            )
        )
        .scalars()
        .all()
    )
    return {
        "source_prefix": export_output_prefix(source).rstrip("/"),
        "source_files": [
            {
                "name": a.name,
                "s3_key": a.s3_key,
                "size_bytes": a.size_bytes,
                "sha256": a.sha256,
                "type": a.type,
            }
            for a in artifacts
            if a.type != "modelfile"
        ],
        "model_card": job.config_json["model_card"],
    }


async def build_export_spec(session: AsyncSession, job: ExportJob) -> dict[str, Any]:
    """Builds the config.json content to give to the export container."""
    if job.base_model_id is not None:
        return await _base_model_spec(session, job)
    version = (
        await session.execute(select(ModelVersion).where(ModelVersion.id == job.model_version_id))
    ).scalar_one()
    model = (
        await session.execute(
            select(FineTunedModel).where(FineTunedModel.id == version.fine_tuned_model_id)
        )
    ).scalar_one()
    checkpoint = (
        await session.execute(
            select(Checkpoint).where(Checkpoint.id == version.source_checkpoint_id)
        )
    ).scalar_one()
    run = (
        await session.execute(select(TrainingRun).where(TrainingRun.id == checkpoint.run_id))
    ).scalar_one()
    training_job = (
        await session.execute(select(TrainingJob).where(TrainingJob.id == run.job_id))
    ).scalar_one()
    base_model = None
    if model.base_model_id:
        base_model = (
            await session.execute(
                select(BaseModelCatalog).where(BaseModelCatalog.id == model.base_model_id)
            )
        ).scalar_one_or_none()

    spec: dict[str, Any] = {
        "export_job_id": str(job.id),
        "target": job.target,
        "config": job.config_json,
        "model_version": {
            "id": str(version.id),
            "version_no": version.version_no,
            "name": model.name,
        },
        "checkpoint": {
            "id": str(checkpoint.id),
            "s3_prefix": checkpoint.s3_prefix,
            "step": checkpoint.step,
        },
        "base_model": {
            "hf_id": base_model.hf_id if base_model else None,
            "local_path": base_model.local_path if base_model else None,
            "license": base_model.license if base_model else None,
            "license_url": base_model.license_url if base_model else None,
            "family": base_model.family if base_model else None,
            # Weight size for the memory ledger (services/admission).
            "param_count": base_model.param_count if base_model else None,
        },
        "training_config": training_job.config_json,
        "source_run_id": str(run.id),
        "output_prefix": export_output_prefix(job).rstrip("/"),
    }

    if job.target in {str(ExportTarget.HF_HUB), str(ExportTarget.BUNDLE_ZIP)}:
        # The model card and task type travel together with the weights.
        # When published to the Hub it becomes README.md; in the bundle archive
        # MODEL_CARD.md. The goal is the same in both: the license and
        # restrictions must not be separated from the weights.
        from app.services.model_card import card_payload

        card = await card_payload(session, version)
        spec["model_card"] = card["effective_markdown"]
        spec["model_version"]["task_type"] = model.task_type
        spec["model_version"]["modality"] = model.modality
        spec["template_key"] = training_job.template_key

    if job.target == str(ExportTarget.BUNDLE_ZIP):
        # Metrics go into the bundle: whoever gets the weights should also see
        # HOW good they are.
        spec["metrics"] = dict(version.metrics_snapshot_json or {}) or dict(
            run.final_metrics_json or {}
        )

    if job.target == str(ExportTarget.HF_HUB):
        # Source of the files to upload: the adapter comes straight from the
        # checkpoint, merged/gguf from the output of an earlier completed export.
        source = str(job.config_json.get("source", "adapter"))
        if source != "adapter":
            target_name = "merged-safetensors" if source == "merged" else "gguf"
            previous = (
                (
                    await session.execute(
                        select(ExportJob)
                        .where(
                            ExportJob.model_version_id == version.id,
                            ExportJob.target == target_name,
                            ExportJob.status == str(ExportStatus.COMPLETED),
                        )
                        .order_by(ExportJob.finished_at.desc())
                    )
                )
                .scalars()
                .first()
            )
            if previous is None:
                raise ConflictError(
                    f"No completed export was found for the '{source}' source.",
                    code="source_export_missing",
                )
            spec["source_prefix"] = f"exports/{version.id}/{previous.target}/{previous.id}"

    return spec


async def register_artifact(
    session: AsyncSession,
    job: ExportJob,
    *,
    name: str,
    s3_key: str,
    bucket: str,
    size_bytes: int,
    sha256: str | None,
    artifact_type: str,
    metadata: dict[str, Any],
) -> Artifact:
    """Section 9.2: registers each export output with the mandatory metadata."""
    artifact = Artifact(
        export_job_id=job.id,
        model_version_id=job.model_version_id,
        type=artifact_type,
        name=name,
        s3_key=s3_key,
        bucket=bucket,
        size_bytes=size_bytes,
        sha256=sha256,
        metadata_json={
            **metadata,
            "export_target": job.target,
            "base_model_license": job.base_model_license,
            "tool_versions": job.tool_versions_json,
        },
    )
    session.add(artifact)
    await session.flush()
    job.output_artifact_ids = [*(job.output_artifact_ids or []), str(artifact.id)]
    return artifact


# Text budget: llama.cpp reads as many windows as the chunk count. For Turkish/English
# ~4 characters per token is a rough upper estimate; a 2x margin is left.
CHARS_PER_TOKEN = 4
TEXT_BUDGET_FACTOR = 2
MAX_STAGED_CHARS = 64 * 1024 * 1024


def _row_text(value: Any) -> str:
    """Text field of a row: plain text or the contents of chat messages."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [
            str(item.get("content") or "").strip() if isinstance(item, dict) else str(item)
            for item in value
        ]
        return "\n".join(part for part in parts if part)
    return ""


async def stage_text_sources(
    session: AsyncSession, config: dict[str, Any], input_dir: Any
) -> dict[str, dict[str, Any]]:
    """Writes the imatrix / evaluation text to the workspace before the container starts.

    The returned summary (file, row and character counts, SHA-256) goes into the job
    spec and stays in the quality report: the publication records which text it was
    measured with.
    """
    import contextlib
    import hashlib
    from pathlib import Path

    from app.services.datasets import iter_rows_with_split

    staged: dict[str, dict[str, Any]] = {}
    for section in ("imatrix", "evaluation"):
        source = config.get(section)
        if not source:
            continue
        version = await session.get(DatasetVersion, uuid.UUID(source["dataset_version_id"]))
        if version is None:
            raise NotFoundError(
                f"The '{section}' dataset version was not found.",
                code="gguf_text_source_not_found",
                detail={"section": section},
            )
        budget = min(
            int(source["chunks"]) * int(source["context"]) * CHARS_PER_TOKEN * TEXT_BUDGET_FACTOR,
            MAX_STAGED_CHARS,
        )
        pieces: list[str] = []
        total = 0
        stream = iter_rows_with_split(session, version)
        async with contextlib.aclosing(stream):
            async for _file, _line, row, row_split in stream:
                if source.get("split") and row_split != source["split"]:
                    continue
                text = _row_text(row.get(source["text_field"]))
                if not text:
                    continue
                pieces.append(text)
                total += len(text) + 2
                if total >= budget:
                    break
        if not pieces:
            raise ValidationError(
                f"The '{source['text_field']}' field of the '{section}' dataset has no text.",
                code="gguf_text_source_empty",
                detail={"section": section, "field": source["text_field"]},
            )
        body = "\n\n".join(pieces)
        name = f"{section}.txt"
        # At most 64 MB, so the event loop (the worker heartbeat) does not wait.
        await asyncio.to_thread(Path(input_dir, name).write_text, body, encoding="utf-8")
        staged[section] = {
            "file": name,
            "dataset_version_id": source["dataset_version_id"],
            "text_field": source["text_field"],
            "split": source.get("split"),
            "rows": len(pieces),
            "chars": len(body),
            "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        }
    return staged
